#!/usr/bin/env python
"""Stage `extract`: PASSED teacher trajectories -> per-turn training records.

Source of truth for a turn's full context is the Pi session SQLite (the ledger's
events[].text is truncated to 600 chars). One record per assistant message that holds
exactly one tool call (plus the final no-tool message as a `stop` action):

  {"turn_id": "<repo>_<pr>_<seq>", "repo", "pr", "context": <rendered text>,
   "call": {...} | None, "tool": <name|stop>, "n_hist": <turns so far>}

Receipt: runs/nib_night/receipts/extract.json. MLflow: experiment nib-night, run stage-extract.

  /home/riju279/.local/bin/uv run python scripts/nib_extract_sessions.py
"""
from __future__ import annotations

import glob
import json
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.tracking import mlflow_run                      # noqa: E402
from src.nib_levels import render_context, action_to_levels  # noqa: E402
from scripts.gym_agent import SYSTEM                     # noqa: E402

R = ROOT / "runs" / "nib_night"
MAX_CHARS, MAX_OUT = 60_000, 4_000


def passed_episodes() -> list[dict]:
    rows = []
    for f in sorted(ROOT.glob("results/corpus_traj_c*.jsonl")):
        for line in open(f):
            if line.strip():
                r = json.loads(line)
                if r.get("f2p_pass"):
                    rows.append(r)
    return rows


def session_file(repo: str, pr: int) -> Path | None:
    d = ROOT / "gym" / "pi_harness" / "sessions" / f"{repo}_{pr}_glm-5.3-flash"
    fs = sorted(d.glob("*.sqlite")) if d.is_dir() else []
    return fs[-1] if fs else None


def extract_turns(repo: str, pr: int) -> tuple[list[dict], int, int]:
    """Returns (turns, skipped_multi, stop_emitted_flag)."""
    sf = session_file(repo, pr)
    if sf is None:
        return [], 0, 0
    con = sqlite3.connect(str(sf))
    raw = con.execute("select seq, payload from entries order by seq").fetchall()
    con.close()
    msgs_in = [(s, json.loads(p)) for s, p in raw]
    seqs = [s for s, p in msgs_in if isinstance(p, dict) and "message" in p]
    msgs = [p["message"] for s, p in msgs_in if isinstance(p, dict) and "message" in p]
    users = [m for m in msgs if m.get("role") == "user"]
    if not users:
        return [], 0, 0
    task = users[0]["content"][0]["text"]
    hist: list[dict] = []
    turns: list[dict] = []
    skipped_multi = stops = 0
    for seq, m in zip(seqs, msgs):
        role = m.get("role")
        if role == "assistant":
            calls = [c for c in m.get("content", []) if c.get("type") == "toolCall"]
            if len(calls) > 1:
                skipped_multi += 1
                hist.append({"call": {"name": calls[0]["name"], "arguments": calls[0].get("arguments") or {}},
                             "id": calls[0].get("id", ""), "out": ""})
                continue
            call = None
            if calls:
                c = calls[0]
                call = {"name": c["name"], "arguments": c.get("arguments") or {}}
            else:
                stops += 1
                if stops > 1:
                    continue                           # only the FIRST stop action per episode
            turns.append({"turn_id": f"{repo}_{pr}_{seq}", "repo": repo, "pr": pr,
                          "context": render_context(SYSTEM, task, hist, max_chars=MAX_CHARS, max_out_chars=MAX_OUT),
                          "call": call, "tool": action_to_levels(call)["tool"], "n_hist": len(hist)})
            if call is not None:
                hist.append({"call": call, "id": calls[0].get("id", ""), "out": ""})
        elif role == "toolResult":
            txt = "".join(c.get("text", "") for c in m.get("content", []))
            for t in reversed(hist):
                if t["id"] == m.get("toolCallId") and not t["out"]:
                    t["out"] = txt
                    break
    return turns, skipped_multi, 1 if stops else 0


def main() -> int:
    R.mkdir(parents=True, exist_ok=True)
    (R / "receipts").mkdir(exist_ok=True)
    t0 = time.time()
    eps = passed_episodes()
    # de-duplicate episodes that appear in more than one ledger
    seen, uniq = set(), []
    for r in eps:
        k = (r["repo"], int(r["pr"]))
        if k not in seen:
            seen.add(k)
            uniq.append(r)
    turns, skipped, missing, stops = [], 0, 0, 0
    for r in uniq:
        ts, sk, st = extract_turns(r["repo"], int(r["pr"]))
        if not ts:
            missing += 1
        turns += ts
        skipped += sk
        stops += st
    out = R / "turns.jsonl"
    tmp = out.with_suffix(".tmp")
    with open(tmp, "w") as fh:
        for t in turns:
            fh.write(json.dumps(t, ensure_ascii=False) + "\n")
    tmp.replace(out)
    from collections import Counter
    per_tool = Counter(t["tool"] for t in turns)
    rec = {"status": "done", "episodes": len(uniq), "turns": len(turns), "stop_turns": stops,
           "skipped_multi": skipped, "sessions_missing": missing, "per_tool": dict(per_tool),
           "secs": round(time.time() - t0, 1)}
    (R / "receipts" / "extract.json").write_text(json.dumps(rec))
    with mlflow_run("stage-extract", "nib-night", stage="extract") as run:
        import mlflow
        mlflow.log_params({"max_chars": MAX_CHARS, "max_out_chars": MAX_OUT, "source": "pi sessions sqlite"})
        mlflow.log_metrics({k: v for k, v in rec.items() if isinstance(v, (int, float))})
        mlflow.log_dict(rec, "receipt.json")
    print(json.dumps(rec), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
