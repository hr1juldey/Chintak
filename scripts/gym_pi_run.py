#!/usr/bin/env python
"""Run the REAL Pi durable harness (gym/pi_harness/run.mjs) on gym episodes and judge with pytest.

Per episode: judge's canvas-holdout workspace -> Pi durable session (SQLite, gym-local) -> Pi's
four tools bound to that workspace -> our explicit task -> pytest F2P files decide.
Usage:
  uv run python scripts/gym_pi_run.py --model bonsai-2:9b --limit 5 --only-described --out results/pi_bonsai.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import arena  # noqa: E402
from src.miner import TEST_RE  # noqa: E402
from src.audit import _pytest  # noqa: E402
from scripts.bench_base import hunk_split, _base_file_text, prepare_workspace, WORKROOT  # noqa: E402
from scripts.bench_one import find_episode, parse_ok  # noqa: E402
from scripts.gym_agent import SYSTEM, build_task  # noqa: E402

PI_DIR = ROOT / "gym" / "pi_harness"
RUN = PI_DIR / "run.mjs"
SESSIONS = PI_DIR / "sessions"


def file_sha(p: Path) -> str | None:
    """sha1 of a file's bytes, or None when it cannot be read (dangling build symlink, vanished file)."""
    try:
        return hashlib.sha1(p.read_bytes()).hexdigest()
    except OSError:
        return None


def test_hashes(wd: Path) -> dict:
    """Hashes of the readable, real test files. A scikit-learn build left a dangling symlink under
    build/bdist.linux-x86_64/wheel/ matching *.py and killed a trajectory worker (2026-12-04)."""
    out = {}
    for p in wd.rglob("*.py"):
        if TEST_RE.search(str(p)) and not p.is_symlink():
            h = file_sha(p)
            if h is not None:
                out[p] = h
    return out


def run_pi(job: dict, venv_bin: Path, timeout: int) -> tuple[dict, list[dict]]:
    job_path = PI_DIR / "jobs" / f"{job['sessionId']}.json"
    job_path.parent.mkdir(exist_ok=True)
    job_path.write_text(json.dumps(job))
    # GIT_CEILING_DIRECTORIES: git never searches above the work tree's parent for a repository. The work
    # tree has its own .git now; if that ever fails, an agent's `git stash` must not reach the Chintak repo.
    ceil = os.path.dirname(str(job.get("cwd") or ""))
    env = {**os.environ, "PATH": f"{venv_bin}:{os.environ['PATH']}", "PI_OFFLINE": "1", "PI_TELEMETRY": "0",
           **({"GIT_CEILING_DIRECTORIES": ceil} if ceil else {})}
    p = subprocess.run(["node", str(RUN), str(job_path)], capture_output=True, text=True, timeout=timeout,
                       cwd=str(PI_DIR), env=env)
    events = [json.loads(l) for l in p.stdout.splitlines() if l.strip().startswith("{")]
    result = next((e for e in events if e["type"] == "result"), None)
    if result is None:
        result = {"ok": False, "error": f"no result line; rc={p.returncode}; stderr={p.stderr[-600:]}"}
    return result, [e for e in events if e["type"] == "event"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="bonsai-2:9b")
    ap.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--only-described", action="store_true")
    ap.add_argument("--load-bearing", default="results/load_bearing.json")
    ap.add_argument("--timeout-ms", type=int, default=900_000)
    ap.add_argument("--context-window", type=int, default=32768)
    ap.add_argument("--rps", type=float, default=4.0, help="max model requests per second (harness-wide)")
    ap.add_argument("--slice", default="0/1", help="i/n: this worker takes every n-th episode starting at i (parallel writers)")
    ap.add_argument("--usage-file", default="runs/api_usage.json", help="per-worker credit ledger (avoid concurrent writes)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    si, sn = (int(x) for x in args.slice.split("/"))
    usage_file = ROOT / args.usage_file
    usage_tot = json.loads(usage_file.read_text()) if usage_file.exists() else {"input": 0, "output": 0, "reasoning": 0, "cacheRead": 0, "requests": 0, "episodes": 0}
    lb = json.loads((ROOT / args.load_bearing).read_text())
    keys = [(r["repo"], int(r["pr"]), r["path"]) for r in lb["results"] if r["whole"]][si::sn]
    out_path = ROOT / args.out
    done = {(json.loads(l)["repo"], json.loads(l)["pr"]) for l in out_path.read_text().splitlines() if l.strip()} if out_path.exists() else set()
    n = 0
    with out_path.open("a") as fh:
        for repo, pr, path in keys:
            if (repo, pr) in done:
                continue
            ep = find_episode(repo, pr)
            if args.only_described and (len(ep.task_text.strip()) < 80 or re.match(r"(?i)^merge (pull request|branch|remote)", ep.task_text.strip())):
                continue
            if n >= args.limit:
                break
            rec = json.loads((ROOT / "runs" / "overnight" / "audit" / f"{repo}_{pr}.json").read_text())
            venv = Path(rec.get("venv") or "")
            split = hunk_split(ep)
            if split is None or not venv.is_file():
                continue
            _, prefix, gold, suffix = split
            per_file = {}
            for hh in ep.hunks:
                per_file[hh.path] = per_file.get(hh.path, 0) + 1
            hunk = next(x for x in ep.hunks if x.path == path and not TEST_RE.search(x.path) and per_file[x.path] == 1)
            bl = _base_file_text(ep, path).splitlines()
            base_mid = "\n".join(bl[hunk.old_start - 1:hunk.old_start - 1 + len(hunk.old_lines)])
            wd = WORKROOT / f"pi_{repo}_{pr}"
            try:
                arena.cleanup(ROOT / "data" / "repos" / repo, wd)
            except Exception:                                      # noqa: BLE001
                pass
            t0 = time.time()
            n += 1
            if prepare_workspace(ep, base_mid, wd, venv, whole=False) is None:
                continue
            before = test_hashes(wd)
            task = build_task(ep, path, hunk, wd, python=str(venv))
            sid = f"{repo}_{pr}_{args.model.replace(':', '_')}"
            sess_dir = SESSIONS / sid
            sess_dir.mkdir(parents=True, exist_ok=True)
            job = {"sessionDir": str(sess_dir), "sessionId": sid, "cwd": str(wd), "model": args.model,
                   "baseUrl": args.base_url, "systemPrompt": SYSTEM, "task": task,
                   "timeoutMs": args.timeout_ms, "contextWindow": args.context_window, "rps": args.rps}
            result, events = run_pi(job, venv.parent, timeout=args.timeout_ms // 1000 + 120)
            usage = {"input": 0, "output": 0, "reasoning": 0, "cacheRead": 0, "requests": 0}
            for e in events:
                if e.get("kind") == "usage":
                    usage["requests"] += 1
                    for k in ("input", "output", "reasoning", "cacheRead"):
                        usage[k] += int(e.get(k) or 0)
            for k in usage:
                usage_tot[k] += usage[k]
            usage_tot["episodes"] += 1
            usage_file.write_text(json.dumps(usage_tot))
            touched = [str(p.relative_to(wd)) for p, h in before.items() if hashlib.sha1(p.read_bytes()).hexdigest() != h]
            res = _pytest(venv, wd, ep.f2p_files)
            row = {"repo": repo, "pr": pr, "path": path, "model": args.model, "harness": "pi-durable 0.99.2",
                   "f2p_pass": res["exit"] == 0 and not touched, "parse_ok": parse_ok(wd / path, path),
                   "tests_exit": res["exit"], "test_files_modified": touched, "turns": result.get("turns"),
                   "tool_calls": result.get("toolCalls"), "pi_ok": result.get("ok"), "pi_error": result.get("error"),
                   "secs": round(time.time() - t0, 1), "pi_secs": result.get("secs"), "usage": usage,
                   "events": [{k: v for k, v in e.items() if k != "text"} | ({"text": e["text"][:600]} if "text" in e else {}) for e in events],
                   "tail": "\n".join(((res.get("out") or "") + (res.get("err") or "")).strip().splitlines()[-4:])}
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print(f"{repo}#{pr}: {'PASS' if row['f2p_pass'] else 'fail'} turns={row['turns']} tools={row['tool_calls']} parse={row['parse_ok']} exit={row['tests_exit']} pi_ok={row['pi_ok']} {row['secs']}s | api in={usage['input']} out={usage['output']} req={usage['requests']} | TOTAL eps={usage_tot['episodes']} in={usage_tot['input']} out={usage_tot['output']}", flush=True)
            try:
                arena.cleanup(ROOT / "data" / "repos" / repo, wd)
            except Exception:                                      # noqa: BLE001
                pass
    print("GYM_PI_DONE", flush=True)


if __name__ == "__main__":
    main()
