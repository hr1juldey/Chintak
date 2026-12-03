#!/usr/bin/env python
"""Night supervisor: idempotent stages with receipts + MLflow; waits for the GPU.

Every stage writes runs/nib_night/receipts/<stage>.json ({"status": "done"|"blocked", ...})
and runs inside an MLflow run of experiment `nib-night`. Done stages are skipped on restart
(power-cut recovery). GPU stages wait until Dory's LB49 process is gone and the GPU is free.

  /home/riju279/.local/bin/uv run python scripts/nib_night.py                 # supervisor
  /home/riju279/.local/bin/uv run python scripts/nib_night.py --stage parse_yield
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.tracking import study_run, relog_receipt          # noqa: E402

R = ROOT / "runs" / "nib_night"
REC = R / "receipts"
PY = "/home/riju279/.local/bin/uv run python"
MAX_ACTION_TOKENS = 1024


def receipt(name: str):
    p = REC / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def write_receipt(name: str, data: dict) -> None:
    REC.mkdir(parents=True, exist_ok=True)
    tmp = REC / f"{name}.tmp"
    tmp.write_text(json.dumps(data))
    tmp.replace(REC / f"{name}.json")


def done(name: str) -> bool:
    r = receipt(name)
    return bool(r and r.get("status") == "done")


def blocked(name: str) -> bool:
    r = receipt(name)
    return bool(r and r.get("status") == "blocked")


def run(cmd: str, log: str) -> int:
    (R / "logs").mkdir(parents=True, exist_ok=True)
    with open(R / "logs" / log, "a") as fh:
        fh.write(f"\n=== {time.strftime('%F %T')} {cmd}\n")
        fh.flush()
        return subprocess.call(cmd, shell=True, cwd=ROOT, stdout=fh, stderr=fh)


def gpu_used_mb() -> int:
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"])
    return int(out.split()[0])


def dory_running() -> bool:
    return subprocess.call("pgrep -f pi_dory_lb49", shell=True) == 0


def wait_for_gpu() -> None:
    while dory_running() and gpu_used_mb() > 2000:
        time.sleep(60)
    subprocess.call("tmux kill-session -t dory_srv", shell=True)
    for _ in range(12):
        if gpu_used_mb() < 2000:
            return
        time.sleep(5)


def trunk_dir() -> str:
    base = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-1.5B/snapshots"
    return str(next(p for p in base.iterdir() if p.is_dir()))


def load_turns() -> list[dict]:
    return [json.loads(l) for l in open(R / "turns.jsonl") if l.strip()]


# ----------------------------------------------------------------------------- in-file stages
def stage_parse_yield() -> int:
    """V6: fraction of teacher actions representable in the four levels without loss."""
    from transformers import AutoTokenizer
    from src.nib_levels import action_to_levels, levels_to_tool_call, END
    tok = AutoTokenizer.from_pretrained(trunk_dir())
    turns = load_turns()
    ok, bad_tool, too_long, bad_rt = 0, 0, 0, 0
    per_tool_bad: dict[str, int] = {}
    for t in turns:
        lv = action_to_levels(t["call"])
        if levels_to_tool_call(lv) != t["call"]:
            bad_tool += 1
            per_tool_bad[lv["tool"]] = per_tool_bad.get(lv["tool"], 0) + 1
            continue
        parts = [lv["tool"], lv["path"], lv["old"], lv["new"]]
        if any(tok.decode(tok.encode(s, add_special_tokens=False), skip_special_tokens=False) != s for s in parts if s):
            bad_rt += 1
            per_tool_bad[lv["tool"]] = per_tool_bad.get(lv["tool"], 0) + 1
            continue
        n = sum(len(tok.encode(s, add_special_tokens=False)) for s in parts) + 4 * 1 + 1
        if n > MAX_ACTION_TOKENS:
            too_long += 1
            per_tool_bad[lv["tool"]] = per_tool_bad.get(lv["tool"], 0) + 1
            continue
        ok += 1
    y = ok / max(1, len(turns))
    rec = {"status": "done" if y >= 0.95 else "blocked", "yield": round(y, 4), "turns": len(turns),
           "ok": ok, "not_roundtrip_tool": bad_tool, "tokenizer_roundtrip_fail": bad_rt,
           "too_long": too_long, "bad_per_tool": per_tool_bad}
    write_receipt("parse_yield", rec)
    with study_run("data", "data.parse_yield", stage="parse_yield") as run:
        import mlflow
        mlflow.log_param("max_action_tokens", MAX_ACTION_TOKENS)
        mlflow.log_metrics({k: v for k, v in rec.items() if isinstance(v, (int, float))})
        mlflow.log_dict(rec, "receipt.json")
    print(json.dumps(rec), flush=True)
    return 0 if rec["status"] == "done" else 2


def stage_split() -> int:
    """Held-out exam episodes: 10% by (repo, pr) hash, clamped to [10, 30]."""
    turns = load_turns()
    eps = sorted({(t["repo"], t["pr"]) for t in turns})
    scored = sorted(eps, key=lambda e: hashlib.sha1(f"{e[0]}#{e[1]}".encode()).hexdigest())
    k = min(30, max(10, len(eps) // 10)) if len(eps) >= 20 else min(len(eps), 5)
    exam = scored[:k]
    with open(R / "exam_episodes.jsonl", "w") as fh:
        for repo, pr in exam:
            fh.write(json.dumps({"repo": repo, "pr": pr}) + "\n")
    n_tr = sum(1 for t in turns if (t["repo"], t["pr"]) not in set(exam))
    rec = {"status": "done", "episodes_total": len(eps), "exam_episodes": k, "train_turns": n_tr,
           "exam_turns": len(turns) - n_tr, "leakage_note": "split by episode, not by repo (plumbing proof only)"}
    write_receipt("split", rec)
    with study_run("data", "data.split", stage="split") as run:
        import mlflow
        mlflow.log_metrics({k: v for k, v in rec.items() if isinstance(v, (int, float))})
        mlflow.log_dict(rec, "receipt.json")
    print(json.dumps(rec), flush=True)
    return 0


def stage_exam() -> int:
    """Both arms on the same held-out episodes: nib-S via nib_server, base trunk via its own LM head."""
    if not (R / "nib_s" / "ckpt.pt").exists():
        print("no nib checkpoint; exam skipped", flush=True)
        return 2
    common = ("--only-described --rps 4 --limit 100 --only-list runs/nib_night/exam_episodes.jsonl "
              "--timeout-ms 600000")
    cmds = [
        ("nib_srv", f"{PY} scripts/nib_server.py --mode nib --ckpt runs/nib_night/nib_s/ckpt.pt --port 8766",
         f"{PY} scripts/gym_corpus_run.py --model nib-s --base-url http://127.0.0.1:8766/v1 {common} "
         f"--out results/nib_s_exam.jsonl --usage-file runs/nib_night/usage_nib_s.json"),
        ("base_srv", f"{PY} scripts/nib_server.py --mode trunk-base --port 8766",
         f"{PY} scripts/gym_corpus_run.py --model trunk-base --base-url http://127.0.0.1:8766/v1 {common} "
         f"--out results/trunk_base_exam.jsonl --usage-file runs/nib_night/usage_base.json"),
    ]
    summary = {}
    for sess, srv, runner in cmds:
        subprocess.call(f"tmux kill-session -t {sess}", shell=True)
        subprocess.call(f'tmux new-session -d -s {sess} "{srv}"', shell=True)
        for _ in range(60):
            if subprocess.call("curl -s -o /dev/null --max-time 2 http://127.0.0.1:8766/v1/models", shell=True) == 0:
                break
            time.sleep(5)
        rc = run(runner, f"exam_{sess}.log")
        subprocess.call(f"tmux kill-session -t {sess}", shell=True)
        rows = []
        p = ROOT / ("results/nib_s_exam.jsonl" if sess == "nib_srv" else "results/trunk_base_exam.jsonl")
        if p.exists():
            rows = [json.loads(l) for l in open(p) if l.strip()]
        summary[sess] = {"rc": rc, "rows": len(rows), "pass": sum(1 for r in rows if r.get("f2p_pass")),
                         "parse_ok": sum(1 for r in rows if r.get("parse_ok")),
                         "turns_mean": (sum((r.get("turns") or 0) for r in rows) / len(rows)) if rows else 0}
    rec = {"status": "done", **summary}
    write_receipt("exam", rec)
    import mlflow
    exam_set = hashlib.sha1((R / "exam_episodes.jsonl").read_bytes()).hexdigest()[:8]
    for arm, s in summary.items():
        nib_name = "nib-s" if arm == "nib_srv" else "trunk-base"
        with study_run("exam", f"exam.{nib_name}.heldout{len(exam_list())}", stage="exam", arm=arm,
                       nib=nib_name, exam_set=exam_set, episodes=str(len(exam_list()))) as run:
            for k, v in s.items():
                mlflow.log_metric(k, v)
            mlflow.log_dict(rec, "receipt.json")
    print(json.dumps(rec), flush=True)
    return 0


def exam_list() -> list[dict]:
    return [json.loads(l) for l in open(R / "exam_episodes.jsonl") if l.strip()]


def stage_verdict() -> int:
    import mlflow
    names = ["extract", "parse_yield", "split", "cache", "train_nib_s", "alarms", "exam"]
    lines = ["# Nib night: morning verdict", "", f"Written {time.strftime('%F %H:%M')}. Numbers from receipts only.", "",
             "| stage | status | key numbers |", "|---|---|---|"]
    study_of = {"extract": ("data", "data.extract"), "parse_yield": ("data", "data.parse_yield"),
                "split": ("data", "data.split"), "cache": ("cache", "cache.states"),
                "train_nib_s": ("train", "train.nib-s.seed0"), "alarms": ("alarms", "alarms.nib-s.seed0"),
                "exam": ("exam", "exam.paired.heldout")}
    relogged = {}
    for n in names:
        r = receipt(n)
        if not r:
            lines.append(f"| {n} | not run | |")
            continue
        st = r.get("status")
        keys = {k: v for k, v in r.items() if isinstance(v, (int, float)) and k not in ("secs",)}
        lines.append(f"| {n} | {st} | {json.dumps(keys)[:300]} |")
        if st == "done":                       # idempotent import into the study experiments
            study, name = study_of[n]
            relogged[n] = relog_receipt(study, name, r, stage=n)
    lines += ["", "## Reading", "",
              "- nib-S is the plumbing proof (4 layers, ~43M). Pass = per-level top-1 well above the majority class on all four levels,",
              "  F17 shift test and F19 zero-task test pass, and at least one judge-accepted edit in the exam.",
              "- The base arm is the same frozen trunk answering through its own LM head on the same held-out episodes.",
              "- If nib-S fails any criterion the graft or the data is wrong, not the size; nib-L (16 layers) waits.",
              "", "## Teacher behaviour note", "",
              "Most teacher turns are bash exploration; the nib imitates that distribution and cannot exceed the",
              "teacher's judge pass rate by SFT alone.", "",
              "## MLflow", "", "Experiments: chintak.nib-data / nib-cache / nib-train / nib-alarms / nib-exam / nib-night.",
              "Relogged receipt runs: " + json.dumps(relogged)]
    (R / "MORNING.md").write_text("\n".join(lines) + "\n")
    write_receipt("verdict", {"status": "done", "path": str(R / "MORNING.md")})
    with study_run("night", f"night.{time.strftime('%Y-%m-%d')}", stage="verdict") as run:
        for n in names:
            r = receipt(n)
            mlflow.log_metric(f"{n}_status_code", {"done": 1.0, "blocked": 0.0}.get(r.get("status"), -1.0) if r else -1.0)
        mlflow.log_artifact(str(R / "MORNING.md"))
    print("MORNING.md written", flush=True)
    return 0


STAGES_IN_FILE = {"parse_yield": stage_parse_yield, "split": stage_split, "exam": stage_exam,
                  "verdict": stage_verdict}

PIPELINE = [  # (name, needs_gpu, command)
    ("extract", False, f"{PY} scripts/nib_extract_sessions.py"),
    ("parse_yield", False, f"{PY} scripts/nib_night.py --stage parse_yield"),
    ("split", False, f"{PY} scripts/nib_night.py --stage split"),
    ("cache", True, f"{PY} scripts/nib_cache_states.py"),
    ("train_nib_s", True, f"{PY} scripts/nib_train.py --turns runs/nib_night/turns.jsonl "
                          f"--states runs/nib_night/states --exam runs/nib_night/exam_episodes.jsonl "
                          f"--layers 4 --steps 2000 --out runs/nib_night/nib_s --resume runs/nib_night/nib_s/ckpt.pt"),
    ("alarms", True, f"{PY} scripts/nib_train.py --eval-only --out runs/nib_night/nib_s"),
    ("exam", True, f"{PY} scripts/nib_night.py --stage exam"),
    ("verdict", False, f"{PY} scripts/nib_night.py --stage verdict"),
]


def refresh_data_stages() -> None:
    """Right before the GPU phase, re-run the cheap CPU stages so the night uses the latest passes."""
    for n in ("extract", "parse_yield", "split"):
        p = REC / f"{n}.json"
        if p.exists():
            p.unlink()


def main() -> int:
    if len(sys.argv) >= 3 and sys.argv[1] == "--stage":
        return STAGES_IN_FILE[sys.argv[2]]()
    refreshed = False
    for name, gpu, cmd in PIPELINE:
        if done(name):
            continue
        if blocked(name):
            print(f"{name} blocked ({receipt(name)}); stopping the chain", flush=True)
            break
        if gpu and not refreshed:
            wait_for_gpu()
            refresh_data_stages()
            refreshed = True
            for n, g, c in PIPELINE[:3]:          # re-run the data stages now that the GPU wait is over
                if run(c, f"{n}.log") != 0 or not done(n):
                    print(f"{n} failed on refresh; stopping", flush=True)
                    return 2
            if blocked("parse_yield"):
                print("parse_yield blocked on refresh; stopping", flush=True)
                break
        rc = run(cmd, f"{name}.log")
        if rc != 0 or not done(name):
            print(f"{name} failed rc={rc}; see runs/nib_night/logs/{name}.log", flush=True)
            break
        subprocess.call(f"git add runs/nib_night/receipts results/*exam*.jsonl && git commit -q -m 'nib-night: stage {name}'", shell=True, cwd=ROOT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
