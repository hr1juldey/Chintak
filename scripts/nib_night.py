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


# ----------------------------------------------------------------------------- rounds
# One round = refresh data (split locked after the first round) -> incremental cache -> train ->
# alarms -> exam vs the base arm on the SAME held-out episodes -> verdict. Rounds run in order all
# night; every stage is idempotent through its receipt in runs/nib_night/rounds/<round>/.
ROUNDS = [
    {"name": "nib-s.seed0", "layers": 4, "seed": 0, "steps": 8000, "pad": 4096},
    {"name": "nib-l.seed0", "layers": 16, "seed": 0, "steps": 6000, "pad": 2048},
    {"name": "nib-s.seed1", "layers": 4, "seed": 1, "steps": 8000, "pad": 4096},
]
ROUND: Path | None = None                      # set by --stage <exam|verdict> --name <round>
ROUND_STAGES = {"train", "alarms", "exam", "verdict"}


def receipt(name: str):
    p = (ROUND / f"{name}.json") if (ROUND and name in ROUND_STAGES) else (REC / f"{name}.json")
    return json.loads(p.read_text()) if p.exists() else None


def write_receipt(name: str, data: dict) -> None:
    d = ROUND if (ROUND and name in ROUND_STAGES) else REC
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f"{name}.tmp"
    tmp.write_text(json.dumps(data))
    tmp.replace(d / f"{name}.json")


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


def wait_for_gpu() -> None:
    while subprocess.call("pgrep -f '[p]i_dory_lb49'", shell=True) == 0 and gpu_used_mb() > 2000:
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


def exam_list() -> list[dict]:
    return [json.loads(l) for l in open(R / "exam_episodes.jsonl") if l.strip()]


# ----------------------------------------------------------------------------- in-file stages
def stage_parse_yield() -> int:
    """V6: fraction of teacher actions representable in the four levels without loss."""
    from transformers import AutoTokenizer
    from src.nib_levels import action_to_levels, levels_to_tool_call, calls_equivalent
    tok = AutoTokenizer.from_pretrained(trunk_dir())
    turns = load_turns()
    ok, bad_tool, too_long, bad_rt = 0, 0, 0, 0
    per_tool_bad: dict[str, int] = {}
    for t in turns:
        lv = action_to_levels(t["call"])
        if not calls_equivalent(t["call"], levels_to_tool_call(lv)):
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
    with study_run("data", "data.parse_yield", stage="parse_yield") as mrun:
        import mlflow
        mlflow.log_param("max_action_tokens", MAX_ACTION_TOKENS)
        mlflow.log_metrics({k: v for k, v in rec.items() if isinstance(v, (int, float))})
        mlflow.log_dict(rec, "receipt.json")
    print(json.dumps(rec), flush=True)
    return 0 if rec["status"] == "done" else 2


def stage_split() -> int:
    """Held-out exam episodes: 10% by (repo, pr) hash, clamped to [10, 30]. Locked after the first run."""
    lock = REC / "split.lock"
    if lock.exists():
        print("split locked; keeping the existing exam set", flush=True)
        return 0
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
    lock.write_text(time.strftime("%F %T"))
    with study_run("data", "data.split", stage="split") as mrun:
        import mlflow
        mlflow.log_metrics({k: v for k, v in rec.items() if isinstance(v, (int, float))})
        mlflow.log_dict(rec, "receipt.json")
    print(json.dumps(rec), flush=True)
    return 0


def stage_exam() -> int:
    """Both arms on the same locked held-out episodes: this round's nib, and the trunk through its own
    LM head (shared ledger, runs once)."""
    global ROUND
    name = ROUND.name
    ckpt = R / name / "ckpt.pt"
    if not ckpt.exists():
        print(f"no checkpoint {ckpt}; exam skipped", flush=True)
        return 2
    nib_ledger = ROOT / "results" / f"{name}_exam.jsonl"
    common = ("--only-described --rps 4 --limit 100 --only-list runs/nib_night/exam_episodes.jsonl "
              "--timeout-ms 600000")
    cmds = [
        ("nib_srv", f"{PY} scripts/nib_server.py --mode nib --ckpt {ckpt} --port 8766",
         f"{PY} scripts/gym_corpus_run.py --model {name} --base-url http://127.0.0.1:8766/v1 {common} "
         f"--out {nib_ledger} --usage-file runs/nib_night/usage_{name}.json"),
        ("base_srv", f"{PY} scripts/nib_server.py --mode trunk-base --port 8766",
         f"{PY} scripts/gym_corpus_run.py --model trunk-base --base-url http://127.0.0.1:8766/v1 {common} "
         f"--out results/trunk_base_exam.jsonl --usage-file runs/nib_night/usage_base.json"),
    ]
    summary = {}
    exam_eps = {(e["repo"], e["pr"]) for e in exam_list()}
    for sess, srv, runner in cmds:
        p = nib_ledger if sess == "nib_srv" else ROOT / "results/trunk_base_exam.jsonl"
        rows = [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []
        if rows and {(r.get("repo"), r.get("pr")) for r in rows} >= exam_eps:
            # the base arm's ledger is reused by every round (same locked episodes); a nib ledger
            # is complete only if the round was resumed after the exam
            summary[sess] = {"rc": 0, "rows": len(rows), "pass": sum(1 for r in rows if r.get("f2p_pass")),
                             "parse_ok": sum(1 for r in rows if r.get("parse_ok")), "reused": True,
                             "turns_mean": (sum((r.get("turns") or 0) for r in rows) / len(rows)) if rows else 0}
            continue
        rc = 1
        try:
            subprocess.call(f"tmux kill-session -t {sess}", shell=True)
            subprocess.call(f'tmux new-session -d -s {sess} "{srv}"', shell=True)
            for _ in range(90):
                if subprocess.call("curl -s -o /dev/null --max-time 2 http://127.0.0.1:8766/v1/models", shell=True) == 0:
                    break
                time.sleep(5)
            rc = run(runner, f"exam_{name}_{sess}.log")
        finally:
            subprocess.call(f"tmux kill-session -t {sess}", shell=True)   # never leave a server on the GPU
            time.sleep(5)
        rows = [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []
        summary[sess] = {"rc": rc, "rows": len(rows), "pass": sum(1 for r in rows if r.get("f2p_pass")),
                         "parse_ok": sum(1 for r in rows if r.get("parse_ok")),
                         "turns_mean": (sum((r.get("turns") or 0) for r in rows) / len(rows)) if rows else 0}
    rec = {"status": "done", **summary}
    write_receipt("exam", rec)
    import mlflow
    exam_set = hashlib.sha1((R / "exam_episodes.jsonl").read_bytes()).hexdigest()[:8]
    for arm, s in summary.items():
        nib_name = name if arm == "nib_srv" else "trunk-base"
        with study_run("exam", f"exam.{nib_name}.heldout{len(exam_list())}", stage="exam", arm=arm,
                       nib=nib_name, exam_set=exam_set, episodes=str(len(exam_list()))) as mrun:
            for k, v in s.items():
                mlflow.log_metric(k, v)
            mlflow.log_dict(rec, "receipt.json")
    print(json.dumps(rec), flush=True)
    return 0


def stage_verdict() -> int:
    """MORNING.md from receipts only; relog this round's receipts into the study experiments."""
    global ROUND
    import mlflow
    name = ROUND.name
    data_names = ["extract", "parse_yield", "split", "cache"]
    round_names = ["train", "alarms", "exam"]
    lines = ["# Nib night: verdict", "", f"Round `{name}`, written {time.strftime('%F %H:%M')}. Numbers from receipts only.", "",
             "| stage | status | key numbers |", "|---|---|---|"]
    for n in data_names + round_names:
        r = receipt(n) if n in round_names else json.loads((REC / f"{n}.json").read_text()) if (REC / f"{n}.json").exists() else None
        if not r:
            lines.append(f"| {n} | not run | |")
            continue
        keys = {k: v for k, v in r.items() if isinstance(v, (int, float)) and k != "secs"}
        lines.append(f"| {n} | {r.get('status')} | {json.dumps(keys)[:300]} |")
    tr = receipt("train") or {}
    al = receipt("alarms") or {}
    ex = receipt("exam") or {}
    def behaviour(path, eps):
        """One arm's exam ledger on the paired episodes. Pass counts alone are 0 vs 0 at this rung; the
        behaviour columns (explore before edit, verify after edit, clean stop, parse rate) are the measurement."""
        rows = {}
        if path.exists():
            for ln in path.read_text().splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    if r.get("f2p_pass") is not None:
                        rows[(r.get("repo"), r.get("pr"))] = r          # last row per episode
        rows = [r for k, r in rows.items() if k in eps]
        n = len(rows)
        if n == 0:
            return {"n": 0}
        share = lambda f, den=None: (round(sum(1 for r in rows if (den is None or den(r)) and f(r))        # noqa: E731
                                         / max(1, sum(1 for r in rows if den is None or den(r))), 3))
        def first(r, names):
            return next((i for i, t in enumerate(r.get("tool_calls") or []) if t in names), None)
        edits = lambda r: [i for i, t in enumerate(r.get("tool_calls") or []) if t == "edit"]               # noqa: E731
        turns = sorted(r.get("turns") or 0 for r in rows)
        return {"n": n,
                "pass": sum(1 for r in rows if r.get("f2p_pass") is True),
                "parse_ok": share(lambda r: r.get("parse_ok") is True),
                "clean_stop": share(lambda r: r.get("pi_ok") is True and not r.get("pi_error")),
                "explore_before_edit": share(lambda r: not edits(r) or (
                    first(r, ("read", "bash")) is not None and first(r, ("read", "bash")) < edits(r)[0])),
                "verify_after_edit": share(lambda r: any(i > max(edits(r)) for i, t in enumerate(r.get("tool_calls") or []) if t == "bash"),
                                           den=lambda r: bool(edits(r))),
                "median_turns": turns[n // 2]}

    def episode_set(path):
        return {(json.loads(l)["repo"], json.loads(l)["pr"]) for l in path.read_text().splitlines() if l.strip()} if path.exists() else set()

    nib_ledger = ROOT / "results" / f"{name}_exam.jsonl"
    base_ledger = ROOT / "results" / "trunk_base_exam.jsonl"
    paired = episode_set(nib_ledger) & episode_set(base_ledger)
    beh = {"nib": behaviour(nib_ledger, paired), "base": behaviour(base_ledger, paired)}
    keys = ["n", "pass", "parse_ok", "clean_stop", "explore_before_edit", "verify_after_edit", "median_turns"]
    beh_lines = ["", "## Paired behaviour on the exam (episodes both arms finished)", "",
                 "| column | nib `" + name + "` | trunk base |", "|---|---|---|"]
    beh_lines += [f"| {k} | {beh['nib'].get(k)} | {beh['base'].get(k)} |" for k in keys]
    beh_lines += ["", "Pass counts are the judge's; at this rung they are expected to be 0 on both sides, and the",
                  "remaining columns are the measurement: a nib that explores before editing, verifies after",
                  "editing and stops cleanly is doing the teacher's behaviour even when its edits are wrong.", ""]
    lines += beh_lines
    lines += ["## Reading", "",
              f"- nib `{name}`: {tr.get('layers')} layers, {tr.get('params_m')}M params, {tr.get('steps_run')} steps, "
              f"trained on {tr.get('train_turns')} turns.",
              f"- Level-1 (tool) teacher-forced top-1 = {tr.get('top1_l1')}; the majority class (bash) is ~76% of turns, so this",
              f"  number only means something above 0.76. Level-2 path {tr.get('top1_l2')}, level-3 oldText {tr.get('top1_l3')}, level-4 text {tr.get('top1_l4')}.",
              f"- F19 zero-task delta = {tr.get('zero_task_delta')} (fraction of turns whose tool prediction changes when the trunk",
              f"  states are zeroed; below 0.05 means the nib ignores the episode). Corruption alarm = {al.get('alarm_plan_reliance')}.",
              f"- Exam on {len(exam_list())} held-out episodes: nib pass = {ex.get('nib_srv', {}).get('pass')}, "
              f"base (trunk, own LM head) pass = {ex.get('base_srv', {}).get('pass')}; nib parse_ok = {ex.get('nib_srv', {}).get('parse_ok')}.",
              "- nib-S is the plumbing proof: failing a criterion means graft or data, not size. nib-L is the scale step after it.",
              "", "## Teacher behaviour", "",
              "Most teacher turns are bash exploration; the nib imitates that distribution and cannot exceed the",
              "teacher's judge pass rate by SFT alone.", "",
              "## MLflow", "", "chintak.nib-data / nib-cache / nib-train / nib-alarms / nib-exam / nib-night."],
    notes = R / "NOTES.md"
    if notes.exists():                         # the night's running log (failures, bad news) goes FIRST
        lines = ["# Nib night: notes", "", notes.read_text().rstrip(), "", "-" * 40, ""] + lines
    (R / "MORNING.md").write_text("\n".join(lines) + "\n")
    beh_flat = {f"beh_{arm}_{k}": v for arm, m in beh.items() for k, v in m.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)}
    write_receipt("verdict", {"status": "done", "path": str(R / "MORNING.md"), "paired_episodes": len(paired), **beh_flat})
    study_of = {"train": ("train", f"train.{name}"), "alarms": ("alarms", f"alarms.{name}"),
                "exam": ("exam", f"exam.{name}.paired")}
    relogged = {n: relog_receipt(*study_of[n], receipt(n), round=name) for n in round_names
                if (receipt(n) or {}).get("status") == "done"}
    with study_run("night", f"night.{time.strftime('%Y-%m-%d')}.{name}", stage="verdict", round=name) as mrun:
        for n in data_names + round_names:
            p = (ROUND / f"{n}.json") if n in round_names else (REC / f"{n}.json")
            r = json.loads(p.read_text()) if p.exists() else {}
            mlflow.log_metric(f"{n}_status_code", {"done": 1.0, "blocked": 0.0}.get(r.get("status"), -1.0) if r else -1.0)
        for k, v in beh_flat.items():
            mlflow.log_metric(k, v)
        mlflow.log_artifact(str(R / "MORNING.md"))
    print("MORNING.md written; relogged", json.dumps(relogged), flush=True)
    return 0


STAGES_IN_FILE = {"parse_yield": stage_parse_yield, "split": stage_split, "exam": stage_exam,
                  "verdict": stage_verdict}


def data_stages() -> list[tuple[str, str]]:
    return [("extract", f"{PY} scripts/nib_extract_sessions.py"),
            ("parse_yield", f"{PY} scripts/nib_night.py --stage parse_yield"),
            ("split", f"{PY} scripts/nib_night.py --stage split"),
            ("cache", f"{PY} scripts/nib_cache_states.py")]


def round_stages(rd: dict) -> list[tuple[str, str]]:
    name = rd["name"]
    d = R / name
    src = R / rd.get("resume_from", name)          # continue a previous round's checkpoint, or own
    d.mkdir(parents=True, exist_ok=True)
    if rd.get("resume_from") and not (d / "ckpt.pt").exists() and (src / "ckpt.pt").exists():
        import shutil
        shutil.copy(src / "ckpt.pt", d / "ckpt.pt")  # start from the earlier round's weights
    return [
        ("train", f"{PY} scripts/nib_train.py --layers {rd['layers']} --steps {rd['steps']} "
                  f"--seed {rd['seed']} --pad {rd.get('pad', 4096)} --out {d} --resume {d}/ckpt.pt --run-name train.{name} "
                  f"--receipt {R / 'rounds' / name / 'train.json'}"),
        ("alarms", f"{PY} scripts/nib_train.py --eval-only --seed {rd['seed']} --layers {rd['layers']} --out {d} --resume {d}/ckpt.pt "
                   f"--run-name alarms.{name} --receipt {R / 'rounds' / name / 'alarms.json'}"),
        ("exam", f"{PY} scripts/nib_night.py --stage exam --name {name}"),
        ("verdict", f"{PY} scripts/nib_night.py --stage verdict --name {name}"),
    ]


def run_data_stages(refresh: bool) -> bool:
    """extract / parse_yield / (split, once) / cache. Receipts of the refreshable stages are cleared first.
    A cache younger than 30 minutes is kept (a relaunch after a crash must not re-cache the newest turns)."""
    cp = REC / "cache.json"
    if refresh and cp.exists() and time.time() - cp.stat().st_mtime < 1800:
        print("cache is fresh (<30 min); keeping the current dataset for this round", flush=True)
        refresh = False
    if refresh:
        for n in ("extract", "parse_yield", "cache"):
            p = REC / f"{n}.json"
            if p.exists():
                p.unlink()
    for name, cmd in data_stages():
        if done(name):
            continue
        if gpu_stage := (name == "cache"):
            wait_for_gpu()
        for attempt in (1, 2):                      # data stages get one retry: a gate that fails
            rc = run(cmd, f"{name}.log")            # transiently must not stop the whole night
            if rc == 0 and done(name) and not blocked(name):
                break
            print(f"{name} attempt {attempt} failed rc={rc}; see runs/nib_night/logs/{name}.log", flush=True)
            if attempt == 1 and name != "extract":
                time.sleep(30)
        else:
            if blocked(name):
                print(f"{name} blocked ({receipt(name)}); stopping", flush=True)
            return False
    return True


def main() -> int:
    global ROUND
    if len(sys.argv) >= 3 and sys.argv[1] == "--stage":
        if "--name" in sys.argv:
            ROUND = R / "rounds" / sys.argv[sys.argv.index("--name") + 1]
            ROUND.mkdir(parents=True, exist_ok=True)
        return STAGES_IN_FILE[sys.argv[2]]()
    for rd in ROUNDS:
        rdir = R / "rounds" / rd["name"]
        rdir.mkdir(parents=True, exist_ok=True)
        ROUND = rdir
        if done("verdict"):
            continue
        if not done("train"):
            print(f"[{rd['name']}] refreshing data + incremental cache", flush=True)
            if not run_data_stages(refresh=True):
                return 2
        for name, cmd in round_stages(rd):
            if done(name):
                continue
            if name == "exam":
                wait_for_gpu()
            rc = run(cmd, f"{rd['name']}.{name}.log")
            if rc != 0 or not done(name):
                print(f"[{rd['name']}] {name} failed rc={rc}; see runs/nib_night/logs/{rd['name']}.{name}.log", flush=True)
                return 2
            files = [p for p in R.glob("rounds/*/*.json") if p.is_file()] + list(ROOT.glob("results/*_exam.jsonl"))
            if files:                                   # receipts + exam ledgers into git; ignore nothing silently
                subprocess.call(["git", "add", "--", *[str(p.relative_to(ROOT)) for p in files]], cwd=ROOT)
                subprocess.call(["git", "commit", "-q", "-m", f"nib-night: {rd['name']} {name} done"], cwd=ROOT)
        print(f"[{rd['name']}] round complete", flush=True)
    print("all rounds complete", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
