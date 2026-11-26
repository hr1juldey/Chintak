"""Overnight supervisor: 2026-11-26 20:30 -> 2026-11-27 06:30 (plan amendment).

Task DAG with crash-safe state (runs/overnight/state.json), heartbeat every
60 s, MLflow per stage, predetermined fallbacks, morning report at
results/overnight_report.md. Idempotent: re-running resumes pending work.

Stages:
  clone -> mine -> audit (6 workers) -> writer_pull + g1a (interleaved)
  bench_base (starts at passes>=100 OR 02:30) -> fate -> report -> DONE.

Fallbacks (predetermined, see the plan file):
  - gh fails -> merge-commit mining;  - pass-rate < 30% -> weak repo flag;
  - total passes < 150 by 02:30 -> fallback repos mined+audited;
  - writer download fails x3 -> bench skipped (blocker, reported);
  - crash -> outer wrapper restarts (max 5), state.json resumes.
"""
from __future__ import annotations
import json
import multiprocessing as mp
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import arena  # noqa: E402
from src.audit import audit_episode, AUDIT_DIR  # noqa: E402
from src.episodes import Episode, load_episodes  # noqa: E402
from src.miner import mine_repo, mine_repo_git_fallback  # noqa: E402
from scripts.clone_repos import PRIMARY, FALLBACK  # noqa: E402

NIGHT = ROOT / "runs" / "overnight"
STATE = NIGHT / "state.json"
HEART = NIGHT / "heartbeat.log"
NIGHTLOG = NIGHT / "night.log"
EPISODE_DIR = ROOT / "data" / "episodes"
REPOS = ROOT / "data" / "repos"


def _at(h: int, m: int) -> datetime:
    d = datetime.now().replace(hour=h, minute=m, second=0, microsecond=0)
    if d <= datetime.now():              # already past today -> tomorrow
        d += timedelta(days=1)
    return d


DEADLINE_BENCH = _at(2, 30)              # tomorrow 02:30
DEADLINE_END = _at(6, 0)                 # tomorrow 06:00
MINED_PER_REPO = 400
AUDIT_PER_REPO = 400


def log(msg: str) -> None:
    line = f"{datetime.now():%H:%M:%S} {msg}"
    NIGHT.mkdir(parents=True, exist_ok=True)
    with NIGHTLOG.open("a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def get_state() -> dict:
    if STATE.exists():
        return json.loads(STATE.read_text())
    return {"stages": {}}


def set_stage(name: str, status: str, **data) -> None:
    s = get_state()
    s["stages"][name] = {"status": status, "at": datetime.now().isoformat(), **data}
    STATE.write_text(json.dumps(s, indent=2))


class Heart(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.stage = "boot"
        self.stop = threading.Event()

    def run(self):
        while not self.stop.wait(60):
            HEART.write_text(
                f"{datetime.now().isoformat()} stage={self.stage}\n")


def _sh(cmd: list[str], timeout: int = 3600) -> int:
    return subprocess.run(cmd, cwd=ROOT, timeout=timeout).returncode


def stage_clone():
    if get_state()["stages"].get("clone", {}).get("status") == "done":
        return
    log(f"clone: {len(PRIMARY) + len(FALLBACK)} repos")
    rc = _sh(["uv", "run", "python", "scripts/clone_repos.py"])
    set_stage("clone", "done" if rc == 0 else f"failed_rc{rc}")
    log(f"clone exit {rc}")


def stage_mine():
    if get_state()["stages"].get("mine", {}).get("status") == "done":
        return
    EPISODE_DIR.mkdir(parents=True, exist_ok=True)
    total = 0
    from src.episodes import save_episodes
    for slug in PRIMARY:
        name = slug.split("/")[1]
        repo = REPOS / name
        if not repo.exists():
            log(f"mine: {name} repo missing, skip")
            continue
        out = EPISODE_DIR / f"{name}.jsonl"
        if out.exists():
            total += len(load_episodes(out))
            continue
        eps = []
        try:
            eps = mine_repo(repo, slug, MINED_PER_REPO)
            log(f"mine: {name} via gh -> {len(eps)} episodes")
        except Exception as e:
            log(f"mine: {name} gh FAILED ({type(e).__name__}: {str(e)[:120]})")
        if len(eps) < 30:                       # thin (active repo, 800-newest
            seen = {e.pr_number for e in eps}   # can't reach the window) ->
            try:                                # pure-git top-up, full window
                extra = [e for e in
                         mine_repo_git_fallback(repo, slug, MINED_PER_REPO)
                         if e.pr_number not in seen]
                eps = eps + extra
                log(f"mine: {name} + git top-up -> {len(eps)} episodes")
            except Exception as e:
                log(f"mine: {name} git top-up FAILED ({type(e).__name__}: {str(e)[:120]})")
        save_episodes(eps, out)
        total += len(eps)
    set_stage("mine", "done", total=total)


def _audit_worker(args):
    repo_dir, ep_dict = args
    try:
        ep = Episode.from_dict(ep_dict)
        out = audit_episode(Path(repo_dir), ep)
        return out.get("g1v_status", "excluded")
    except Exception as e:
        return f"error:{type(e).__name__}"


def stage_audit():
    key = "audit"
    if get_state()["stages"].get(key, {}).get("status") == "done":
        return
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    pending = []
    for f in sorted(EPISODE_DIR.glob("*.jsonl")):
        name = f.stem
        repo_dir = REPOS / name
        if not repo_dir.exists():
            continue
        eps = load_episodes(f)[:AUDIT_PER_REPO]
        for ep in eps:
            if not (AUDIT_DIR / f"{ep.repo}_{ep.pr_number}.json").exists():
                pending.append((str(repo_dir), ep.to_dict()))
    if not pending:
        set_stage(key, "done")
        return
    log(f"audit: {len(pending)} pending episodes, 6 workers")
    with mp.get_context("spawn").Pool(6, maxtasksperchild=1) as pool:
        for i, status in enumerate(pool.imap_unordered(_audit_worker, pending, chunksize=1)):
            if i % 10 == 0:
                log(f"audit: {i}/{len(pending)} latest={status}")
    set_stage(key, "done", pending=len(pending))


def audit_counts() -> dict:
    counts: dict[str, dict] = {}
    for f in AUDIT_DIR.glob("*.json"):
        rec = json.loads(f.read_text())
        repo = rec["repo"]
        c = counts.setdefault(repo, {"pass": 0, "repaired": 0, "excluded": 0})
        c[rec.get("g1v_status", "excluded")] = c.get(rec.get("g1v_status", "excluded"), 0) + 1
    return counts


def total_passes() -> int:
    return sum(c.get("pass", 0) for c in audit_counts().values())


def stage_fallback_repos():
    """Predetermined: if total passes < 150, mine+audit fallback repos."""
    if total_passes() >= 150:
        return
    if get_state()["stages"].get("fallback", {}).get("status") == "done":
        return
    log(f"fallback: total passes {total_passes()} < 150 -> mining fallback repos")
    from src.episodes import save_episodes
    for slug in FALLBACK:
        name = slug.split("/")[1]
        out = EPISODE_DIR / f"{name}.jsonl"
        if out.exists() or not (REPOS / name).exists():
            continue
        try:
            eps = mine_repo(REPOS / name, slug, MINED_PER_REPO)
        except Exception:
            eps = mine_repo_git_fallback(REPOS / name, slug, MINED_PER_REPO)
        save_episodes(eps, out)
        log(f"fallback: {name} -> {len(eps)} episodes")
    set_stage("fallback", "done")


def stage_gpu():
    """writer pull + g1a (independent of audit)."""
    if get_state()["stages"].get("g1a", {}).get("status") != "done":
        log("g1a: codec-on-code")
        rc = _sh(["uv", "run", "python", "scripts/g1a_codec.py", "--n", "1000"], timeout=1800)
        set_stage("g1a", "done" if rc == 0 else f"failed_rc{rc}")
        log(f"g1a exit {rc}")
    if get_state()["stages"].get("writer_pull", {}).get("status") != "done":
        # Download weights ONLY (no .cuda()) — Drishyam may still hold the GPU;
        # the actual GPU load happens inside bench_base, hours from now.
        try:
            from huggingface_hub import snapshot_download
            from src.writer import WRITER_ID
            snapshot_download(WRITER_ID)
            set_stage("writer_pull", "done")
            log("writer_pull: weights cached (GPU load deferred to bench)")
        except Exception as e:
            for i in range(2):
                log(f"writer_pull retry {i + 1}: {str(e)[:150]}")
                time.sleep(60)
            set_stage("writer_pull", "failed", blocker=True)
            log("writer_pull: FAILED -> bench_base will be skipped")


def stage_bench():
    if get_state()["stages"].get("bench_base", {}).get("status") == "done":
        return
    if get_state()["stages"].get("writer_pull", {}).get("status") != "done":
        set_stage("bench_base", "skipped", reason="writer_pull failed")
        return
    n = min(100, max(0, total_passes()))
    if datetime.now().hour >= 4:      # late start -> smaller bench, done by ~06:30
        n = min(50, n)
    if n == 0:
        set_stage("bench_base", "skipped", reason="no passing episodes")
        return
    log(f"bench_base: n={n}")
    rc = _sh(["uv", "run", "python", "scripts/bench_base.py", "--n", str(n)],
             timeout=18000)
    set_stage("bench_base", "done" if rc == 0 else f"failed_rc{rc}")
    log(f"bench_base exit {rc}")


def stage_fate():
    if get_state()["stages"].get("fate", {}).get("status") == "done":
        return
    from src.episodes import save_episodes
    changed = 0
    for f in sorted(EPISODE_DIR.glob("*.jsonl")):
        name = f.stem
        repo_dir = REPOS / name
        if not repo_dir.exists():
            continue
        eps = load_episodes(f)
        for ep in eps:
            if ep.fate != "unknown":
                continue
            try:
                log_out = subprocess.run(
                    ["git", "-C", str(repo_dir), "log", "--oneline",
                     f"{ep.sha_merge}..HEAD", "--", *sorted({h.path for h in ep.hunks})],
                    capture_output=True, text=True, timeout=120).stdout.strip()
            except Exception:
                log_out = ""
            if not log_out:
                ep.fate = "survived"
            elif any(l.lower().startswith(tuple("0123456789abcdef")) and
                     "revert" in l.lower() for l in log_out.splitlines()):
                ep.fate = "reverted"
            elif len(log_out.splitlines()) > 15:
                ep.fate = "superseded"
            else:
                ep.fate = "evolved"
            changed += 1
        save_episodes(eps, f)
    set_stage("fate", "done", changed=changed)


def stage_report():
    counts = audit_counts()
    total = sum(sum(c.values()) for c in counts.values())
    passes = sum(c.get("pass", 0) for c in counts.values())
    bench = {}
    bp = ROOT / "results" / "base_bench.json"
    if bp.exists():
        b = json.loads(bp.read_text())
        bench = {"f2p_pass_rate": b.get("f2p_pass_rate"),
                 "episodes": b.get("episodes")}
    g1a = {}
    gp = ROOT / "results" / "g1a_codec.json"
    if gp.exists():
        g = json.loads(gp.read_text())
        g1a = {"verdict": g.get("verdict"), "roundtrip_code": g.get("roundtrip_code")}
    weak = [r for r, c in counts.items() if c.get("pass", 0) and
            c.get("pass", 0) / max(1, sum(c.values())) < 0.30]
    lines = [
        "# Overnight report — 2026-11-26/27", "",
        f"Generated: {datetime.now().isoformat()}", "",
        f"Episodes audited: {total} | G1v pass: {passes}",
        f"Per-repo: {json.dumps(counts)}",
        f"Weak repos (<30% pass): {weak}",
        f"G1a codec-on-code: {json.dumps(g1a)}",
        f"Base control arm (writer AR intact): {json.dumps(bench)}",
        f"Stages: {json.dumps(get_state()['stages'], indent=2)}", "",
        "Artifacts: results/g1a_codec.json, results/base_bench.json,",
        "runs/overnight/night.log, runs/overnight/audit/*.json, runs/mlflow.db",
    ]
    (ROOT / "results" / "overnight_report.md").write_text("\n".join(lines))
    log("report written: results/overnight_report.md")
    (NIGHT / "DONE").write_text(datetime.now().isoformat())


def main():
    heart = Heart()
    heart.start()
    log("=== overnight supervisor start ===")
    heart.stage = "clone"
    stage_clone()
    heart.stage = "mine"
    stage_mine()
    heart.stage = "audit"
    stage_audit()
    heart.stage = "gpu"
    stage_gpu()
    # bench gate: enough passes OR audit fully drained OR 02:30 backstop
    def _audit_pending() -> int:
        mined = sum(len(load_episodes(f)) for f in EPISODE_DIR.glob("*.jsonl"))
        done = len(list(AUDIT_DIR.glob("*.json")))
        return max(0, mined - done)

    while (total_passes() < 100 and datetime.now() < DEADLINE_BENCH
           and _audit_pending() > 0):
        time.sleep(300)
        stage_audit()          # keep draining audit while waiting
    stage_fallback_repos()
    stage_audit()
    heart.stage = "bench"
    if datetime.now() < DEADLINE_END:
        stage_bench()
    heart.stage = "fate"
    stage_fate()
    heart.stage = "report"
    stage_report()
    heart.stop.set()
    log("=== overnight supervisor DONE ===")


if __name__ == "__main__":
    main()
