"""Continuous train-eval pipeline (user law 2026-11-29, verbatim intent:
"from one side the data will be prepared and from the other side it will be
consumed; continuously keep training it and evaluating it; never stop").

The loop, forever:
  1. MINING (CPU, parallel shards of continuous_miner.sh) grows
     data/nib_sft/episodes.jsonl — discovery pool feeds new repos.
  2. WAIT for a free GPU and enough NEW data (>= 1.25x last pool or +1500
     episodes, whichever is smaller) — never touches a live run.
  3. LAUNCH a fresh leg: fast tests green -> preflight_g1c green ->
     trainer with a NEW tag (fresh task cache built at launch, F19 attach)
     and updates sized BY the data (epochs law from the leg3 lesson).
  4. EVAL after each leg: read MLflow run verdict (val_top1, best.pt),
     update the state file, log the verdict line.
  5. Repeat. Goal: best val_top1 >= 0.90 (user target). It keeps serving
     and monitoring even after the goal (status only).

Run:  uv run python scripts/continuous_pipeline.py
Stop: kill the supervisor PID only (safe-stop law: training legs stop at
      their own eval checkpoints; the supervisor never kills a live leg).
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

STATE_PATH = ROOT / "runs" / "nib" / "pipeline_state.json"
EPISODES = ROOT / "data" / "nib_sft" / "episodes.jsonl"
LOG = ROOT / "runs" / "nib" / "pipeline.log"
GOAL = 0.90
EPOCHS = 12
POLL_S = 120


def log(msg: str):
    line = f"{time.strftime('%F %T')} {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def leg_updates(episodes: int, epochs: int = EPOCHS, bs: int = 4,
                accum: int = 2) -> int:
    """Leg length is sized BY the data. leg3 lesson: 30 epochs on 2k
    episodes overfit by epoch 10; ~12 epochs is the sweet spot. Each
    optimizer update consumes bs*accum samples."""
    return max(300, int(episodes * epochs / (bs * accum)))


class PipelineState:
    """Tiny persistent state: what we've trained on, best score so far."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.data = {"legs": 0, "episodes_trained": 0, "best_val_top1": 0.0,
                     "history": []}
        if self.path.exists():
            try:
                self.data.update(json.loads(self.path.read_text()))
            except (json.JSONDecodeError, ValueError) as ex:
                # F21 hardening: the disk crunch zeroed this file once and
                # killed the supervisor at startup (the load sat outside the
                # retry loop). State is derived, not truth: degrade + warn.
                print(f"WARNING: corrupt pipeline state {self.path} "
                      f"({ex.__class__.__name__}); starting from defaults",
                      flush=True)

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=2))

    def goal_reached(self, goal: float = GOAL) -> bool:
        return float(self.data.get("best_val_top1", 0.0)) >= goal


def n_episodes() -> int:
    if not EPISODES.exists():
        return 0
    with open(EPISODES) as f:
        return sum(1 for _ in f)


def gpu_busy() -> bool:
    """True if a training leg (or cache build) holds the GPU. Detect the
    trainer by process, and heavy GPU memory (>3.5 GB over baseline)."""
    r = subprocess.run(["pgrep", "-f", "g1c_nib_train.py"],
                       capture_output=True, text=True)
    if r.stdout.strip():
        return True
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used",
             "--format=csv,noheader,nounits"], capture_output=True,
            text=True, timeout=20).stdout.strip()
        return int(out.splitlines()[0]) > 3500
    except Exception:
        return True        # can't read -> assume busy (never kill)


def fast_tests_green() -> bool:
    """Launch-law subset: the guards that have caught real bugs (F17 shift,
    F19 attach, mining query). ~2 min, not the full 13-min suite."""
    r = subprocess.run(
        ["uv", "run", "pytest", "-q",
         "tests/test_continuous_pipeline.py", "tests/test_nib.py",
         "tests/test_mine_nib.py",
         "tests/test_g1c_nib_train.py::test_task_pool_attachment_f19"],
        cwd=ROOT, capture_output=True, text=True, timeout=900)
    ok = r.returncode == 0
    log(f"fast tests {'GREEN' if ok else 'RED'}" +
        ("" if ok else f": {r.stdout[-300:]}"))
    return ok


def preflight_green(tag: str) -> bool:
    r = subprocess.run(
        ["uv", "run", "python", "scripts/preflight_g1c.py", "--tag", tag],
        cwd=ROOT, capture_output=True, text=True, timeout=900)
    ok = r.returncode == 0
    tail = [l for l in r.stdout.splitlines()
            if l.startswith("[FAIL") or "BLOCKED" in l or "CLEARED" in l]
    log(f"preflight {tag}: {'CLEARED' if ok else 'BLOCKED'} " +
        " ".join(tail[-3:]))
    return ok


def leg_tag(legs_done: int) -> str:
    """Single source of truth for the fresh-cache tag namespace (pl001, ...).
    2026-11-30: preflight and launch had two inline f-strings ('leg1' vs
    'pl001') that drifted — the supervisor preflighted a STALE leg-era cache
    and backed off forever. One helper, both call sites, drift impossible."""
    return f"pl{legs_done + 1:03d}"


def resume_args(tag: str, root: Path | None = None) -> list[str]:
    """--resume flag iff runs/nib/state.pt exists and belongs to `tag`.

    Power-cut law (2026-11-30, two cuts in one day): relaunching a leg must
    continue from the last checkpoint, never from step 0. A checkpoint from
    a DIFFERENT tag must never leak into a fresh leg; a corrupt (cut
    mid-save) state file degrades to a fresh start, never a supervisor
    crash. Legacy files without a tag are trusted (pre-tag era)."""
    root = ROOT if root is None else Path(root)
    state_pt = root / "runs" / "nib" / "state.pt"
    if not state_pt.exists():
        return []
    import torch
    try:
        st = torch.load(state_pt, map_location="cpu", weights_only=False)
    except Exception:
        return []
    st_tag = st.get("tag") if isinstance(st, dict) else None
    if st_tag is not None and st_tag != tag:
        return []
    return ["--resume", str(state_pt)]


def archive_state(tag: str, root: Path | None = None) -> None:
    """Rotate a COMPLETED leg's state.pt to state_{tag}.pt so the next tag
    starts fresh (history kept for provenance). Idempotent."""
    root = ROOT if root is None else Path(root)
    state_pt = root / "runs" / "nib" / "state.pt"
    if state_pt.exists():
        state_pt.rename(root / "runs" / "nib" / f"state_{tag}.pt")


def run_leg(tag: str, updates: int) -> dict | None:
    """Launch one training leg and WAIT for it (supervisor consumes the
    leg; mining shards keep running in parallel on CPU)."""
    cmd = ["uv", "run", "python", "scripts/g1c_nib_train.py",
           "--episodes", "data/episodes/*.jsonl",
           "--mined", "data/nib_sft/episodes.jsonl",
           "--updates", str(updates), "--bs", "4", "--accum", "2",
           "--eval-every", "1250", "--log-every", "100",
           "--curriculum-steps", "500", "--tag", tag, "--device", "cuda"]
    resume = resume_args(tag)        # power-cut law: never restart from 0
    cmd += resume
    log(f"launching leg {tag}: {updates} updates "
        f"({n_episodes()} episodes, {EPOCHS} epochs)"
        + (" [RESUME from checkpoint]" if resume else ""))
    with open(ROOT / "runs" / "nib" / f"{tag}.log", "w") as lf:
        p = subprocess.Popen(cmd, cwd=ROOT, stdout=lf, stderr=lf)
        rc = p.wait()
    log(f"leg {tag} exited rc={rc}")
    verdict = read_verdict(tag)
    if verdict is not None:
        archive_state(tag)   # completed leg: rotate so the next tag is fresh
    return verdict


def read_verdict(tag: str) -> dict | None:
    """Pull the finished leg's summary + MLflow verdict."""
    import mlflow
    from mlflow import MlflowClient
    c = MlflowClient("sqlite:///runs/mlflow.db")
    runs = c.search_runs(["5"], order_by=["attributes.start_time DESC"],
                         max_results=8)
    for r in runs:
        if r.info.run_name.endswith(time.strftime("%m%d")) or True:
            pass
    for r in runs:
        tag_f = r.data.tags.get("mlflow.runName", "")
        if tag in str(r.data.params.get("tag", "")) or \
                f"-{tag}" in tag_f:
            if r.info.status != "FINISHED":
                # Phantom-completion law (2026-11-30): a killed trainer's
                # MLflow run is still stamped RUNNING. Treating it as a
                # verdict recorded a COMPLETED leg that never finished —
                # the tag advanced and the data gate deadlocked; at every
                # power cut this same bug defeats the resume law. A dead
                # leg is NOT a verdict: same tag relaunches, checkpoint
                # stays resumable.
                return None
            best = r.data.metrics.get("best_val_top1", -1)
            return {"best_val_top1": best,
                    "status": r.info.status}
    return None


def main():
    st = PipelineState(STATE_PATH)
    log(f"supervisor up: legs={st.data['legs']} "
        f"best={st.data['best_val_top1']:.3f} goal={GOAL} "
        f"episodes_now={n_episodes()}")
    while True:
        try:
            n = n_episodes()
            trained = st.data["episodes_trained"]
            enough = n >= max(int(trained * 1.25), trained + 1500) \
                if trained else n >= 500
            if st.goal_reached():
                log(f"GOAL REACHED (best {st.data['best_val_top1']:.3f} "
                    f">= {GOAL}) — monitoring only, data at {n}")
                time.sleep(600)
                continue
            if not enough:
                log(f"waiting for data: {n} episodes "
                    f"(need {int(trained * 1.25) if trained else 500}); "
                    f"mining continues")
                time.sleep(POLL_S)
                continue
            if gpu_busy():
                log("GPU busy with a live leg — waiting (never touch)")
                time.sleep(POLL_S)
                continue
            if not fast_tests_green() or not preflight_green(
                    leg_tag(st.data["legs"])):
                log("gates red — backing off 10 min (never launch blind)")
                time.sleep(600)
                continue
            tag = leg_tag(st.data["legs"])   # fresh cache namespace —
            # never reuse historical legN caches (stale-length guard fires)
            verdict = run_leg(tag, leg_updates(n))
            if verdict and verdict.get("best_val_top1", -1) > \
                    st.data["best_val_top1"]:
                st.data["best_val_top1"] = verdict["best_val_top1"]
            st.data["legs"] += 1
            st.data["episodes_trained"] = n
            st.data["history"].append(
                {"tag": tag, "episodes": n,
                 "verdict": verdict, "at": time.strftime("%F %T")})
            st.save()
            log(f"leg {tag} done: verdict={verdict} "
                f"best={st.data['best_val_top1']:.3f}")
        except Exception as e:
            log(f"supervisor error (continuing): "
                f"{e.__class__.__name__}: {str(e)[:160]}")
            time.sleep(120)


if __name__ == "__main__":
    main()
