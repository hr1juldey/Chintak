"""The night of 5 to 6 December 2026, unattended (owner's order, 22:40: prove the drift fix on a copy, apply it,
relaunch tonight; make it work with and without a power cut; the morning must show the best that happened).

What it does, in order, each step a file so that nothing finished is ever redone:
  pools -> tests -> smoke -> three arms on the copy (control, freeze, commit) -> decision by the fixed rule
  -> the winner into runs/codec_v2/overrides.json -> codec_v2_ctl.sh resume -> report on the live page.
Whatever happens it ends with the LIVE TRAINING RUNNING: with the winner if one earned its place, otherwise
exactly as it was, and at the latest at 05:15.

Power cut: the STOP file survives, so the nurse holds. Cron calls `watchdog` every five minutes; it starts this
supervisor again; it resumes from its journal. A cut after the relaunch needs nothing: no STOP file, the nurse
relaunches as always. Not covered here: the box must power on by itself (BIOS, owner only).

    uv run python scripts/codec_v2_night.py run        as the user unit cb2-night
    uv run python scripts/codec_v2_night.py watchdog   from cron, every five minutes
    uv run python scripts/codec_v2_night.py status
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reference" / "ncm"))

AB, LIVE = ROOT / "runs" / "codec_v2_ab", ROOT / "runs" / "codec_v2"
UV = "/home/riju279/.local/bin/uv"
ENV = dict(os.environ, XDG_RUNTIME_DIR=f"/run/user/{os.getuid()}")
UNIT, NIGHT_UNIT = "cb2-codebook-v2", "cb2-night"
ARMS, ARM_UPDATES, ARM_CAP_S = ("control", "freeze", "commit"), 130, 4500
NEED = {"python": 16640, "c": 11648, "rust": 4992}
DEADLINE = (5, 15)                 # the live training must run again no later than this
ARM_MARGIN_S = 3900 + 1200         # an arm is not started unless an arm's time plus a margin fits before the deadline
LOG, STATE, ON = AB / "night.log", AB / "night.json", AB / "NIGHT_ON"
REPORT, REPORT_JSON = AB / "NIGHT_REPORT.txt", AB / "NIGHT_REPORT.json"
LANGS = ("python", "c", "rust")


class Fail(Exception):
    """A stage that could not do its job. The night goes on with what exists; the live training resumes regardless."""


# ---------------------------------------------------------------- small, pure
def seconds_to_deadline(now: datetime | None = None) -> float:
    now = now or datetime.now()
    d = now.replace(hour=DEADLINE[0], minute=DEADLINE[1], second=0, microsecond=0)
    if d <= now:
        d += timedelta(days=1)
    return (d - now).total_seconds()


def arm_summary(arm: str, base: Path = AB) -> dict | None:
    p = base / arm / "summary.json"
    if not p.exists():
        return None
    try:
        s = json.loads(p.read_text())
    except json.JSONDecodeError:
        return None
    return s if s.get("updates", 0) >= 1 and s.get("exam_after") and s.get("probe_after") else None


def overrides_for(decision: dict, commit_summary: dict | None) -> dict | None:
    """The file the live trainer will read at its next start. None = the run as it was."""
    if decision.get("winner") == "commit":
        return {"commit": float((commit_summary or {}).get("commit_value") or 8.0)}
    if decision.get("winner") == "freeze":
        return {"freeze_upstream": True}
    return None


def watchdog_starts(night_on: bool, night_active: bool) -> bool:
    return night_on and not night_active


def _lang_line(s: dict) -> str:
    b, a = s["exam_before"], s["exam_after"]
    return "  ".join(f"{l} {b[f'eval/token_acc_{l}']:.2f}->{a[f'eval/token_acc_{l}']:.2f}" for l in LANGS)


def report_text(decision: dict | None, summaries: dict, overrides: dict | None, live: dict, failures: list[str],
                skipped: list[str], now: str) -> str:
    out = [f"NIGHT REPORT  5 to 6 December 2026        (written {now})",
           "Training was stopped at 22:45:38 right after the hourly exam (checkpoint 106,705).",
           "On a copy of that checkpoint three arms ran: same pages, same order, same number of updates.",
           "1. RESULT"]
    if decision is None:
        out.append("   No decision was made. Training resumed as it was.")
    else:
        out.append(f"   Winner: {decision['winner']}")
        out.append(f"   Why: {decision['reason']}")
    out.append("2. THE ARMS  (exam tokens right, before -> after; drift = fixed-page unexplained energy, lower is better)")
    for arm in ARMS:
        s = summaries.get(arm)
        if not s:
            out.append(f"   {arm:8s} not run" + (f" ({skipped_reason(arm, skipped)})" if skipped_reason(arm, skipped) else ""))
            continue
        a = (decision or {}).get("arms", {}).get(arm, {})
        out.append(f"   {arm:8s} {s['updates']} updates   exam {_lang_line(s)}   mean {a.get('dE', float('nan')):+.3f}   "
                   f"drift {a.get('dV', float('nan')):+.4f}")
    out.append("3. WHAT THE LIVE TRAINING RUNS WITH NOW")
    out.append(f"   {'overrides.json: ' + json.dumps(overrides) if overrides else 'nothing changed: the run as it was'}")
    out.append("4. LIVE TRAINING")
    out.append(f"   unit {live.get('unit', '?')}   STOP file: {'yes' if live.get('stop') else 'no'}   "
               f"step {live.get('step', '-')}   update {live.get('update', '-')}   last metric {live.get('t', '-')}")
    out.append("5. WHAT DID NOT GO AS PLANNED")
    if failures:
        out.extend(f"   {f}" for f in failures)
    else:
        out.append("   nothing")
    out.append("6. STILL YOURS")
    out.append("   The box powering on by itself after a cut is a BIOS setting nobody here can see.")
    out.append("7. WHERE THE NUMBERS ARE")
    out.append("   runs/codec_v2_ab/<arm>/summary.json and results.jsonl; MLflow experiment chintak.codec-v2-ab on :5020;")
    out.append("   the live run keeps its own run and start time on :5020; the pause is a tag on it.")
    return "\n".join(out)


def skipped_reason(arm: str, skipped: list[str]) -> str:
    for s in skipped:
        if s.startswith(arm + ":"):
            return s.split(":", 1)[1].strip()
    return ""


# ---------------------------------------------------------------- the machine
def say(msg: str) -> None:
    line = f"{time.strftime('%F %T')} {msg}"
    AB.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")
    if sys.stdout.isatty():                     # under the unit, stdout already IS the log: write it once
        print(line, flush=True)


def journal(**kw) -> dict:
    s = json.loads(STATE.read_text()) if STATE.exists() else {}
    s.update(kw)
    s["last"] = time.strftime("%F %T")
    STATE.write_text(json.dumps(s, indent=1))
    return s


def unit_active(name: str) -> bool:
    return subprocess.run(["systemctl", "--user", "is-active", "--quiet", name], env=ENV).returncode == 0


def trainer_running() -> bool:
    return unit_active(UNIT)


def wait_unit(name: str, cap_s: int) -> None:
    """Wait for a unit of THIS night to end; past its cap it is stopped (a hung arm must not hold the card)."""
    t0 = time.time()
    while unit_active(name):
        if time.time() - t0 > cap_s:
            say(f"{name} passed its cap of {cap_s} s: stopping it")
            subprocess.run(["systemctl", "--user", "stop", name], env=ENV)
            time.sleep(10)
            break
        time.sleep(20)


def wait_quiet(name: str) -> None:
    """Wait for a unit without ever stopping it (the control arm I started by hand before this supervisor existed)."""
    while unit_active(name):
        time.sleep(20)


def run_uv(args: list[str], log: Path, timeout: int) -> int:
    with open(log, "a") as f:
        return subprocess.run([UV, "run", *args], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, timeout=timeout,
                              env={**ENV, "MLFLOW_DISABLE_AGENT_HINT": "1"}).returncode


# ---------------------------------------------------------------- stages
def stage_pools() -> None:
    import numpy as np
    for lang, need in NEED.items():
        p = AB / f"pool_{lang}.npy"
        ok = p.exists() and np.load(p, mmap_mode="r").shape[0] >= need
        if not ok:
            say(f"pool for {lang} is missing or short: building it")
            if run_uv(["python", "scripts/codec_v2_ab_pool.py", "--lang", lang, "--need", str(need), "--out", str(p)],
                      AB / f"pool_{lang}.log", 1500) != 0:
                raise Fail(f"the page pool for {lang} could not be built")
    journal(stage="pools ok")


def stage_tests() -> None:
    rc = run_uv(["pytest", "tests/test_codec_v2_ab.py", "tests/test_codec_v2_overrides.py", "tests/test_codec_v2_night.py",
                 "tests/test_mlflow_clock.py", "-q", "-p", "no:cacheprovider"], AB / "night_tests.log", 900)
    if rc != 0:
        raise Fail(f"the tests of the test harness failed (exit {rc}): it is not trusted")
    journal(stage="tests ok")


def stage_smoke() -> None:
    if arm_summary("smoke"):
        say("smoke run: already done")
        return
    if run_uv(["python", "scripts/codec_v2_ab.py", "--arm", "control", "--smoke"], AB / "smoke.log", 900) != 0 or not arm_summary("smoke"):
        raise Fail("the smoke run of the test harness on the card failed")
    journal(stage="smoke ok")


def stage_arm(arm: str) -> str | None:
    s = arm_summary(arm)
    if s:
        say(f"{arm}: already done ({s['updates']} updates)")
        return
    if trainer_running() and not (LIVE / "STOP").exists():
        raise Fail(f"{arm}: the live training is running and nobody stopped it: the night is over")
    unit = f"ab-arm-{arm}"
    if unit_active(unit):
        say(f"{arm}: already running, waiting for it")
        wait_quiet(unit)
        if arm_summary(arm):
            return None
        raise Fail(f"{arm} ran but left no summary (see runs/codec_v2_ab/{arm}.log)")
    if seconds_to_deadline() < ARM_MARGIN_S:
        why = "too close to the deadline"
        say(f"{arm}: not started, {why}")
        journal(**{f"{arm}_skipped": why})
        return f"{arm}: {why}"
    for other in ARMS:
        if other != arm and unit_active(f"ab-arm-{other}"):
            say(f"{arm}: waiting, the card is busy with {other}")
            wait_quiet(f"ab-arm-{other}")
    before = AB / "control" / "probe_before.json"
    cmd = f"{UV} run python scripts/codec_v2_ab.py --arm {arm} --updates {ARM_UPDATES}"
    if arm != "control" and before.exists():
        cmd += f" --before {before}"
    cmd += f" > {AB / (arm + '.log')} 2>&1"
    subprocess.run(["systemctl", "--user", "reset-failed", unit], env=ENV)
    say(f"{arm}: starting {ARM_UPDATES} updates (cap {ARM_CAP_S} s)")
    r = subprocess.run(["systemd-run", "--user", f"--unit={unit}", "--collect", "-p", "MemoryMax=20G",
                        f"-p", f"RuntimeMaxSec={ARM_CAP_S}", "-p", "Environment=PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
                        "-p", "Environment=MLFLOW_DISABLE_AGENT_HINT=1", f"--working-directory={ROOT}", "/bin/bash", "-c", cmd],
                       env=ENV, capture_output=True, text=True)
    if r.returncode != 0:
        raise Fail(f"{arm} could not be started: {(r.stderr or r.stdout).strip()[:200]}")
    journal(stage=f"{arm} running", **{f"{arm}_started": time.strftime("%F %T")})
    wait_unit(unit, ARM_CAP_S + 300)
    s = arm_summary(arm)
    if not s:
        raise Fail(f"{arm} ended without a summary (see runs/codec_v2_ab/{arm}.log)")
    from scripts import codec_v2_ab as ABM
    say(f"{arm}: done, {s['updates']} updates; exam mean {ABM.exam_mean(s['exam_before']):.2f} -> {ABM.exam_mean(s['exam_after']):.2f}; "
        f"fixed-page unexplained {ABM.mean_over_langs(s['probe_before'], 'vq_like'):.4f} -> {ABM.mean_over_langs(s['probe_after'], 'vq_like'):.4f}")
    return None


def stage_decide() -> dict:
    p = AB / "decision.json"
    if p.exists():
        d = json.loads(p.read_text())
        say(f"decision already made: winner {d.get('winner')}")
        return d
    from scripts import codec_v2_ab as ABM
    summaries = {arm: s for arm in ARMS if (s := arm_summary(arm))}
    d = ABM.decide(summaries)
    d["decided"], d["arms_run"] = time.strftime("%F %T"), sorted(summaries)
    p.write_text(json.dumps(d, indent=1))
    say(f"DECISION: winner {d['winner']}: {d['reason']}")
    journal(stage="decided", winner=d["winner"], decision=d["reason"])
    return d


def stage_apply(decision: dict) -> dict | None:
    from scripts import codec_v2_train as T
    ov = overrides_for(decision, arm_summary("commit"))
    path = LIVE / "overrides.json"
    if ov:
        path.write_text(json.dumps(ov) + "\n")
        T.load_overrides(path)                     # the trainer refuses a bad file at start: refuse it here first
    elif path.exists():
        path.unlink()
    journal(overrides=ov, stage="applied")
    say(f"overrides file for the live training: {ov if ov else 'none, the run as it was'}")
    return ov


def stage_relaunch(reason: str) -> bool:
    journal(stage="relaunch", relaunch_reason=reason)
    if trainer_running() and not (LIVE / "STOP").exists():
        say("the live training already runs")
        return True
    r = subprocess.run(["bash", "scripts/codec_v2_ctl.sh", "resume"], cwd=ROOT, env=ENV, capture_output=True, text=True)
    say(f"codec_v2_ctl.sh resume: exit {r.returncode}: {(r.stdout + r.stderr).strip()[:300]}")
    t0 = time.time()
    while time.time() - t0 < 480:
        st = LIVE / "status.json"
        if trainer_running() and st.exists() and time.time() - st.stat().st_mtime < 120:
            say(f"the live training runs again ({(time.time() - t0) / 60:.1f} min after the resume)")
            return True
        time.sleep(15)
    say("RELAUNCH DID NOT TAKE within 8 minutes: the nurse keeps trying every five minutes")
    return False


def reopen_the_run() -> None:
    """The clean stop closed the MLflow run. The owner wants the pause inside its duration: that one run goes back to
    RUNNING (a consistent copy of the database first); the five-minute clock keeps its end time fresh from there."""
    try:
        from scripts.mlflow_clock import reopen_run
        rid = json.loads((LIVE / "mlflow_run.json").read_text())["run_id"]
        bak = LIVE.parent / f"mlflow.db.bak-{time.strftime('%Y-%m-%d_%H%M%S')}"
        say(f"mlflow run {rid[:8]}: {reopen_run(LIVE.parent / 'mlflow.db', rid, backup=bak)} (copy first: {bak.name})")
    except Exception as e:  # noqa: BLE001
        say(f"the mlflow run was not reopened (the training does not depend on it): {e}")


def tag_mlflow(decision: dict | None, reason: str) -> None:
    try:
        import mlflow
        mlflow.set_tracking_uri("http://127.0.0.1:5020")
        rid = json.loads((LIVE / "mlflow_run.json").read_text())["run_id"]
        mlflow.set_tag(rid, "pause_2026_12_05",
                       f"stopped 22:45:38 after the exam; three arms on a copy of checkpoint 106,705 (owner's order); "
                       f"relaunched {time.strftime('%Y-%m-%d %H:%M:%S')}; winner {(decision or {}).get('winner', 'none')}; {reason}")
    except Exception as e:  # noqa: BLE001
        say(f"mlflow tag skipped: {e}")


def live_state() -> dict:
    st = LIVE / "status.json"
    s = json.loads(st.read_text()) if st.exists() else {}
    return {"unit": "active" if trainer_running() else "inactive", "stop": (LIVE / "STOP").exists(),
            "step": s.get("step"), "update": s.get("update"), "t": s.get("t")}


def stage_report(decision, overrides, failures: list[str], skipped: list[str]) -> None:
    summaries = {arm: s for arm in ARMS if (s := arm_summary(arm))}
    text = report_text(decision, summaries, overrides, live_state(), failures, skipped, time.strftime("%H:%M:%S"))
    REPORT.write_text(text + "\n")
    REPORT_JSON.write_text(json.dumps({"decision": decision, "overrides": overrides, "failures": failures, "skipped": skipped,
                                       "live": live_state(), "written": time.strftime("%F %T")}, indent=1))


# ---------------------------------------------------------------- the night
def run() -> int:
    if not ON.exists():
        ON.write_text(time.strftime("%F %T") + "\n")
    if seconds_to_deadline() <= 900 and not trainer_running():
        ok = stage_relaunch("deadline reached")
        if ok:
            reopen_the_run()
        finish(None, None, ["the deadline was reached before the tests could run"], [])
        return 0 if ok else 1
    failures: list[str] = []
    skipped: list[str] = []
    decision, overrides = None, None
    try:
        stage_pools()
        stage_tests()
        stage_smoke()
        for arm in ARMS:
            try:
                why = stage_arm(arm)
                if why:
                    skipped.append(why)
            except Fail as e:
                say(f"{arm}: {e}")
                failures.append(str(e))
                journal(**{f"{arm}_failed": str(e)})
        decision = stage_decide()
        overrides = stage_apply(decision)
    except Fail as e:
        say(f"STAGE FAILED: {e}")
        failures.append(str(e))
        overrides = None
    ok = stage_relaunch(decision["reason"] if decision else "a stage failed: training as it was")
    if ok:
        reopen_the_run()
    if not ok:
        journal(stage="relaunch failed", failures=failures)
        return 1
    tag_mlflow(decision, decision["reason"] if decision else "a stage failed: training as it was")
    finish(decision, overrides, failures, skipped)
    return 0


def finish(decision, overrides, failures: list[str], skipped: list[str]) -> None:
    try:
        stage_report(decision, overrides, failures, skipped)
    except Exception:  # noqa: BLE001
        say("the report could not be written:\n" + traceback.format_exc()[-600:])
    ON.unlink(missing_ok=True)
    journal(stage="done", done=time.strftime("%F %T"))
    say("the night is over: report at runs/codec_v2_ab/NIGHT_REPORT.txt, on the live page")


def watchdog() -> int:
    if not watchdog_starts(ON.exists(), unit_active(NIGHT_UNIT)):
        return 0
    subprocess.run(["systemctl", "--user", "reset-failed", NIGHT_UNIT], env=ENV)
    cmd = f"{UV} run python scripts/codec_v2_night.py run >> {LOG} 2>&1"
    r = subprocess.run(["systemd-run", "--user", f"--unit={NIGHT_UNIT}", "--collect", "-p", "MemoryMax=4G", "-p", "Nice=10",
                        f"--working-directory={ROOT}", "/bin/bash", "-c", cmd], env=ENV, capture_output=True, text=True)
    print(f"watchdog: starting the night supervisor: exit {r.returncode} {(r.stderr or '').strip()[:120]}")
    return 0 if r.returncode == 0 else 1


def status() -> int:
    s = json.loads(STATE.read_text()) if STATE.exists() else {}
    print(f"night on: {'yes' if ON.exists() else 'no'}   supervisor: {'active' if unit_active(NIGHT_UNIT) else 'down'}   "
          f"live training: {'active' if trainer_running() else 'down'}   STOP file: {'yes' if (LIVE / 'STOP').exists() else 'no'}")
    print(f"journal: {json.dumps({k: v for k, v in s.items() if k != 'decision'}, indent=0)[:900]}")
    for arm in ARMS:
        sm = arm_summary(arm)
        print(f"{arm:8s} {'done, ' + str(sm['updates']) + ' updates' if sm else ('running' if unit_active(f'ab-arm-{arm}') else 'not done')}")
    if (AB / "decision.json").exists():
        print("decision:", json.dumps(json.loads((AB / "decision.json").read_text()))[:600])
    if REPORT.exists():
        print(REPORT.read_text())
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="the night supervisor: A/B on a copy, apply, relaunch, report")
    ap.add_argument("command", nargs="?", default="status", choices=("run", "watchdog", "status"))
    try:
        return {"run": run, "watchdog": watchdog, "status": status}[ap.parse_args().command]()
    except Fail as e:
        say(f"FAILED: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
