"""Tests for what the trainer does with its MLflow run at a clean stop (owner, 2026-12-06): "a clean stop should
not close the run. If we resume, it should resume ... it should count as total run". So the operator's stop leaves
the same run in progress, the duration counts the pauses, and only a stop with RUN_FINAL present closes it."""
import json
import os
import sqlite3
import subprocess
import time

import pytest

from scripts import codec_v2_train as T
from scripts.mlflow_clock import touch_running
from test_codec_v2_pipeline import _cmd, hub, reserve_copy  # noqa: F401  (the fake hub fixture and the tiny command)


class _Fake:
    """Stands in for the mlflow module and keeps every call, in order, on one list."""

    def __init__(self):
        self.calls = []

    def end_run(self, status=None):
        self.calls.append(("end_run", status))


def _track(tmp_path, monkeypatch, failing=False):
    tr = T.Track.__new__(T.Track)
    tr.on, tr.m, tr.run_id, tr.db = True, _Fake(), "run 1", tmp_path / "mlflow.db"

    def reopen(db, run_id):
        tr.m.calls.append(("reopen", db, run_id))
        if failing:
            raise OSError("database is locked")
        return "FINISHED -> RUNNING, end time set to now"
    monkeypatch.setattr(T, "reopen_run", reopen)
    return tr


def test_the_operators_stop_closes_and_at_once_reopens_the_same_run(tmp_path, monkeypatch):
    """Order matters: the library's close comes first, so its own exit hook finds nothing left to close."""
    tr = _track(tmp_path, monkeypatch)
    tr.at_exit("stopped by operator", tmp_path)
    assert tr.m.calls == [("end_run", None), ("reopen", tmp_path / "mlflow.db", "run 1")]


def test_a_stop_with_run_final_present_closes_the_run_for_good(tmp_path, monkeypatch):
    tr = _track(tmp_path, monkeypatch)
    (tmp_path / "RUN_FINAL").touch()
    tr.at_exit("stopped by operator", tmp_path)
    assert tr.m.calls == [("end_run", None)], "RUN_FINAL: the library's close stands, nothing is reopened"


@pytest.mark.parametrize("on, reason", [(True, "steps"), (False, "stopped by operator")])
def test_nothing_happens_on_other_exits_or_with_the_tracker_off(tmp_path, monkeypatch, on, reason):
    tr = _track(tmp_path, monkeypatch)
    tr.on = on
    tr.at_exit(reason, tmp_path)
    assert tr.m.calls == [], "the end of the step budget and an off tracker are the library's business"


def test_a_failing_reopen_prints_and_never_stops_the_trainer(tmp_path, monkeypatch, capsys):
    tr = _track(tmp_path, monkeypatch, failing=True)
    tr.at_exit("stopped by operator", tmp_path)
    assert "TRACKER: run not left open (OSError" in capsys.readouterr().out


def _status(db):
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        return con.execute("select run_uuid, status, start_time, end_time from runs").fetchone()
    finally:
        con.close()


def test_stop_pause_and_resume_are_one_run_and_the_duration_counts_the_pause(hub, tmp_path):
    """End to end against a real tracking database of its own (never the live one): run, operator's stop, pause
    with the clock ticking, resume. One run id from first to last, in progress through the pause, closed only
    by the step budget."""
    data, out, db = tmp_path / "data", tmp_path / "out", tmp_path / "mlflow.db"
    reserve_copy(hub, data)
    env = {**os.environ, "CODEC_V2_FAKE_HUB": str(hub), "CHINTAK_MLFLOW_DB": str(db)}
    cmd = lambda steps: _cmd(out, data, steps)[:-2] + ["--track", "on"]  # noqa: E731
    r1 = subprocess.run(cmd(1), capture_output=True, text=True, env=env, cwd=tmp_path, timeout=600)
    assert r1.returncode == 0, r1.stdout[-2500:]
    assert "TRACKER OFF" not in r1.stdout and "mlflow run" in r1.stdout, r1.stdout[-2500:]
    first = _status(db)
    assert first[1] == "FINISHED", "the step budget ended the first start: the library closed it"
    (out / "STOP").unlink(missing_ok=True)
    (out / "status.json").unlink(missing_ok=True)         # written again by the first logged step of the new start
    p = subprocess.Popen(cmd(60), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, cwd=tmp_path)
    deadline = time.time() + 240
    while not (out / "status.json").exists() and p.poll() is None and time.time() < deadline:
        time.sleep(0.2)
    (out / "STOP").write_text("pause\n")                 # the operator's stop, while the trainer is running
    r2_out = p.communicate(timeout=600)[0]
    assert p.returncode == 0 and "exit (stopped by operator)" in r2_out, r2_out[-2500:]
    assert "mlflow run left in progress through the pause" in r2_out, r2_out[-2500:]
    paused = _status(db)
    assert paused[0] == first[0] and paused[1] == "RUNNING", "a clean stop does not close the run"
    time.sleep(1.2)
    touched = touch_running(db, paused[0], stale_s=0.0)
    during_pause = _status(db)
    assert touched == [paused[0]] and during_pause[3] > paused[3], "the clock keeps counting through the pause"
    (out / "STOP").unlink()
    r3 = subprocess.run(cmd(2), capture_output=True, text=True, env=env, cwd=tmp_path, timeout=600)
    assert r3.returncode == 0 and "RESUMED at step" in r3.stdout, r3.stdout[-2500:]
    last = _status(db)
    assert last[0] == first[0] and last[2] == first[2], "the resume continues the same run from its first start"
    assert last[3] - last[2] >= during_pause[3] - during_pause[2], "the duration covers the pause"
    assert last[1] == "FINISHED", "the step budget, not the pause, closes it"
    assert json.loads((out / "mlflow_run.json").read_text())["run_id"] == first[0]
