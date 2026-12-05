"""tests for scripts/mlflow_clock.py: the MLflow page shows a frozen duration after a resume."""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from mlflow_clock import keep_continuous, reopen_run, stale_running, touch_running  # noqa: E402

NOW = 1_000_000_000_000
HOUR = 3_600_000


def make_db(tmp_path: Path) -> Path:
    db = tmp_path / "mlflow.db"
    con = sqlite3.connect(db)
    con.execute("create table runs (run_uuid text primary key, status text, start_time integer, end_time integer)")
    con.executemany("insert into runs values (?,?,?,?)", [
        ("stale", "RUNNING", NOW - 2 * HOUR, NOW - 600_000),      # running, end time ten minutes old
        ("fresh", "RUNNING", NOW - 2 * HOUR, NOW - 10_000),       # running, end time ten seconds old
        ("done", "FINISHED", NOW - 3 * HOUR, NOW - 600_000),      # finished: must never move
        ("open", "RUNNING", NOW - HOUR, None),                    # running, no end time
    ])
    con.commit()
    con.close()
    return db


def end_times(db: Path) -> dict:
    con = sqlite3.connect(db)
    out = dict(con.execute("select run_uuid, end_time from runs").fetchall())
    con.close()
    return out


def test_touches_only_stale_running_runs(tmp_path):
    db = make_db(tmp_path)
    assert sorted(stale_running(db, now_ms=NOW)) == [("open", None), ("stale", NOW - 600_000)]
    touched = touch_running(db, now_ms=NOW, stale_s=240)
    assert sorted(touched) == ["open", "stale"]
    got = end_times(db)
    assert got["stale"] == NOW and got["open"] == NOW
    assert got["fresh"] == NOW - 10_000, "a fresh running run is left alone"
    assert got["done"] == NOW - 600_000, "a finished run is never touched"


def test_a_fresh_clock_is_not_rewritten(tmp_path):
    db = make_db(tmp_path)
    touch_running(db, run_id="stale", now_ms=NOW)
    assert touch_running(db, run_id="stale", now_ms=NOW + 60_000) == []
    assert end_times(db)["stale"] == NOW


def test_run_id_filter_limits_the_write(tmp_path):
    db = make_db(tmp_path)
    assert touch_running(db, run_id="stale", now_ms=NOW) == ["stale"]
    got = end_times(db)
    assert got["stale"] == NOW and got["open"] is None


def test_reopen_puts_one_closed_run_back_in_progress_after_a_verified_copy(tmp_path):
    db = make_db(tmp_path)
    bak = tmp_path / "mlflow.db.bak-test"
    assert reopen_run(db, "done", backup=bak, now_ms=NOW) == "FINISHED -> RUNNING, end time set to now"
    con = sqlite3.connect(db)
    got = dict(con.execute("select run_uuid, status from runs").fetchall())
    con.close()
    assert got["done"] == "RUNNING" and got["stale"] == "RUNNING" and got["fresh"] == "RUNNING" and got["open"] == "RUNNING"
    assert end_times(db)["done"] == NOW
    assert end_times(db)["stale"] == NOW - 600_000, "no other row moves"
    b = sqlite3.connect(bak)
    was = b.execute("select status, end_time from runs where run_uuid = 'done'").fetchone()
    b.close()
    assert was == ("FINISHED", NOW - 600_000), "the copy holds the state before the change"
    assert reopen_run(db, "done", now_ms=NOW + 5_000) == "already RUNNING: nothing changed"
    assert end_times(db)["done"] == NOW, "a second call changes nothing"
    assert reopen_run(db, "nope", now_ms=NOW) == "no such run: nothing changed"
    assert touch_running(db, run_id="done", now_ms=NOW + 600_000) == ["done"], "the clock now keeps the reopened run fresh"


def test_a_paused_run_stays_in_progress_while_the_marker_exists(tmp_path):
    """Owner 2026-12-06: the record must show continuous training. A clean stop closes the run; while the marker
    file exists (the campaign continues) the clock puts that one run back in progress, copy first, and logs the
    pause. Without the marker a finished run is never touched."""
    db = make_db(tmp_path)
    marker, log = tmp_path / "RUN_KEEPS_GOING", tmp_path / "pauses.jsonl"
    assert "marker absent" in keep_continuous(db, "done", marker, log=log, now_ms=NOW)
    assert end_times(db)["done"] == NOW - 600_000 and not log.exists(), "no marker, no change, no log"
    marker.touch()
    msg = keep_continuous(db, "done", marker, backup=tmp_path / "bak.db", log=log, now_ms=NOW)
    assert "FINISHED -> RUNNING" in msg and end_times(db)["done"] == NOW
    assert (tmp_path / "bak.db").exists(), "the copy is written before the change"
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert rows[-1]["paused_at"] == NOW - 600_000 and rows[-1]["reopened_at"] == NOW, "the pause is on record"
    assert "already RUNNING" in keep_continuous(db, "done", marker, log=log, now_ms=NOW + 1000)
    assert len(log.read_text().splitlines()) == 1, "a running run is not logged again"
    others = end_times(db)
    assert others["fresh"] == NOW - 10_000 and others["open"] is None, "no other run moves"
