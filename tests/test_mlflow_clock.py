"""tests for scripts/mlflow_clock.py: the MLflow page shows a frozen duration after a resume."""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from mlflow_clock import stale_running, touch_running  # noqa: E402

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
