"""Keep the clock of a running MLflow run honest (2026-12-05, owner's request).

MLflow stamps a run's end time when the run is closed, and a resumed run keeps that stamp, so the
run page showed a frozen duration (11.67 hours at 17:50 while the run had lasted 17.8). The page's
own code shows a duration only when both times exist, so the honest repair is: for a RUNNING run
whose end time is missing or older than a few minutes, set it to now. One row, a few milliseconds.

Called by cron every five minutes. Standard library only. A run that is not RUNNING is never touched,
except by keep_continuous (owner, 2026-12-06): while the marker file exists, a finished run of the campaign
is put back in progress, copy first, so the record shows continuous training.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def touch_running(db_path: Path, run_id: str | None = None, now_ms: int | None = None,
                  stale_s: float = 240.0, timeout_s: float = 30.0) -> list[str]:
    """Set end_time to now for RUNNING runs whose end_time is missing or older than stale_s seconds.
    Returns the ids that were touched. Finished runs are never touched."""
    now = int(now_ms if now_ms is not None else time.time() * 1000)
    con = sqlite3.connect(str(db_path), timeout=timeout_s)
    try:
        con.execute("begin immediate")
        sql = "select run_uuid from runs where status = 'RUNNING' and (end_time is null or end_time < ?)"
        args: list = [now - int(stale_s * 1000)]
        if run_id:
            sql += " and run_uuid = ?"
            args.append(run_id)
        ids = [r[0] for r in con.execute(sql, args).fetchall()]
        for rid in ids:
            con.execute("update runs set end_time = ? where run_uuid = ? and status = 'RUNNING'", (now, rid))
        con.commit()
    finally:
        con.close()
    return ids


def stale_running(db_path: Path, run_id: str | None = None, now_ms: int | None = None,
                  stale_s: float = 240.0) -> list[tuple[str, int | None]]:
    """Read-only: the RUNNING runs that a touch would move, with their current end times."""
    now = int(now_ms if now_ms is not None else time.time() * 1000)
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=30)
    try:
        sql = "select run_uuid, end_time from runs where status = 'RUNNING' and (end_time is null or end_time < ?)"
        args: list = [now - int(stale_s * 1000)]
        if run_id:
            sql += " and run_uuid = ?"
            args.append(run_id)
        return con.execute(sql, args).fetchall()
    finally:
        con.close()


def reopen_run(db_path: Path, run_id: str, backup: Path | None = None, now_ms: int | None = None,
               timeout_s: float = 30.0) -> str:
    """A clean stop closes the run (FINISHED) and a resumed run stays closed, so the page's duration would cut the
    pause out. The owner wants the pause inside the duration (2026-12-05): set THAT ONE run back to RUNNING with its
    end time at now; touch_running above then keeps it fresh. A consistent copy of the database is written first
    when a backup path is given (sqlite's own backup: safe while the page is reading). Returns what happened."""
    now = int(now_ms if now_ms is not None else time.time() * 1000)
    con = sqlite3.connect(str(db_path), timeout=timeout_s)
    try:
        row = con.execute("select status from runs where run_uuid = ?", (run_id,)).fetchone()
        if row is None:
            return "no such run: nothing changed"
        if backup is not None:
            dst = sqlite3.connect(str(backup))
            try:
                con.backup(dst)
            finally:
                dst.close()
        if row[0] == "RUNNING":
            return "already RUNNING: nothing changed"
        con.execute("begin immediate")
        con.execute("update runs set status = 'RUNNING', end_time = ? where run_uuid = ? and status = ?", (now, run_id, row[0]))
        con.commit()
    finally:
        con.close()
    return f"{row[0]} -> RUNNING, end time set to now"


def keep_continuous(db_path: Path, run_id: str, marker: Path, backup: Path | None = None, log: Path | None = None,
                    now_ms: int | None = None, timeout_s: float = 30.0) -> str:
    """Owner 2026-12-06: "MLflow shows continuous training from now on". A clean stop closes the run (FINISHED).
    While the marker file exists (the campaign goes on) the clock puts THAT ONE run back in progress through
    reopen_run (copy first when a backup path is given) and writes the pause to a log: when it stopped, when it
    was reopened. Without the marker a finished run is never touched. Nothing happens to a running run."""
    now = int(now_ms if now_ms is not None else time.time() * 1000)
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=timeout_s)
    try:
        row = con.execute("select status, end_time from runs where run_uuid = ?", (run_id,)).fetchone()
    finally:
        con.close()
    if row is None:
        return "no such run: nothing changed"
    if row[0] == "RUNNING":
        return "already RUNNING: nothing changed"
    if not marker.exists():
        return "marker absent: nothing changed"
    msg = reopen_run(db_path, run_id, backup=backup, now_ms=now, timeout_s=timeout_s)
    if log is not None and "-> RUNNING" in msg:
        with open(log, "a") as f:
            f.write(json.dumps({"run": run_id[:8], "status_before": row[0], "paused_at": row[1],
                                "reopened_at": now}) + "\n")
    return msg


def main() -> int:
    p = argparse.ArgumentParser(description="Keep the clock of a running MLflow run honest.")
    p.add_argument("--db", type=Path, default=ROOT / "runs" / "mlflow.db")
    p.add_argument("--run-id", default=None)
    p.add_argument("--run-id-from", type=Path, default=None, help="json file that holds run_id")
    p.add_argument("--stale-s", type=float, default=240.0)
    p.add_argument("--keep-running-while", type=Path, default=None,
                   help="while this file exists a finished run is put back in progress (continuous record)")
    p.add_argument("--pause-log", type=Path, default=None, help="one json line a pause")
    p.add_argument("--dry", action="store_true", help="only print what would be touched")
    a = p.parse_args()
    run_id = a.run_id
    if a.run_id_from and not run_id and a.run_id_from.exists():
        run_id = json.loads(a.run_id_from.read_text()).get("run_id")
    if a.dry:
        print("would touch:", stale_running(a.db, run_id, stale_s=a.stale_s))
        return 0
    for rid in touch_running(a.db, run_id, stale_s=a.stale_s):
        print(time.strftime("%d %b %H:%M:%S"), "clock moved to now for run", rid[:8], flush=True)
    if a.keep_running_while and run_id:
        stamp = time.strftime("%Y-%m-%d_%H%M%S")
        bak = a.db.parent / f"{a.db.name}.bak-{stamp}"
        msg = keep_continuous(a.db, run_id, a.keep_running_while, backup=bak, log=a.pause_log)
        if "nothing changed" not in msg:
            print(time.strftime("%d %b %H:%M:%S"), "continuous record:", msg, f"(copy first: {bak.name})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
