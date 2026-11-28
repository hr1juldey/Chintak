"""G1c trainer isolation law: the tiny CPU arm must run the REAL entrypoint
end-to-end (tmp out-dir, zeros task source — no writer load) and must NOT
create any new MLflow run (out-dir != runs/nib default) nor write results/.

Run-count check (not db mtime): concurrent legitimate writers (e.g. a live
falsifier logging metrics) change the db file without creating runs — the
law is about run creation by THIS trainer, and the trainer imports mlflow
only inside the default-out-dir gate.
"""
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "runs" / "mlflow.db"


def _run_count():
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=30)
    try:
        return con.execute("select count(*) from runs").fetchone()[0]
    finally:
        con.close()


def test_tiny_arm_runs_and_is_isolated(tmp_path):
    n_before = _run_count()
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "g1c_nib_train.py"),
         "--episodes", str(ROOT / "data" / "episodes" / "*.jsonl"),
         "--updates", "3", "--bs", "1", "--accum", "1",
         "--eval-every", "3", "--val-frac", "0.5",
         "--curriculum", "off", "--task-source", "zeros",
         "--device", "cpu", "--out-dir", str(tmp_path), "--tag", "tinytest"],
        cwd=ROOT, capture_output=True, text=True, timeout=1200)
    assert r.returncode == 0, r.stderr[-800:]
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["updates_run"] == 3
    assert summary["task_source"] == "zeros"
    assert "final_eval" in summary and "val_ce" in summary["final_eval"]
    assert (tmp_path / "state.pt").exists()
    assert (tmp_path / "best.pt").exists()
    # isolation: no MLflow run created, no results/ files
    assert _run_count() == n_before, "trainer created an MLflow run"
    assert not (ROOT / "results" / "g1c_nib_train_tinytest.json").exists()
