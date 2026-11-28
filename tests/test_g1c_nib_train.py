"""G1c trainer isolation law: the tiny CPU arm must run the REAL entrypoint
end-to-end (tmp out-dir, zeros task source — no writer load) and must NOT
touch MLflow (out-dir != runs/nib default) nor results/.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_tiny_arm_runs_and_is_isolated(tmp_path):
    db = ROOT / "runs" / "mlflow.db"
    mtime_before = db.stat().st_mtime_ns if db.exists() else None
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "g1c_nib_train.py"),
         "--episodes", str(ROOT / "data" / "episodes" / "*.jsonl"),
         "--updates", "3", "--bs", "1", "--accum", "1",
         "--eval-every", "3", "--val-frac", "0.5",
         "--curriculum", "off", "--task-source", "zeros",
         "--device", "cpu", "--out-dir", str(tmp_path), "--tag", "tinytest"],
        cwd=ROOT, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-800:]
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["updates_run"] == 3
    assert summary["task_source"] == "zeros"
    assert "final_eval" in summary and "val_ce" in summary["final_eval"]
    assert (tmp_path / "state.pt").exists()
    assert (tmp_path / "best.pt").exists()
    # isolation: no MLflow db writes, no results/ files
    mtime_after = db.stat().st_mtime_ns if db.exists() else None
    assert mtime_before == mtime_after, "MLflow db mutated by a test run"
    assert not (ROOT / "results" / "g1c_nib_train_tinytest.json").exists()
