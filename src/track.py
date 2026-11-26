"""MLflow experiment tracking for Chintak gate runs (README law 6).

sqlite backend: the file store is broken on MLflow >= 3.18 (Drishyam lesson).
Every gate run = one run under experiment chintak.<gate>; run name carries the
git commit. results/*.json stays the committed numeric source of truth;
MLflow is the experiment plane (params, per-step metrics, traces, verdicts).

Usage:
    from track import gate_run
    with gate_run("g1a", params={"codec": "xsum", "dtype": "bf16"}) as run:
        run.log_metrics({"roundtrip": 0.93})
        run.log_verdict(True)
        run.log_artifact_json("results/g1a_codec.json", {...})
"""
from __future__ import annotations

import json
import subprocess
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import mlflow

REPO = Path(__file__).resolve().parent.parent
TRACKING_URI = "sqlite:///runs/mlflow.db"


def _git_commit() -> str:
    try:
        return (
            subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=REPO, capture_output=True, text=True, check=True,
            ).stdout.strip()
        )
    except subprocess.CalledProcessError:
        return "nogit"


class GateRun:
    """Thin wrapper: one MLflow run = one gate execution (run already active)."""

    def __init__(self) -> None:
        pass

    def log_params(self, params: dict[str, Any]) -> None:
        # MLflow params are string-valued; keep the raw values in the JSON.
        mlflow.log_params({k: str(v) for k, v in params.items()})

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()}, step=step)

    def log_verdict(self, passed: bool, reason: str = "") -> None:
        mlflow.set_tag("verdict", "PASS" if passed else "FAIL")
        if reason:
            mlflow.set_tag("verdict_reason", reason)

    def log_artifact_json(self, path: str | Path, payload: dict[str, Any]) -> None:
        """Write payload to path (repo-relative) and register it as an artifact."""
        p = Path(path) if not isinstance(path, Path) else path
        if not p.is_absolute():
            p = REPO / p
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2, default=str))
        mlflow.log_artifact(str(p))

    def log_trace(self, path: str | Path) -> None:
        """Register an event-ledger / decode-trace JSONL file as an artifact."""
        mlflow.log_artifact(str(path))


@contextmanager
def gate_run(gate: str, params: dict[str, Any] | None = None):
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(f"chintak.{gate}")
    run_name = f"{gate}-{_git_commit()}-{int(__import__('time').time())}"
    with mlflow.start_run(run_name=run_name):
        wrapper = GateRun()
        if params:
            wrapper.log_params(params)
        yield wrapper


def __smoke__() -> None:
    with gate_run("smoke", params={"writer": "none", "dtype": "bf16"}) as r:
        r.log_metrics({"roundtrip": 0.935, "utilization": 0.55})
        r.log_verdict(True, "smoke")
    exp = mlflow.search_runs(experiment_names=["chintak.smoke"],
                             order_by=["start_time DESC"])
    assert len(exp) >= 1, "no run recorded"
    row = exp.iloc[0]
    print(f"SMOKE OK: run={row['run_id'][:8]} verdict={row['tags.verdict']} "
          f"roundtrip={row['metrics.roundtrip']}")


if __name__ == "__main__":
    __smoke__()
