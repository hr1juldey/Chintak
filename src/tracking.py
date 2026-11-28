"""MLflow tracking (Chintak). Mirrors drishyam-1's proven pattern (user-
approved standard): a shared context manager so every campaign script logs
its OWN run in-process — params at start, metrics as they happen, artifacts
and verdict at end — born directly in the watched experiment, never moved
by hand afterwards.

Law: sqlite backend (file-store refused, memory note). Port 5020 serves
THIS db (5000=Drishyam, 5010=AIRA/histogate).
"""
from pathlib import Path

import mlflow

ROOT = Path(__file__).resolve().parents[1]


def mlflow_run(name: str, experiment: str, gate: str = "", **extra_tags):
    """Context manager: `with mlflow_run("x", "g1b-codec") as run:`"""
    (ROOT / "runs").mkdir(exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'runs' / 'mlflow.db'}")
    # experiment set HERE so every run is born where the dashboard watches
    # it (drishyam lesson: runs landing in Default = "UI shows nothing")
    mlflow.set_experiment(experiment)
    tags = {"project": "chintak"}
    if gate:
        tags["gate"] = gate
    tags.update(extra_tags)
    return mlflow.start_run(run_name=name, tags=tags)
