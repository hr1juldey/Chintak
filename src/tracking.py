"""MLflow tracking (Chintak). Mirrors drishyam-1's proven pattern (user-
approved standard): a shared context manager so every campaign script logs
its OWN run in-process — params at start, metrics as they happen, artifacts
and verdict at end — born directly in the watched experiment, never moved
by hand afterwards.

Law: sqlite backend (file-store refused, memory note). Port 5020 serves
THIS db (5000=Drishyam, 5010=AIRA/histogate).
"""
from contextlib import contextmanager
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


# ---------------------------------------------------------------- study experiments
# An experiment is a set of runs you COMPARE (same metrics, params differ). Pipeline stages of one
# execution do not each get an experiment; they are runs inside the study they belong to. Every run
# carries the standard tags below so the table is filterable by night, nib variant and git commit.
EXPERIMENTS = {
    "data": "chintak.nib-data",      # dataset snapshots: extract, parse yield, split
    "cache": "chintak.nib-cache",    # frozen-trunk state cache stats
    "train": "chintak.nib-train",    # all nib training runs (nib-S seeds, V9, nib-L)
    "alarms": "chintak.nib-alarms",  # corruption alarms per checkpoint
    "exam": "chintak.nib-exam",      # judged exams, one run per arm, paired by tag exam_set
    "night": "chintak.nib-night",    # one summary run per night (MORNING.md, stage statuses)
    "smoke": "chintak.smoke",
}
STANDARD_TAGS = {"project": "chintak", "campaign": "rung1", "trunk": "qwen2.5-coder-1.5b-base"}


def git_sha() -> str:
    import subprocess
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


@contextmanager
def study_run(study: str, name: str, **tags):
    """`with study_run("train", "train.nib-s.seed0", nib="nib-s", seed=0) as run:`"""
    import time
    if study not in EXPERIMENTS:
        raise KeyError(f"unknown study {study!r}; known: {sorted(EXPERIMENTS)}")
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'runs' / 'mlflow.db'}")
    mlflow.set_experiment(EXPERIMENTS[study])
    all_tags = {**STANDARD_TAGS, "night": time.strftime("%Y-%m-%d"), "git": git_sha(), **tags}
    with mlflow.start_run(run_name=name, tags=all_tags) as run:
        yield run


def relog_receipt(study: str, name: str, receipt: dict, **tags) -> str | None:
    """Import a stage receipt into its study experiment (idempotent by receipt content hash).
    Numeric keys -> metrics; string keys -> tags; the receipt itself -> artifact. Returns run id or
    None when a run with the same receipt hash already exists."""
    import hashlib
    import json
    import mlflow as _m
    h = hashlib.sha1(json.dumps(receipt, sort_keys=True).encode()).hexdigest()[:12]
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'runs' / 'mlflow.db'}")
    exp = mlflow.set_experiment(EXPERIMENTS[study])
    from mlflow.tracking import MlflowClient
    client = MlflowClient(tracking_uri=mlflow.get_tracking_uri())
    for r in client.search_runs([exp.experiment_id], filter_string=f"tags.receipt_sha = '{h}'"):
        return r.info.run_id
    with study_run(study, name, receipt_sha=h, **tags) as run:
        for k, v in receipt.items():
            if isinstance(v, bool):
                _m.log_param(k, str(v))
            elif isinstance(v, (int, float)):
                _m.log_metric(k, float(v))
            elif isinstance(v, dict):
                for kk, vv in v.items():
                    if isinstance(vv, (int, float)) and not isinstance(vv, bool):
                        _m.log_metric(f"{k}.{kk}", float(vv))
            elif isinstance(v, str):
                _m.set_tag(k, v[:250])
        p = ROOT / "runs" / "nib_night" / "relog" / f"{h}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(receipt))
        _m.log_artifact(str(p))
        return run.info.run_id
