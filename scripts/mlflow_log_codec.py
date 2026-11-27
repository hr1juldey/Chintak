"""Post-hoc MLflow logger for the codec training runs (read-only w.r.t. the
training itself — reads train_log.jsonl / results JSON, logs to the Chintak
MLflow DB on port 5020).

Why this exists: the g1b trainer has NO in-process MLflow wiring (discovered
2026-11-27; the earlier 'leg-1 recorded to MLflow' claim was wrong). This
script feeds the UI without mutating the trainer or touching a live run.
Idempotent: deletes and re-logs runs by name, so it can be re-run at every
checkpoint to refresh the live leg's curve.

Usage: uv run python scripts/mlflow_log_codec.py
"""
import json
import os
import mlflow
from mlflow.tracking import MlflowClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG = os.path.join(ROOT, "runs", "codec", "train_log.jsonl")
TRACK = "sqlite:///" + os.path.join(ROOT, "runs", "mlflow.db")
mlflow.set_tracking_uri(TRACK)
c = MlflowClient(tracking_uri=TRACK)

# --- collect trajectory ---
points = []  # (kind, step, metrics)
leg = "leg1"
with open(LOG) as f:
    for line in f:
        d = json.loads(line)
        if "step" in d and "ce" in d:  # training loss line
            points.append((leg, d["step"], {"ce": d["ce"], "vq": d["vq"], "lr": d["lr"]}))
        elif "eval" in d:  # eval line
            e = d["eval"]
            if leg == "leg1" and e["step"] > 200000:  # leg-1 ended at 150k
                leg = "leg2"
            points.append((leg, e["step"], {
                "window_exact": e["window_exact"],
                "token_exact": e["token_exact"],
            }))

# leg-2's loss lines are also post-150k step numbers; re-label loss lines
# that belong to leg2 by step threshold too
points = [(("leg2" if (k == "leg1" and s > 200000) else k), s, m) for k, s, m in points]

for leg_name in ("leg1", "leg2"):
    lp = [(s, m) for k, s, m in points if k == leg_name]
    if not lp:
        continue
    # idempotent re-log
    exp = mlflow.set_experiment("g1b-codec")
    for r in c.search_runs([exp.experiment_id]):
        if (r.data.tags.get("mlflow.runName") or "").startswith(leg_name):
            c.delete_run(r.info.run_id)
    with mlflow.start_run(run_name=f"{leg_name}-2026-11-27"):
        mlflow.log_param("leg", leg_name)
        for s, m in lp:
            mlflow.log_metrics(m, step=s)
        n = len(lp)
        last_eval = [m for s, m in lp if "window_exact" in m]
        if last_eval:
            mlflow.log_metric("final_window_exact", last_eval[-1]["window_exact"])
        print(f"logged {leg_name}: {n} points, last window_exact "
              f"{last_eval[-1]['window_exact'] if last_eval else 'n/a'}")
print("DONE")
