"""Post-hoc MLflow logger for the g1b codec campaign (Chintak, port 5020).

Standard: match Drishyam-1's UI bar — rich named metrics, real wall-clock
start/end times, full params, diagnostics, artifacts, verdict tags.

Sources (numbers law — every value traces to a file on disk):
  runs/codec/train_log.jsonl  — loss lines {step, ce, vq, lr, elapsed_s} and
                                 eval lines {eval: {step, window_exact,
                                 token_exact, cond_ast_parse, n_gold_parse}}
  results/g1b_codec_train.json — leg-1 final summary + verdict
  results/codec_diag.json      — domain/dtype/contamination/duplicates
  results/codec_diag2.json     — codebook utilization per level (D1)

Idempotent: deletes runs by name prefix and re-logs. Re-run at any checkpoint
to refresh the live leg's curve. Never touches the trainer or live run files.

NOT yet tracked (requires trainer change, blocked until leg 2 finishes —
never mutate a running run): per-checkpoint codebook utilization and EMA
stats inside the eval loop. Post-leg-2 wiring planned so future legs log
them live.
"""
import json
import os
import time

import mlflow
from mlflow.entities import Metric, Param
from mlflow.tracking import MlflowClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG = os.path.join(ROOT, "runs", "codec", "train_log.jsonl")
TRACK = "sqlite:///" + os.path.join(ROOT, "runs", "mlflow.db")
mlflow.set_tracking_uri(TRACK)
c = MlflowClient(tracking_uri=TRACK)
MS = 1000

# ---------- shared experiment ----------
exp = mlflow.set_experiment("g1b-codec")

# ---------- parse trajectory with leg detection (step-counter reset) ----------
lines = []
leg, last_step = "leg1", 0
with open(LOG) as f:
    for line in f:
        d = json.loads(line)
        if "ce" in d:
            step = d["step"]
            if leg == "leg1" and step < last_step - 1000:
                leg = "leg2"
            last_step = step
            lines.append((leg, "loss", step, d))
        elif "eval" in d:
            e = d["eval"]
            step = e["step"]
            if leg == "leg1" and step < last_step - 1000:
                leg = "leg2"
            last_step = step
            lines.append((leg, "eval", step, e))

# ---------- wall-clock anchors ----------
g1b = json.load(open(os.path.join(ROOT, "results", "g1b_codec_train.json")))
mtime = os.path.getmtime(LOG)  # last write ~= last loss line of live leg
leg2_losses = [d for k, t, s, d in lines if k == "leg2" and t == "loss"]
last_el_leg2 = leg2_losses[-1]["elapsed_s"] if leg2_losses else 0
last_st_leg2 = leg2_losses[-1]["step"] if leg2_losses else 1
leg2_start = mtime - last_el_leg2
leg1_dur = g1b["seconds"]                      # 18904.9 s, from results json
leg1_start = leg2_start - leg1_dur
sec_per_upd = {  # for interpolating eval timestamps
    "leg1": leg1_dur / g1b["updates_run"],
    "leg2": last_el_leg2 / max(last_st_leg2, 1),
}

# ---------- diagnostics (D1 + domain checks) ----------
diag = json.load(open(os.path.join(ROOT, "results", "codec_diag.json")))
diag2 = json.load(open(os.path.join(ROOT, "results", "codec_diag2.json")))


def util_series(d):
    """{'level0': {'len','unique','util'}, ...} -> [util per level]"""
    lv = sorted(d.keys(), key=lambda k: int(k.replace("level", "")))
    return [d[k]["util"] for k in lv]


util_repo = util_series(diag2["util_repo500"])
util_stack = util_series(diag2["util_stack2000"])

SHARED_PARAMS = {
    "model": "g1b-60m", "params_m": g1b["params_m"],
    "context_tokens": 48, "levels": 9, "slots_per_level": 4096,
    "dtype": "fp32", "corpus_tokens": "2.0B (the-stack data/python, 6 shards)",
    "eval_windows": 500, "gate_window_exact": g1b["gate"]["window_exact"],
    "device": "RTX 3060 12GB",
}
LEG_PARAMS = {
    "leg1": {"updates": 150000, "bs": 64, "accum": 1, "eff_batch": 64,
             "ema_decay": 0.99, "lr_peak": 1e-3, "eval_every": 10000,
             "eval_n": 500, "resume": "none (cold start)"},
    "leg2": {"updates": 15000, "bs": 64, "accum": 16, "eff_batch": 1024,
             "ema_decay": 0.999375, "lr_peak": 1.5e-4, "lr_floor": 5e-5,
             "eval_every": 2500, "eval_n": 2000,
             "resume": "leg1 best.pt (weights-only, fresh optimizer)"},
}
TAGS = {
    "leg1": {"verdict": g1b["verdict"],
             "best": f"{g1b['best']['window_exact']} @ step {g1b['best']['step']}",
             "recipe": "original: ema 0.99 @ eff-batch 64, lr 1e-3 (too hot/noisy)",
             "d1_finding": "codebook collapse: 9-39% utilization vs paper 62-90%"},
    "leg2": {"verdict": "RUNNING (refresh at each checkpoint)",
             "recipe": "corrected: ema 0.999375/micro @ eff-batch 1024, lr 1.5e-4",
             "resume_mode": "warm-start"},
}

# ---------- log ----------
for leg_name, start in (("leg1", leg1_start), ("leg2", leg2_start)):
    lp = [(t, s, d) for k, t, s, d in lines if k == leg_name]
    if not lp:
        continue
    # idempotent: remove previous runs of this leg
    for r in c.search_runs([exp.experiment_id]):
        if (r.data.tags.get("mlflow.runName") or "").startswith(leg_name):
            c.delete_run(r.info.run_id)

    run = c.create_run(
        exp.experiment_id,
        start_time=int(start * MS),
        tags={"mlflow.runName": f"{leg_name}-2026-11-27", **TAGS[leg_name]},
    )
    rid = run.info.run_id
    metrics, params = [], {**SHARED_PARAMS, **LEG_PARAMS[leg_name]}

    for kind, step, d in lp:
        ts = int((start + step * sec_per_upd[leg_name]) * MS)
        if kind == "loss":
            metrics += [Metric(k, d[k], ts, step) for k in ("ce", "vq", "lr")]
        else:
            metrics += [Metric(k, d[k], ts, step) for k in
                        ("window_exact", "token_exact",
                         "cond_ast_parse", "n_gold_parse") if k in d]

    # leg-1 verdict + diagnostics (measured once, post-hoc)
    if leg_name == "leg1":
        metrics += [
            Metric("best_window_exact", g1b["best"]["window_exact"],
                   int((leg1_start + g1b["best"]["step"] * sec_per_upd["leg1"]) * MS),
                   g1b["best"]["step"]),
            Metric("codebook_util_repo_mean", sum(util_repo) / len(util_repo),
                   int(leg2_start * MS), 0),
            Metric("codebook_util_stack_mean", sum(util_stack) / len(util_stack),
                   int(leg2_start * MS), 0),
        ]
        metrics += [Metric(f"codebook_util_repo_L{i}", v, int(leg2_start * MS), 0)
                    for i, v in enumerate(util_repo)]
        metrics += [Metric(f"codebook_util_stack_L{i}", v, int(leg2_start * MS), 0)
                    for i, v in enumerate(util_stack)]
        for k, v in diag.items():
            if k == "param_dtype":
                params["measured_dtype"] = v  # numbers-law: fp32, measured
            elif isinstance(v, (int, float)):
                metrics.append(Metric(k, float(v), int(leg2_start * MS), 0))
            elif isinstance(v, dict) and "window_exact" in v:
                metrics.append(Metric(f"domain_{k}_window_exact",
                                      v["window_exact"], int(leg2_start * MS), 0))
        params["seconds"] = leg1_dur

    c.log_batch(rid, metrics=metrics,
                params=[Param(k, str(v)) for k, v in params.items()])
    for art in ("runs/codec/train_log.jsonl", "results/g1b_codec_train.json",
                "results/codec_diag.json", "results/codec_diag2.json"):
        c.log_artifact(rid, os.path.join(ROOT, art))
    if leg_name == "leg1":
        c.set_terminated(rid, status="FINISHED",
                         end_time=int(leg2_start * MS))
    print(f"logged {leg_name}: {len(metrics)} metrics, {len(params)} params, "
          f"start {time.strftime('%H:%M:%S', time.localtime(start))}")

print("DONE")
