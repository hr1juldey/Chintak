"""Post-hoc MLflow logger for the g1b codec campaign (Chintak, port 5020).

Standard: match Drishyam-1's UI bar — rich named metrics, real wall-clock
start/end times, full params, diagnostics, artifacts, verdict tags.

Sources (numbers law — every value traces to a file on disk):
  runs/codec/train_log.jsonl — loss lines {step, ce, vq, lr, elapsed_s} and
                               eval lines {eval: {step, window_exact, ...}}
  results/g1b_codec_train_leg1.json — leg-1 summary archive (recovered after
                               the live leg overwrote the shared filename)
  results/g1b_codec_train.json — latest completed leg's summary
  results/codec_diag.json     — leg-1 domain/dtype/contamination
  results/codec_diag2.json    — leg-1 codebook utilization per level (D1)
  results/codec_diag2_leg2.json — leg-2 utilization (if measured)

Leg detection: step-counter reset (each leg warm-starts from step 1).
Idempotent: deletes runs by name prefix and re-logs — re-run at any
checkpoint to refresh the live leg's curve. Never touches the trainer or
live run files.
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
exp = mlflow.set_experiment("g1b-codec")

# ---------- single-pass parse: leg boundary = step reset OR elapsed jump ----------
# leg1->leg2: weights-only resume (step counter restarts at 1)
# leg2->leg3+: full-state resume (step CONTINUES 15000->15001, but elapsed_s
# jumps by the boundary gap: eval + exit + relaunch + preflight)
lines = []          # (leg_name, kind, step, dict)
leg_no, last_loss_step, last_loss_el, last_loss_lr = 1, 0, -1, 0.0
with open(LOG) as f:
    for line in f:
        d = json.loads(line)
        kind = "loss" if "ce" in d else ("eval" if "eval" in d else None)
        if kind is None:
            continue
        step = d["step"] if kind == "loss" else d["eval"]["step"]
        if kind == "loss":
            # boundaries: step-counter reset, elapsed gap, or LR JUMP
            # (full-state resume continues steps+elapsed seamlessly, but the
            # new schedule restarts LR above the old leg's decayed floor —
            # lr 5e-5 -> 7.7e-5 at the leg2->leg3 boundary)
            if last_loss_el >= 0:
                gap = ((d["elapsed_s"] - last_loss_el)
                       - (step - last_loss_step) * 1.9)
                lr_jump = (step > last_loss_step
                           and d["lr"] > last_loss_lr * 1.05)
                if (step < last_loss_step - 1000 or gap > 600 or lr_jump):
                    leg_no += 1
            last_loss_el, last_loss_step, last_loss_lr = (
                d["elapsed_s"], step, d["lr"])
        else:
            if step < last_loss_step - 1000:   # fresh-counter leg boundary
                leg_no += 1
        leg = f"leg{leg_no}"
        lines.append((leg, kind, step, d if kind == "loss" else d["eval"]))

seq = []
for leg, *_ in lines:
    if leg not in seq:
        seq.append(leg)
losses = {k: [d for lg, t, s, d in lines if lg == k and t == "loss"]
          for k in seq}

# ---------- per-leg summaries (per-leg archive files first) ----------
SUMMARIES = {}
for leg_idx in range(1, len(seq) + 1):
    p = os.path.join(ROOT, "results", f"g1b_codec_train_leg{leg_idx}.json")
    if os.path.exists(p):
        SUMMARIES[f"leg{leg_idx}"] = json.load(open(p))
p = os.path.join(ROOT, "results", "g1b_codec_train.json")
if os.path.exists(p):
    cur = json.load(open(p))
    # the shared filename holds the LATEST completed leg: identify which leg
    # by matching its best step against the logged trajectory
    best_step, upd = cur["best"]["step"], cur["updates_run"]
    for k in reversed(seq):
        mx = max((s for lg, t, s, d in lines if lg == k), default=-1)
        if mx in (best_step, best_step + 1, upd - 1, upd):
            if k not in SUMMARIES:
                SUMMARIES[k] = cur
            break

# ---------- wall-clock anchors: RECORDED FACTS, not derivation ----------
# Boundary times captured from terminal/chain logs at the moment they
# happened (traceable). Deriving them from elapsed_s drifts by the boundary
# gaps (eval + exit + relaunch + preflight) — ±2 min accuracy here.
FMT = "%Y-%m-%d %H:%M:%S"
BOUNDARIES = {
    "leg1": "2026-11-27 15:10:00",   # cold start (leg-1 launch terminal)
    "leg2": "2026-11-27 20:26:00",   # weights-only warm start
    "leg3": "2026-11-28 04:15:00",   # full-state resume (relaunch, F15)
}
starts = {}
for k in seq:
    if k in BOUNDARIES:
        starts[k] = time.mktime(time.strptime(BOUNDARIES[k], FMT))
    else:  # unknown future leg: previous leg's end + 5 min default
        prev = seq[seq.index(k) - 1]
        prev_dur = (SUMMARIES.get(prev, {}).get("seconds")
                    or (losses[prev][-1]["elapsed_s"] if losses[prev] else 0))
        starts[k] = starts.get(prev, time.time()) + prev_dur + 300

# elapsed-clock offset per leg: what elapsed_s read at the leg's start.
# own-clock legs (leg1/leg2) start near 0; full-state legs continue the
# previous clock — offset them so timestamps are wall-correct.
EL0 = {}
for k in seq:
    ls = losses[k]
    if not ls:
        EL0[k] = 0
        continue
    if k in ("leg1", "leg2"):
        EL0[k] = max(ls[0]["elapsed_s"] - ls[0]["step"] * 1.9, 0)
    else:
        prev_last = (losses[seq[seq.index(k) - 1]][-1]["elapsed_s"]
                     if losses[seq[seq.index(k) - 1]] else 0)
        EL0[k] = ls[0]["elapsed_s"] - (ls[0]["step"]
                                       - losses[seq[seq.index(k) - 1]][-1]["step"]) * 1.9

# per-leg elapsed interpolation for eval timestamps
def elapsed_at(leg, step):
    ls = losses[leg]
    if not ls:
        return step * 1.85
    for a, b in zip(ls, ls[1:]):
        if a["step"] <= step <= b["step"]:
            f = (step - a["step"]) / max(b["step"] - a["step"], 1)
            return a["elapsed_s"] + f * (b["elapsed_s"] - a["elapsed_s"])
    return ls[-1]["elapsed_s"] + (step - ls[-1]["step"]) * 1.85

# ---------- diagnostics (D1 + domain checks) ----------
diag = json.load(open(os.path.join(ROOT, "results", "codec_diag.json")))
diag2 = json.load(open(os.path.join(ROOT, "results", "codec_diag2.json")))


def util_series(d):
    """{'level0': {'len','unique','util'}, ...} -> [util per level]"""
    lv = sorted(d.keys(), key=lambda k: int(k.replace("level", "")))
    return [d[k]["util"] for k in lv]


UTIL = {"leg1": (util_series(diag2["util_repo500"]),
                 util_series(diag2["util_stack2000"]))}
p = os.path.join(ROOT, "results", "codec_diag2_leg2.json")
if os.path.exists(p):
    d2 = json.load(open(p))
    UTIL["leg2"] = (util_series(d2["util_repo500"]),
                    util_series(d2["util_stack2000"]))

SHARED_PARAMS = {
    "model": "g1b-60m", "context_tokens": 48, "levels": 9,
    "slots_per_level": 4096, "dtype": "fp32",
    "corpus_tokens": "2.0B (the-stack data/python, 6 shards)",
    "gate_window_exact": 0.95, "device": "RTX 3060 12GB",
}
LEG_PARAMS = {
    "leg1": {"updates": 150000, "bs": 64, "accum": 1, "eff_batch": 64,
             "ema_decay": 0.99, "lr_peak": 1e-3, "eval_every": 10000,
             "eval_n": 500, "resume": "none (cold start)"},
    "leg2": {"updates": 15000, "bs": 64, "accum": 16, "eff_batch": 1024,
             "ema_decay": 0.999375, "lr_peak": 1.5e-4, "lr_floor": 5e-5,
             "eval_every": 2500, "eval_n": 2000,
             "resume": "leg1 best.pt (weights-only, fresh optimizer)"},
    "leg3": {"bs": 64, "accum": 16, "eff_batch": 1024,
             "ema_decay": 0.999375, "lr_peak": 1.5e-4, "lr_floor": 5e-5,
             "eval_every": 2500, "eval_n": 2000,
             "resume": "leg2 state.pt (full state: model+opt+step)"},
}
TAGS = {
    "leg1": {"recipe": "original: ema 0.99 @ eff-batch 64, lr 1e-3 "
                       "(too hot/noisy)",
             "d1_finding": "codebook collapse: 9-39% utilization vs paper "
                           "62-90%"},
    "leg2": {"recipe": "corrected: ema 0.999375/micro @ eff-batch 1024, "
                       "lr 1.5e-4"},
    "leg3": {"recipe": "continuation: leg2 recipe, cosine tail ~7e-5->5e-5",
             "purpose": "fill GPU to ~09:00 per user no-idle directive"},
}

# ---------- log ----------
import re  # noqa: E402

# purge phantom legs from earlier mis-parses: legN for N > actual leg count
for r in c.search_runs([exp.experiment_id]):
    name = r.data.tags.get("mlflow.runName") or ""
    m = re.match(r"leg(\d+)-", name)
    if m and int(m.group(1)) > len(seq):
        c.delete_run(r.info.run_id)

# idempotent: delete ALL runs of the current legs ONCE, before re-logging
# (a per-leg delete loop would delete runs created by earlier iterations)
for r in c.search_runs([exp.experiment_id]):
    name = r.data.tags.get("mlflow.runName") or ""
    if any(name.startswith(k + "-") for k in seq):
        c.delete_run(r.info.run_id)

for leg_name in seq:
    lp = [(t, s, d) for lg, t, s, d in lines if lg == leg_name]
    if not lp:
        continue
    start = starts[leg_name]
    summary = SUMMARIES.get(leg_name)

    tags = {"mlflow.runName": f"{leg_name}-{time.strftime(
        '%Y-%m-%d', time.localtime(start))}",
        **TAGS.get(leg_name, {"recipe": "continuation leg"})}
    if summary:
        tags["verdict"] = summary["verdict"]
        tags["best"] = (f"{summary['best']['window_exact']} "
                        f"@ step {summary['best']['step']}")
    elif leg_name == seq[-1]:
        tags["verdict"] = "RUNNING (refresh at each checkpoint)"
    run = c.create_run(exp.experiment_id, start_time=int(start * MS),
                       tags=tags)
    rid = run.info.run_id
    metrics, params = [], {**SHARED_PARAMS,
                           **LEG_PARAMS.get(leg_name, {})}

    if summary:
        params.update({"params_m": summary["params_m"],
                       "updates_run": summary["updates_run"],
                       "seconds": summary["seconds"]})

    for kind, step, d in lp:
        el = (d["elapsed_s"] if kind == "loss"
              else elapsed_at(leg_name, step))
        ts = int((starts[leg_name] + el - EL0[leg_name]) * MS)
        if kind == "loss":
            metrics += [Metric(k, d[k], ts, step) for k in ("ce", "vq", "lr")]
        else:
            metrics += [Metric(k, d[k], ts, step) for k in
                        ("window_exact", "token_exact",
                         "cond_ast_parse", "n_gold_parse") if k in d]

    if summary:
        metrics.append(Metric(
            "best_window_exact", summary["best"]["window_exact"],
            int((start + (elapsed_at(leg_name, summary["best"]["step"])
                          - EL0[leg_name])) * MS),
            summary["best"]["step"]))

    # codebook utilization (D1), per leg where measured
    if leg_name in UTIL:
        ur, us = UTIL[leg_name]
        diag_ts = int((start + (summary["seconds"] if summary else
                                (losses[leg_name][-1]["elapsed_s"]
                                 if losses[leg_name] else 0))) * MS)
        metrics += [
            Metric("codebook_util_repo_mean", sum(ur) / len(ur), diag_ts, 0),
            Metric("codebook_util_stack_mean", sum(us) / len(us), diag_ts, 0),
            *[Metric(f"codebook_util_repo_L{i}", v, diag_ts, 0)
              for i, v in enumerate(ur)],
            *[Metric(f"codebook_util_stack_L{i}", v, diag_ts, 0)
              for i, v in enumerate(us)],
        ]

    # leg-1 full post-hoc diagnostics
    if leg_name == "leg1":
        for k, v in diag.items():
            if k == "param_dtype":
                params["measured_dtype"] = v
            elif isinstance(v, (int, float)):
                metrics.append(Metric(k, float(v), int(start * MS), 0))
            elif isinstance(v, dict) and "window_exact" in v:
                metrics.append(Metric(f"domain_{k}_window_exact",
                                      v["window_exact"], int(start * MS), 0))

    c.log_batch(rid, metrics=metrics,
                params=[Param(k, str(v)) for k, v in params.items()])

    artifacts = ["runs/codec/train_log.jsonl",
                 "results/g1b_codec_train_leg1.json"]
    if summary:
        artifacts.append("results/g1b_codec_train.json")
    if leg_name == "leg1":
        artifacts += ["results/codec_diag.json", "results/codec_diag2.json"]
    if leg_name in UTIL and leg_name != "leg1":
        artifacts.append("results/codec_diag2_leg2.json")
    for art in artifacts:
        if os.path.exists(os.path.join(ROOT, art)):
            c.log_artifact(rid, os.path.join(ROOT, art))

    if summary:
        c.set_terminated(rid, status="FINISHED",
                         end_time=int((start + summary["seconds"]) * MS))
    print(f"logged {leg_name}: {len(metrics)} metrics, {len(params)} params, "
          f"start {time.strftime('%d %b %H:%M', time.localtime(start))}"
          f"{', FINISHED' if summary else ', RUNNING'}")

print("DONE")
