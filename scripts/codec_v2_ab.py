"""A/B test on a COPY of the codebook checkpoint (owner's order, 2026-12-05 22:40, "road B").

Question: the encoder drifts away from its codes (vq loss +0.008 an hour, straight line). Which change
stops the drift without costing tokens right?  Three arms, same checkpoint, same pages in the same
order, same number of updates, the trainer's own forward, loss, optimizer state, clipping and schedule:
  control : nothing changed (must reproduce the drift, or the harness is not trusted)
  freeze  : everything upstream of the readout frozen (encoder embedding, positions, quantizer convs);
            only the decoder (the readout) trains
  commit  : the commitment cost 0.25 -> a value (default 8), the pull that keeps the encoder near its codes
Measured before and after every arm: the live exam (tokens right on the 256 held-out pages a language)
and a fixed-page probe in eval mode (unexplained energy, cosine between encoder output and codes,
tokens right through the codes against tokens right through the raw encoder output).

Writes only under runs/codec_v2_ab/<arm>/.  Never writes into runs/codec_v2.  Refuses to try.

    uv run python scripts/codec_v2_ab.py --arm control --updates 130
    uv run python scripts/codec_v2_ab.py --arm commit  --updates 130 --before runs/codec_v2_ab/control/probe_before.json
    uv run python scripts/codec_v2_ab.py --arm control --smoke          (2 updates, 8 exam pages: plumbing only)
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reference" / "ncm"))

from scripts import codec_v2_train as T  # noqa: E402  (guarded by __main__)

AB = ROOT / "runs" / "codec_v2_ab"
LANGS = ("python", "c", "rust")
MIX = (20, 14, 6)                      # pages a language per block of 40: 50 / 35 / 15 percent
RULE = {"drift_cut": 0.25, "exam_tolerance": 0.10, "control_min_drift": 0.002, "min_updates_share": 0.8}


# ---------------------------------------------------------------- pages
def page_order(pool_dir: Path, n_pages: int, ctx: int, seed: int = 0) -> tuple[np.ndarray, list[str]]:
    """Pages in a fixed order: per block of 40 pages, 20 python, 14 c, 6 rust, shuffled with the seed.
    The same seed gives the same pages in the same order on every arm."""
    rng = random.Random(seed)
    labels: list[str] = []
    while len(labels) < n_pages:
        blk = sum(([l] * k for l, k in zip(LANGS, MIX)), [])
        rng.shuffle(blk)
        labels += blk
    labels = labels[:n_pages]
    pools = {l: np.load(pool_dir / f"pool_{l}.npy", mmap_mode="r") for l in LANGS}
    out = np.empty((n_pages, ctx), dtype=np.int32)
    take = {l: 0 for l in LANGS}
    for i, lab in enumerate(labels):
        if take[lab] >= len(pools[lab]):
            raise SystemExit(f"pool for {lab} has {len(pools[lab])} pages, the order needs more than {take[lab]}")
        out[i] = pools[lab][take[lab]]
        take[lab] += 1
    if any(pools[l].shape[1] != ctx for l in LANGS):
        raise SystemExit("a pool was built with another page length than the run's")
    return out, labels


# ---------------------------------------------------------------- model, optimizer, arm
def load_model(ckpt: Path, c: dict, seed: int, dev: torch.device):
    ck = torch.load(ckpt, map_location="cpu", mmap=True, weights_only=False)
    model = T.build(c, seed).to(dev).train()
    return model, ck


def make_opt(model: torch.nn.Module, wd: float, lr: float) -> torch.optim.AdamW:
    decay, nodecay = [], []
    for n, p in model.named_parameters():
        if p.requires_grad:
            (nodecay if p.ndim < 2 else decay).append(p)
    return torch.optim.AdamW([{"params": decay, "weight_decay": wd}, {"params": nodecay, "weight_decay": 0.0}],
                             lr=lr, betas=(0.9, 0.95))


def apply_arm(model: torch.nn.Module, arm: str, commit_value: float, weights: list | None = None) -> dict:
    """The one change an arm makes. Everything else is the control.
    prop: the same total pull as the commit arm, shared over the levels by `weights` (shares summing to 1)."""
    info = {"arm": arm, "commitment_before": float(model.vq.commitment_cost)}
    if arm == "freeze":
        frozen = trainable = 0
        for n, p in model.named_parameters():
            if n.startswith("decoder"):
                trainable += int(p.numel())
                continue
            if p.requires_grad:
                p.requires_grad_(False)
                frozen += int(p.numel())
        if frozen == 0 or trainable == 0:
            raise SystemExit("freeze arm froze nothing or left nothing to train: wrong parameter names")
        info.update(frozen_values=frozen, decoder_trainable_values=trainable)
    elif arm == "commit":
        model.vq.commitment_cost = float(commit_value)
    elif arm == "prop":
        if (not weights or len(weights) != len(model.vq.levels) or not all(math.isfinite(x) for x in weights)
                or abs(sum(weights) - 1.0) > 1e-4 or any(x < 0 for x in weights)):
            raise SystemExit("the prop arm needs --weights: one finite share a level, none negative, summing to 1")
        model.vq.commitment_cost = float(commit_value)
        model.vq.commit_weights = [float(x) for x in weights]
        info["weights"] = [round(float(x), 5) for x in weights]
    elif arm != "control":
        raise SystemExit(f"unknown arm {arm!r}")
    info["commitment_after"] = float(model.vq.commitment_cost)
    return info


# ---------------------------------------------------------------- training, the trainer's own step
def train_updates(model, opt, pool: np.ndarray, start_row: int, n_pages: int, bs: int, accum: int, start_update: int,
                  lr_base: float, warm: int, vocab: int, dev, amp: bool, guard, sink=None) -> tuple[list[dict], int]:
    """Micro-batches of bs pages, accum micro-batches an update, the trainer's forward and loss, clip at 1.0,
    the trainer's schedule. Returns the per-update rows and the row after the last page used.
    sink (optional) receives every row the moment it exists: a killed arm still leaves its numbers."""
    params = [p for g in opt.param_groups for p in g["params"]]
    chunk = max(256, int(4096 * 50304 / vocab) // 256 * 256)
    ol = model.decoder.output_layer
    row, update, rows, t_page = start_row, start_update, [], time.time()
    end = start_row + n_pages
    while row + bs <= end:
        acc_ce = acc_vq = acc_n = 0.0
        for _ in range(accum):
            x = torch.from_numpy(np.ascontiguousarray(pool[row:row + bs])).to(dev).long()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                z_q, vq_loss = model.vq(model._encode_pre_quant(x))[:2]
                h = T.hidden_before_head(model, z_q).reshape(-1, z_q.shape[-1])
                xf, tot = x.reshape(-1), 0.0
                for i in range(0, h.shape[0], chunk):
                    tot = tot + torch.utils.checkpoint.checkpoint(
                        lambda hh, tt: F.cross_entropy(ol(hh).float(), tt, reduction="sum"), h[i:i + chunk], xf[i:i + chunk],
                        use_reentrant=False)
                ce = tot / xf.shape[0]
            ((ce + vq_loss) / accum).backward()
            row += bs
            acc_ce, acc_vq, acc_n = acc_ce + float(ce.detach()), acc_vq + float(vq_loss.detach()), acc_n + 1
        gnorm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        update += 1
        ce_u, vq_u = acc_ce / acc_n, acc_vq / acc_n
        act = guard.ok(update, ce_u, gnorm) if guard else "ok"
        lr = T.lr_at(update, warm, lr_base) * (guard.scale if guard else 1.0)
        for g in opt.param_groups:
            g["lr"] = lr
        if act == "skip":
            opt.zero_grad(set_to_none=True)
        else:
            opt.step()
            opt.zero_grad(set_to_none=True)
        now = time.time()
        rows.append({"update": update, "row": row, "ce": ce_u, "vq": vq_u, "grad": gnorm, "lr": lr, "act": act,
                     "seconds": now - t_page, "tokens_per_s": (row - start_row) * pool.shape[1] / max(now - t_page, 1e-6),
                     "t": time.strftime("%Y-%m-%d %H:%M:%S")})
        t_page = now
        if sink:
            sink(rows[-1])
        if update % 10 == 0:
            print(f"update {update}: ce {ce_u:.4f} vq {vq_u:.4f} grad {gnorm:.3f} {rows[-1]['tokens_per_s']:,.0f} tok/s "
                  f"({time.strftime('%H:%M:%S')})", flush=True)
        if not math.isfinite(ce_u + vq_u):
            rows[-1]["stopped"] = "non-finite loss"
            break
    return rows, row


# ---------------------------------------------------------------- measurements
@torch.no_grad()
def probe(model, pages: dict, dev, amp: bool, n_pages: int = 32, bs: int = 16) -> dict:
    """Eval mode, no dropout, on fixed held-out pages: unexplained energy per level (the trainer's vq definition,
    1.25 x the mean over levels), its final-level share, cosine between encoder output and codes, and tokens right
    through the codes (the product's path) against tokens right through the raw encoder output."""
    was = model.training
    model.eval()
    q, nlev, out = model.vq, len(model.vq.levels), {}
    for lang, arr in pages.items():
        arr = np.ascontiguousarray(arr[:n_pages])
        E = cos = 0.0
        Rl = np.zeros(nlev)
        seen = [torch.zeros(v, dtype=torch.bool, device=q.embeddings[0].weight.device) for v in q.vqvae_vocab_sizes]
        right = {"real": 0, "phantom": 0}
        tot = nb = 0
        L = arr.shape[1]
        for i in range(0, len(arr), bs):
            x = torch.from_numpy(np.ascontiguousarray(arr[i:i + bs])).to(dev).long()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                z = model._encode_pre_quant(x)
                zq = model.vq(z)[0]
            zf, zqf = z.float(), zq.float()
            Bn, L, C = zf.shape
            E += zf.pow(2).mean().item() * Bn
            cos += F.cosine_similarity(zf, zqf, dim=-1).sum().item()
            z_rest, z_hat = zf.clone(), torch.zeros_like(zf)
            for li, level in enumerate(q.levels):
                last = li == nlev - 1
                fBLC = z_rest if last else q._down_for_quant(z_rest, li, level)
                idx = q._distances(fBLC.reshape(-1, C), q.embeddings[li].weight).argmin(1)
                seen[li][idx] = True                                    # the distinct codes this level uses here
                qb = q.embeddings[li](idx.view(Bn, level))
                quantized = (qb if last else q._up_to_full(qb, li, L)).float()
                quantized = q._apply_quant_resi(quantized, li).float()
                z_hat, z_rest = z_hat + quantized, z_rest - quantized
                Rl[li] += F.mse_loss(z_hat, zf).item() * Bn
            for name, zz in (("real", zq), ("phantom", zf.to(z.dtype))):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    h = T.hidden_before_head(model, zz).reshape(-1, C)
                h_rows = h.shape[0]
                tgt = x.reshape(-1)
                for j in range(0, h_rows, 1024):          # count right tokens chunk by chunk: no logits are kept
                    right[name] += int((model.decoder.output_layer(h[j:j + 1024]).float().argmax(-1) == tgt[j:j + 1024]).sum())
            tot += x.numel()
            nb += Bn
        en = E / nb
        out[lang] = {"pages": int(nb), "energy": en, "vq_like": 1.25 * float(Rl.mean()) / nb,
                     "final_residual_share": float(Rl[-1]) / nb / en, "level0_share": float(Rl[0]) / nb / en,
                     "codes_in_use": [int(x.sum()) for x in seen], "cosine": cos / (nb * L), "real_tokens_right": 100.0 * right["real"] / tot,
                     "phantom_tokens_right": 100.0 * right["phantom"] / tot}
        out[lang]["phantom_gap"] = out[lang]["phantom_tokens_right"] - out[lang]["real_tokens_right"]
    if was:
        model.train()
    return out


def run_exam(model, pages: dict, dev, amp: bool) -> dict:
    return T.evaluate(model, pages, dev, amp)


def mean_over_langs(d: dict, key: str) -> float:
    return float(np.mean([d[l][key] for l in LANGS if l in d]))


def exam_mean(d: dict) -> float:
    return float(np.mean([d[f"eval/token_acc_{l}"] for l in LANGS if f"eval/token_acc_{l}" in d]))


# ---------------------------------------------------------------- the decision, fixed before any result
def decide(summaries: dict) -> dict:
    """summaries: arm -> summary.json. A fix wins if it cuts the control's drift by at least three quarters AND loses at
    most 0.10 points of exam tokens right against the control. If the control does not reproduce the drift, nothing is
    applied. An arm with fewer than 80 percent of the control's updates is not compared."""
    out = {"rule": RULE, "arms": {}, "winner": "none", "reason": ""}
    for arm, s in summaries.items():
        if not (s.get("exam_before") and s.get("exam_after") and s.get("probe_before") and s.get("probe_after")):
            out["arms"][arm] = {"complete": False, "why": "measurements missing"}
            continue
        out["arms"][arm] = {"complete": True, "updates": s.get("updates"),
                            "dE": exam_mean(s["exam_after"]) - exam_mean(s["exam_before"]),
                            "dE_lang": {l: s["exam_after"][f"eval/token_acc_{l}"] - s["exam_before"][f"eval/token_acc_{l}"] for l in LANGS},
                            "dV": mean_over_langs(s["probe_after"], "vq_like") - mean_over_langs(s["probe_before"], "vq_like"),
                            "dV_lang": {l: s["probe_after"][l]["vq_like"] - s["probe_before"][l]["vq_like"] for l in LANGS},
                            "d_cos": mean_over_langs(s["probe_after"], "cosine") - mean_over_langs(s["probe_before"], "cosine"),
                            "d_gap": mean_over_langs(s["probe_after"], "phantom_gap") - mean_over_langs(s["probe_before"], "phantom_gap")}
    c = out["arms"].get("control")
    if not c or not c["complete"]:
        out["reason"] = "no complete control arm, nothing applied"
        return out
    if c["dV"] <= RULE["control_min_drift"]:
        out["reason"] = f"the control did not reproduce the drift (dV {c['dV']:+.4f} an arm), nothing applied"
        return out
    wins = []
    for arm in ("freeze", "commit"):
        a = out["arms"].get(arm)
        if not a or not a["complete"]:
            continue
        if a["updates"] < RULE["min_updates_share"] * c["updates"]:
            a["compared"] = f"no: only {a['updates']} of the control's {c['updates']} updates"
            continue
        ok_v = a["dV"] <= RULE["drift_cut"] * c["dV"]
        ok_e = a["dE"] >= c["dE"] - RULE["exam_tolerance"]
        a["compared"] = f"drift {'cut' if ok_v else 'NOT cut'} ({a['dV']:+.4f} against control {c['dV']:+.4f}); exam {'kept' if ok_e else 'LOST'} ({a['dE']:+.3f} against control {c['dE']:+.3f})"
        if ok_v and ok_e:
            wins.append(arm)
    if not wins:
        out["reason"] = "no fix met both conditions; training resumes as it was"
        return out
    out["winner"] = max(wins, key=lambda a: (out["arms"][a]["dE"], a == "commit"))
    out["reason"] = f"{out['winner']} cut the drift and kept the exam; " + "; ".join(f"{a}: {out['arms'][a]['compared']}" for a in wins)
    return out


# ---------------------------------------------------------------- one arm
def load_config(path: str = "") -> dict:
    """The run config a checkpoint was made with: the model dict and the trainer's arguments. Default: the live run's."""
    p = Path(path) if path else ROOT / "runs" / "codec_v2" / "config.json"
    cfg = json.loads(p.read_text())
    if not (isinstance(cfg, dict) and "model" in cfg and "args" in cfg):
        raise SystemExit(f"{p}: not a run config (needs a model dict and the trainer's arguments)")
    return cfg


def run_arm(a: argparse.Namespace) -> dict:
    out = Path(a.out) if a.out else AB / ("smoke" if a.smoke else a.arm)
    out = out.resolve()
    if out == (ROOT / "runs" / "codec_v2").resolve() or (ROOT / "runs" / "codec_v2").resolve() in out.parents:
        raise SystemExit(f"refusing to write inside the live run folder: {out}")
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(getattr(a, "config", ""))
    c, args = cfg["model"], cfg["args"]
    dev = torch.device(a.device)
    amp = dev.type == "cuda"
    if amp:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(0)
    t0 = time.time()
    model, ck = load_model(Path(a.ckpt), c, 0, dev)
    model.load_state_dict(ck["model"])
    opt = make_opt(model, args["wd"], args["lr"])
    opt.load_state_dict(ck["opt"])
    torch.set_rng_state(ck["rng"]["torch"])
    try:
        random.setstate(ck["rng"]["python"])
        np.random.set_state(ck["rng"]["numpy"])
        if torch.cuda.is_available() and ck["rng"].get("cuda"):
            torch.cuda.set_rng_state_all(ck["rng"]["cuda"])
    except Exception as e:  # noqa: BLE001
        print("rng restore skipped:", e)
    guard = T.LossGuard()
    guard.load(ck["guard"]) if hasattr(guard, "load") and ck.get("guard") else None
    info = apply_arm(model, a.arm, a.commit_value,
                     json.loads(Path(a.weights).read_text())["weights"] if a.weights else None)
    print(f"arm {a.arm}: checkpoint step {ck['step']:,} update {ck['update']:,}; {info}", flush=True)

    ev = np.load(ROOT / "data" / "stack_v2" / "eval_v2.npz")
    n_exam = 8 if a.smoke else 256
    exam_pages = {l: ev[l][:n_exam] for l in LANGS}
    probe_pages = {l: ev[l] for l in LANGS}
    n_probe = 4 if a.smoke else 32
    before = json.loads(Path(a.before).read_text()) if a.before else None
    if before is None:
        before = {"exam": run_exam(model, exam_pages, dev, amp), "probe": probe(model, probe_pages, dev, amp, n_probe)}
    (out / "probe_before.json").write_text(json.dumps(before, indent=1))

    accum = 4 if a.smoke else c["accum"]
    n_pages = (2 * accum * c["bs"]) if a.smoke else a.updates * accum * c["bs"]
    pool, labels = page_order(Path(a.pool_dir), n_pages, c["ctx"], a.seed)
    rows_path = out / "results.jsonl"

    def _sink(r, _p=rows_path):
        with open(_p, "a") as f:
            f.write(json.dumps(r) + "\n")

    rows_path.write_text("")
    rows, _ = train_updates(model, opt, pool, 0, n_pages, c["bs"], accum, ck["update"], args["lr"], args["warmup"],
                            c["vocab"], dev, amp, guard, sink=_sink)
    after = {"exam": run_exam(model, exam_pages, dev, amp), "probe": probe(model, probe_pages, dev, amp, n_probe)}
    (out / "probe_after.json").write_text(json.dumps(after, indent=1))
    k = 10 if len(rows) >= 20 else max(1, len(rows) // 2)
    summary = {"arm": a.arm, "commit_value": a.commit_value if a.arm == "commit" else None, "info": info,
               "ckpt": str(a.ckpt), "ckpt_step": ck["step"], "ckpt_update": ck["update"], "start_update": ck["update"],
               "updates": len(rows), "pages": n_pages, "first_block": {l: labels[:40].count(l) for l in LANGS},
               "exam_pages": n_exam, "probe_pages": n_probe, "smoke": bool(a.smoke),
               "exam_before": before["exam"], "exam_after": after["exam"], "probe_before": before["probe"], "probe_after": after["probe"],
               "training": {"ce_first": float(np.mean([r["ce"] for r in rows[:k]])) if rows else None,
                            "ce_last": float(np.mean([r["ce"] for r in rows[-k:]])) if rows else None,
                            "vq_first": float(np.mean([r["vq"] for r in rows[:k]])) if rows else None,
                            "vq_last": float(np.mean([r["vq"] for r in rows[-k:]])) if rows else None,
                            "grad_last": rows[-1]["grad"] if rows else None, "lr_last": rows[-1]["lr"] if rows else None,
                            "tokens_per_s": float(np.mean([r["tokens_per_s"] for r in rows])) if rows else None,
                            "stopped": rows[-1].get("stopped") if rows else "no updates"},
               "wall_s": time.time() - t0, "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if amp else 0.0,
               "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    log_mlflow(summary, rows)
    print(f"arm {a.arm} done in {summary['wall_s']:.0f} s: {len(rows)} updates; exam mean {exam_mean(before['exam']):.2f} -> "
          f"{exam_mean(after['exam']):.2f}; fixed-page unexplained {mean_over_langs(before['probe'], 'vq_like'):.4f} -> "
          f"{mean_over_langs(after['probe'], 'vq_like'):.4f}; cosine {mean_over_langs(before['probe'], 'cosine'):.4f} -> "
          f"{mean_over_langs(after['probe'], 'cosine'):.4f}; peak {summary['peak_mem_gb']:.2f} GB", flush=True)
    return summary


def log_mlflow(summary: dict, rows: list) -> None:
    try:
        import mlflow
        mlflow.set_tracking_uri("http://127.0.0.1:5020")
        exp = mlflow.set_experiment("chintak.codec-v2-ab").experiment_id
        with mlflow.start_run(experiment_id=exp, run_name=f"{summary['arm']}-step{summary['ckpt_step']}-{summary['finished'][:16]}") as r:
            mlflow.set_tags({"arm": summary["arm"], "ckpt_step": summary["ckpt_step"], "smoke": str(summary["smoke"]),
                             "why": "owner's order 2026-12-05 22:40: prove the drift fix on a copy before resuming"})
            for row in rows:
                mlflow.log_metrics({k: row[k] for k in ("ce", "vq", "grad", "lr", "tokens_per_s")}, step=row["update"])
            for when in ("before", "after"):
                for l in LANGS:
                    mlflow.log_metrics({f"{when}/token_acc_{l}": summary[f"exam_{when}"][f"eval/token_acc_{l}"],
                                        **{f"{when}/{k}_{l}": summary[f"probe_{when}"][l][k] for k in
                                           ("vq_like", "cosine", "phantom_gap", "final_residual_share")}})
            mlflow.log_metric("updates", summary["updates"])
            mlflow.log_metric("peak_mem_gb", summary["peak_mem_gb"])
    except Exception as e:  # noqa: BLE001
        print("mlflow logging skipped:", e)


def main() -> int:
    ap = argparse.ArgumentParser(description="A/B test on a copy of the codebook checkpoint")
    ap.add_argument("--arm", required=True, choices=("control", "freeze", "commit", "prop"))
    ap.add_argument("--ckpt", default=str(AB / "ckpt_base.pt"))
    ap.add_argument("--pool-dir", default=str(AB))
    ap.add_argument("--config", default="", help="run config to build the model from (default: runs/codec_v2/config.json)")
    ap.add_argument("--updates", type=int, default=130)
    ap.add_argument("--commit-value", type=float, default=8.0)
    ap.add_argument("--weights", default="", help="pull_weights.json: the per-level shares of the pull (prop arm)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--before", default="", help="probe_before.json of the control arm (same start, saves a minute)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    s = run_arm(a)
    return 0 if s["updates"] > 0 and not s["training"]["stopped"] else 1


if __name__ == "__main__":
    sys.exit(main())
