"""Oracle-latent diagnostic: the head-vs-body fault isolator (plan T1.3).

Build latents from text that TRIVIALLY CONTAINS the gold (task + gold
patch through the same frozen writer, same 16-row pooling), then run the
identical free-decode survival ledger. Decision rule:
  oracle survival >= 3x real  -> the BODY's latents under-inform (rung-2
                                 graft outranks head-side training)
  oracle survival <= 1.5x real -> the HEAD/paradigm is the wall
                                 (scheduled sampling + RFT first)

Real survival comes from results/rollout_diag.json (same episodes, same
seed split, same checkpoint).

Usage:
  uv run python scripts/diagnose_oracle.py [--n 64] [--batch 16]
Output: results/oracle_diag.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def oracle_text(task: str, gold: str, limit: int = 1000) -> str:
    """Writer input that trivially contains the answer. Truncated at the
    same limit build_task_cache uses - a partial-gold oracle is the
    CONSERVATIVE test: if survival jumps even with partial gold, the body
    is definitively the wall when under-informed."""
    return f"{task}\nGOLD PATCH:\n{gold}"[:limit]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--ckpt", default="runs/nib/best.pt")
    ap.add_argument("--writer-device", default="cuda",
                    help="cpu when the GPU is occupied (e.g. ollama)")
    args = ap.parse_args()

    import random

    from src.nib import Nib
    from src.nib_data import NibDataset, attach_task_pool
    from src.writer import load_writer, trunk_hidden

    ds = NibDataset("data/episodes/*.jsonl", ROOT / "models" / "codec_v1.pt",
                    device="cuda", extra_mined="data/nib_sft/episodes.jsonl")
    cache = ROOT / "runs" / "nib" / "task_cache_pl001.pt"
    real_pool = torch.load(cache).float()

    idx = list(range(len(ds)))
    random.Random(42).shuffle(idx)
    n_val = max(2, int(len(ds) * 0.1))
    val_idx = sorted(idx[:n_val])[:args.n]

    # oracle latents: same writer, same pooling, text = task + gold
    w, wtok = load_writer()
    w = w.to(args.writer_device)
    oracle_rows = []
    t_enc = time.time()
    for j, i in enumerate(val_idx):
        repo, pr = ds.keys[i]
        ep = ds.eps[(repo, pr)]
        text = oracle_text(ep.task_text or "",
                           (ep.gold_diff or "")[:3000])
        with torch.no_grad():
            h = trunk_hidden(w, wtok, text).cpu()
        h = h[0] if h.dim() == 3 else h
        if h.shape[0] == 0:
            oracle_rows.append(torch.zeros(16, 1536))
        else:
            sel = torch.linspace(0, h.shape[0] - 1, 16).long()
            oracle_rows.append(h[sel].float())
        if (j + 1) % 16 == 0:
            print(f"oracle latents {j + 1}/{len(val_idx)} "
                  f"({time.time() - t_enc:.0f}s)", flush=True)
    del w
    torch.cuda.empty_cache()

    # swap the pool: same dataset, oracle instructions
    oracle_pool = real_pool.clone()
    for j, i in enumerate(val_idx):
        oracle_pool[i] = oracle_rows[j]
    attach_task_pool(ds, oracle_pool)

    model = Nib().to("cuda")
    st = torch.load(ROOT / args.ckpt, map_location="cuda")
    model.load_state_dict(st["model"] if "model" in st else st)
    model.eval()

    t0 = time.time()
    ledger = []
    for start in range(0, len(val_idx), args.batch):
        batch_idx = val_idx[start:start + args.batch]
        items = [ds[i] for i in batch_idx]
        ctx = torch.stack([x[0] for x in items]).to("cuda")
        task = torch.stack([x[2] for x in items]).to("cuda")
        with torch.no_grad():
            pred = model.generate(ctx, task)
        for k, (_c, tgt, _t, mask, _meta) in enumerate(items):
            n = int(mask.sum())
            p = pred[k][:n].tolist()
            g = tgt[:n].tolist()
            fe = next((i2 for i2, (a, b) in enumerate(zip(p, g))
                       if a != b), None)
            ledger.append({"episode": batch_idx[k], "n_codes": n,
                           "first_error": fe,
                           "survival_frac": (fe if fe is not None else n) / n})
        print(f"[{start + len(items)}/{len(val_idx)}] "
              f"oracle survival {ledger[-1]['survival_frac']:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)

    oracle_surv = sum(e["survival_frac"] for e in ledger) / len(ledger)
    real_path = ROOT / "results" / "rollout_diag.json"
    real_surv = None
    if real_path.exists():
        real_surv = json.loads(real_path.read_text())["mean_survival_frac"]
    verdict = "unknown (run diagnose_rollout first)"
    if real_surv:
        ratio = oracle_surv / real_surv if real_surv > 0 else float("inf")
        verdict = ("BODY-BOUND: latents under-inform - rung-2 graft "
                   f"outranks head training (ratio {ratio:.2f}x)"
                   if ratio >= 3 else
                   "HEAD-BOUND: paradigm is the wall - scheduled sampling "
                   f"+ RFT first (ratio {ratio:.2f}x)" if ratio <= 1.5 else
                   f"MIXED (ratio {ratio:.2f}x): both levers matter")
    out = {"ckpt": args.ckpt, "n_episodes": len(ledger),
           "oracle_mean_survival_frac": oracle_surv,
           "real_mean_survival_frac": real_surv, "verdict": verdict,
           "ledger": ledger, "seconds": round(time.time() - t0, 1)}
    (ROOT / "results" / "oracle_diag.json").write_text(json.dumps(out,
                                                                  indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "ledger"}),
          flush=True)


if __name__ == "__main__":
    main()
