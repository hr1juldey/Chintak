"""Divergence ledger: free-decode N val episodes and record WHERE each
rollout dies - the first-mistake position is the curriculum specification
for the rollout track (plan Phase 1, T1.1).

Load path replicates scripts/g1c_nib_train.py exactly (same seed, same
split, same cache attach - F19 law, same checkpoint dict shape) so the
ledger's episodes are the same exam the trainer's eval used.

Usage:
  uv run python scripts/diagnose_rollout.py [--n 64] [--batch 16]
      [--ckpt runs/nib/best.pt]
Output: results/rollout_diag.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def first_error_pos(pred: list[int], gold: list[int]) -> int | None:
    """Index of the first mismatch, None on a perfect rollout."""
    for i, (p, g) in enumerate(zip(pred, gold)):
        if p != g:
            return i
    return None


def survival_frac(pred: list[int], gold: list[int]) -> float:
    """Fraction of the episode survived before the first fatal mistake."""
    n = len(gold)
    fe = first_error_pos(pred, gold)
    return (fe if fe is not None else n) / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--ckpt", default="runs/nib/best.pt")
    ap.add_argument("--n-task-views", type=int, default=1,
                    help="must match the checkpoint's head width (pl005=4)")
    args = ap.parse_args()

    import random

    import torch

    from src.nib import Nib, load_weights
    from src.nib_data import NibDataset, attach_task_pool

    ds = NibDataset("data/episodes/*.jsonl", ROOT / "models" / "codec_v1.pt",
                    device="cuda", extra_mined="data/nib_sft/episodes.jsonl",
                    allow_empty_canvas=True)   # diagnostic: prints, never gates
    cache = ROOT / "runs" / "nib" / "task_cache_pl001.pt"
    pool = torch.load(cache).float()
    attach_task_pool(ds, pool)

    # the trainer's exact val split (seed 42, val_frac 0.1, sorted idx)
    idx = list(range(len(ds)))
    random.Random(42).shuffle(idx)
    n_val = max(2, int(len(ds) * 0.1))
    val_idx = sorted(idx[:n_val])

    model = Nib(n_task_views=args.n_task_views).to("cuda")
    st = torch.load(ROOT / args.ckpt, map_location="cuda")
    load_weights(model, st["model"] if "model" in st else st)
    model.eval()

    t0 = time.time()
    ledger = []
    for start in range(0, min(args.n, len(val_idx)), args.batch):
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
            fe = first_error_pos(p, g)
            ledger.append({
                "episode": batch_idx[k], "n_codes": n,
                "first_error": fe,
                "survival_frac": (fe if fe is not None else n) / n,
            })
        print(f"[{start + len(items)}/{args.n}] "
              f"last survival {ledger[-1]['survival_frac']:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)

    surv = [e["survival_frac"] for e in ledger]
    # first-error deciles: WHERE do rollouts die (relative position)
    hist = [0] * 10
    for e in ledger:
        if e["first_error"] is not None:
            hist[min(9, int(10 * e["first_error"] / e["n_codes"]))] += 1
    out = {
        "ckpt": args.ckpt, "n_episodes": len(ledger),
        "mean_survival_frac": sum(surv) / len(surv),
        "median_survival_frac": sorted(surv)[len(surv) // 2],
        "perfect_rollouts": sum(1 for e in ledger if e["first_error"] is None),
        "first_error_decile_histogram": hist,
        "ledger": ledger,
        "seconds": round(time.time() - t0, 1),
    }
    out_path = ROOT / "results" / "rollout_diag.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items()
                      if k != "ledger"}), flush=True)


if __name__ == "__main__":
    main()
