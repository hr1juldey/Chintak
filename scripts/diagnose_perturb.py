"""Perturbation sensitivity: how much does teacher-forced accuracy drop
when the fed prefix contains k wrong codes? Steep drop = the model has no
error recovery (self-conditioning deficit - P1 levers). Flat = the model
ignores prefix errors (content/plan deficit - the body question).

Mechanics: the eval feeds the model the gold answer so-far (shifted).
We corrupt k positions of the gold before the shift, then measure top1
accuracy on positions AFTER the last corrupted one - exactly the
"continue correctly after a mistake" skill.

Usage:
  uv run python scripts/diagnose_perturb.py [--n 32] [--ckpt runs/nib/best.pt]
Output: results/perturb_diag.json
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

VOCAB = 8192
KS = [0, 4, 16, 64]


def perturb(tgt: torch.Tensor, k: int, seed: int = 0) -> torch.Tensor:
    """Replace exactly k positions with a wrong-but-valid code
    ((v+1) mod VOCAB guarantees a change), deterministic per seed."""
    t = tgt.clone()
    n = t.numel()
    if k == 0:
        return t
    gen = torch.Generator().manual_seed(seed)
    pos = torch.randperm(n, generator=gen)[:k]
    t[pos] = (t[pos] + 1) % VOCAB
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--ckpt", default="runs/nib/best.pt")
    args = ap.parse_args()

    import random

    from src.nib import Nib, shift_right
    from src.nib_data import NibDataset, attach_task_pool

    ds = NibDataset("data/episodes/*.jsonl", ROOT / "models" / "codec_v1.pt",
                    device="cuda", extra_mined="data/nib_sft/episodes.jsonl")
    cache = ROOT / "runs" / "nib" / "task_cache_pl001.pt"
    pool = torch.load(cache).float()
    attach_task_pool(ds, pool)

    idx = list(range(len(ds)))
    random.Random(42).shuffle(idx)
    n_val = max(2, int(len(ds) * 0.1))
    val_idx = sorted(idx[:n_val])[:args.n]

    model = Nib().to("cuda")
    st = torch.load(ROOT / args.ckpt, map_location="cuda")
    model.load_state_dict(st["model"] if "model" in st else st)
    model.eval()

    t0 = time.time()
    results = {}
    for k in KS:
        accs = []
        for i in val_idx:
            ctx, tgt, task, mask, _meta = ds[i]
            n = int(mask.sum())
            gold = tgt[:n]
            p = perturb(gold, min(k, max(1, n - 1)), seed=i)
            # position 0's input is pad (shift law F17); corrupt positions
            # j means the model must continue at j+1..n from a wrong j
            t_in = shift_right(p).unsqueeze(0).to("cuda")
            with torch.no_grad():
                logits = model(ctx.unsqueeze(0).to("cuda"),
                               task.unsqueeze(0).to("cuda"), t_in)
            pred = logits[0].argmax(dim=-1)[:n].cpu()
            k_eff = int((p != gold).sum())
            after = torch.arange(n) > (0 if k_eff == 0 else
                                       int((p != gold).nonzero().max()))
            accs.append(float((pred[after] == gold[after]).float().mean()))
        results[f"k={k}"] = {
            "mean_top1_after_corruption": sum(accs) / len(accs),
            "n": len(accs),
        }
        print(f"k={k}: acc after corruption "
              f"{results[f'k={k}']['mean_top1_after_corruption']:.4f}",
              flush=True)

    out = {"ckpt": args.ckpt, "ks": KS, "results": results,
           "seconds": round(time.time() - t0, 1)}
    (ROOT / "results" / "perturb_diag.json").write_text(json.dumps(out,
                                                                   indent=2))
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
