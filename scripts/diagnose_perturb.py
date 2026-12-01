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

from src.nib import N_CODES   # 4096 - the code embedding table bound

KS = [0, 4, 16, 64]


def perturb(tgt: torch.Tensor, k: int, seed: int = 0) -> torch.Tensor:
    """Replace exactly k positions with a wrong-but-valid code
    ((v+1) mod N_CODES guarantees a change within the table), deterministic
    per seed."""
    t = tgt.clone()
    n = t.numel()
    if k == 0:
        return t
    gen = torch.Generator().manual_seed(seed)
    pos = torch.randperm(n, generator=gen)[:k]
    t[pos] = (t[pos] + 1) % N_CODES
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
    # one CLEAN forward per episode (k-independent), then per-k corrupted
    # forwards; each arm scores the SAME position window: positions after
    # the last corrupted one. Clean-vs-corrupted on identical positions -
    # the delta is the recovery deficit, not the position-ramp artifact.
    clean_logits = {}
    for i in val_idx:
        ctx, tgt, task, mask, _meta = ds[i]
        n = int(mask.sum())
        t_in = shift_right(tgt[:n]).unsqueeze(0).to("cuda")
        with torch.no_grad():
            clean_logits[i] = model(ctx.unsqueeze(0).to("cuda"),
                                    task.unsqueeze(0).to("cuda"),
                                    t_in)[0].argmax(-1)[:n].cpu()

    results = {}
    for k in KS:
        accs_p, accs_c = [], []
        for i in val_idx:
            ctx, tgt, task, mask, _meta = ds[i]
            n = int(mask.sum())
            if n < 2:
                continue
            gold = tgt[:n]
            k_eff = min(k, n - 1)
            p = perturb(gold, k_eff, seed=i)
            last = int((p != gold).nonzero().max()) if k_eff else -1
            after = torch.arange(n) > last
            if after.sum() == 0:
                continue
            t_in = shift_right(p).unsqueeze(0).to("cuda")
            with torch.no_grad():
                logits = model(ctx.unsqueeze(0).to("cuda"),
                               task.unsqueeze(0).to("cuda"), t_in)
            pred = logits[0].argmax(-1)[:n].cpu()
            accs_p.append(float((pred[after] == gold[after]).float().mean()))
            accs_c.append(float((clean_logits[i][after]
                                 == gold[after]).float().mean()))
        results[f"k={k}"] = {
            "mean_top1_corrupted": sum(accs_p) / len(accs_p),
            "mean_top1_clean_same_window": sum(accs_c) / len(accs_c),
            "recovery_delta": (sum(accs_c) - sum(accs_p)) / len(accs_p),
            "n": len(accs_p),
        }
        print(f"k={k}: corrupted {results[f'k={k}']['mean_top1_corrupted']:.4f} "
              f"clean-same-window "
              f"{results[f'k={k}']['mean_top1_clean_same_window']:.4f} "
              f"delta {results[f'k={k}']['recovery_delta']:+.4f}",
              flush=True)

    out = {"ckpt": args.ckpt, "ks": KS, "results": results,
           "seconds": round(time.time() - t0, 1)}
    (ROOT / "results" / "perturb_diag.json").write_text(json.dumps(out,
                                                                   indent=2))
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
