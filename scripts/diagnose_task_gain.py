"""Weight-space programming, intervention 1: conditioning-gain probe.

The head's ONLY pathway for task conditioning is task_proj (Linear
1536->640) feeding 16 token-rows that every position attends to. The
pos0 diagnostic measured first-code accuracy at 10% - the opening
ignores conditioning. This probe scales task_proj's output by k
(weight AND bias multiplied - a pure gain change, exactly reversible)
and measures first-code + content accuracy at k in {0.5, 1, 2, 4, 8}.

If accuracy moves with k, the head under/over-weights its conditioning
input - a weight-space fact. If flat, the information is not in the
pathway at any gain - the retrain prescription is confirmed.

Usage: uv run python scripts/diagnose_task_gain.py [--n 128]
Output: results/task_gain_diag.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

KS = [0.5, 1.0, 2.0, 4.0, 8.0]


def scale_task_proj(model, k: float):
    """In-place gain change on the conditioning pathway; returns the
    pristine tensors for restore. k=1 is identity. Pure weight-space
    edit - no retraining, exactly reversible."""
    w = model.task_proj.weight.data
    b = model.task_proj.bias.data if model.task_proj.bias is not None \
        else None
    saved = (w.clone(), None if b is None else b.clone())
    w.mul_(k)
    if b is not None:
        b.mul_(k)
    return saved


def restore_task_proj(model, saved):
    w, b = saved
    model.task_proj.weight.data.copy_(w)
    if b is not None:
        model.task_proj.bias.data.copy_(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--ckpt", default="runs/nib/best.pt")
    args = ap.parse_args()

    from src.nib import Nib, shift_right
    from src.nib_data import NibDataset, attach_task_pool

    ds = NibDataset("data/episodes/*.jsonl", ROOT / "models" / "codec_v1.pt",
                    device="cuda", extra_mined="data/nib_sft/episodes.jsonl")
    attach_task_pool(ds, torch.load(
        ROOT / "runs" / "nib" / "task_cache_pl001.pt").float())
    idx = list(range(len(ds)))
    random.Random(42).shuffle(idx)
    n_val = max(2, int(len(ds) * 0.1))
    val_idx = sorted(idx[:n_val])[:args.n]

    model = Nib().to("cuda")
    st = torch.load(ROOT / args.ckpt, map_location="cuda")
    model.load_state_dict(st["model"] if "model" in st else st)
    model.eval()

    results = {}
    for k in KS:
        saved = scale_task_proj(model, k)
        first_correct, first_top5, pos1_correct = 0, 0, 0
        n_ep = 0
        for i in val_idx:
            ctx, tgt, task, mask, _meta = ds[i]
            n = int(mask.sum())
            if n < 2:
                continue
            t_in = shift_right(tgt[:n]).unsqueeze(0).to("cuda")
            with torch.no_grad():
                logits = model(ctx.unsqueeze(0).to("cuda"),
                               task.unsqueeze(0).to("cuda"), t_in)
            top5 = logits[0, 0].topk(5).indices.tolist()
            first_correct += int(top5[0] == int(tgt[0]))
            first_top5 += int(int(tgt[0]) in top5)
            pos1_correct += int(int(logits[0, 1].argmax()) == int(tgt[1]))
            n_ep += 1
        restore_task_proj(model, saved)
        results[f"k={k}"] = {
            "first_code_top1": first_correct / n_ep,
            "first_code_top5": first_top5 / n_ep,
            "position1_top1": pos1_correct / n_ep,
            "n": n_ep,
        }
        print(f"k={k}: first-code top1 {first_correct / n_ep:.4f} "
              f"top5 {first_top5 / n_ep:.4f} pos1 {pos1_correct / n_ep:.4f}",
              flush=True)

    out = {"ckpt": args.ckpt, "ks": KS, "results": results,
           "verdict": "flat -> retrain confirmed; "
                      "moves -> weight-space gain fact for rung-2"}
    (ROOT / "results" / "task_gain_diag.json").write_text(json.dumps(out,
                                                                    indent=2))
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
