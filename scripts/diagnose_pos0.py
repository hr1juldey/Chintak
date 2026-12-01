"""Position-0 probe: the ledger showed 58/64 rollouts die at code 0 and
none survive past code 2. Position 0's input is PAD in BOTH teacher-forced
and free decode - the trainer's 62% average silently includes a ~0% hole
at the start. This probe answers, per held-out episode:

  - is argmax@0 right? (never, per the ledger)
  - WHERE is the right code ranked at position 0? (top-20)
  - what is the model's default first code? (a constant would mean a
    learned "always open like this" habit - a ranking/curriculum fault;
    scattered would mean position 0 carries no learnable signal)

Usage: uv run python scripts/diagnose_pos0.py [--n 128]
Output: results/pos0_diag.json
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def rank_of(gold: int, topk: list[int]) -> int:
    """0-based rank of gold in topk, -1 if absent. Pure."""
    return topk.index(gold) if gold in topk else -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=128)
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
    st = torch.load(ROOT / "runs" / "nib" / "best.pt", map_location="cuda")
    model.load_state_dict(st["model"] if "model" in st else st)
    model.eval()

    ranks, argmax0, gold0s, pos1_top1 = [], [], [], []
    for i in val_idx:
        ctx, tgt, task, mask, _meta = ds[i]
        n = int(mask.sum())
        if n < 2:
            continue
        t_in = shift_right(tgt[:n]).unsqueeze(0).to("cuda")
        with torch.no_grad():
            logits = model(ctx.unsqueeze(0).to("cuda"),
                           task.unsqueeze(0).to("cuda"), t_in)
        topk = logits[0, 0].topk(20).indices.tolist()   # position-0 ranks
        gold0 = int(tgt[0])
        gold0s.append(gold0)
        argmax0.append(topk[0])
        ranks.append(rank_of(gold0, topk))
        pos1_top1.append(int(logits[0, 1].argmax()) == int(tgt[1]))

    r = collections.Counter()
    for x in ranks:
        r["rank-1" if x == 0 else
          f"rank-{x + 1}" if 0 < x < 5 else
          "top5-20" if 5 <= x < 20 else "absent"] += 1
    am = collections.Counter(argmax0).most_common(5)
    out = {
        "n": len(ranks),
        "position0_argmax_correct": sum(1 for a, g in zip(argmax0, gold0s)
                                        if a == g),
        "rank_histogram": dict(r),
        "position1_teacher_forced_top1": sum(pos1_top1) / len(pos1_top1),
        "most_common_argmax0": am,
        "distinct_gold_first_codes": len(set(gold0s)),
        "distinct_predicted_first_codes": len(set(argmax0)),
    }
    (ROOT / "results" / "pos0_diag.json").write_text(json.dumps(out,
                                                                indent=2))
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
