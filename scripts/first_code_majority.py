"""First-code majority breakdown (ruling 0a, branch F; 05:10 Dec 3).

The Dory harness printed majority_code_floor = 0.0688: 6.9% of the 160
held-out episodes share ONE first code. pl006's greedy first-code is 0.0875.
This script asks what the head's hits are made of:

  - how many greedy hits ARE the majority code
  - greedy / any@16 accuracy on the NON-majority episodes (the real door)
  - what the majority code's window decodes to (and the top-5 codes)
Same episode selection and the same sampling seeds as the Tier-1 sweep.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/nib_pl006/best.pt")
    ap.add_argument("--n-task-views", type=int, default=1)
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--out", default="results/first_code_majority_pl006.json")
    args = ap.parse_args()
    import torch
    from src.nib import Nib, load_weights
    from src.nib_data import NibDataset, attach_task_pool
    from scripts.diagnose_decode_sweep import K, TEMPS

    ds = NibDataset("data/episodes/*.jsonl", ROOT / "models" / "codec_v1.pt",
                    device="cuda", extra_mined="data/nib_sft/episodes.jsonl",
                    allow_empty_canvas=True)
    attach_task_pool(ds, torch.load(ROOT / "runs" / "nib" / "task_cache_pl001.pt").float())
    idx = list(range(len(ds)))
    random.Random(42).shuffle(idx)
    n_val = max(2, int(len(ds) * 0.1))
    val_idx = sorted(idx[:n_val])[:args.n]

    model = Nib(n_task_views=args.n_task_views).to("cuda")
    st = torch.load(ROOT / args.ckpt, map_location="cuda")
    load_weights(model, st["model"] if "model" in st else st)
    model.eval()

    items = [ds[i] for i in val_idx]
    ctx = torch.stack([x[0] for x in items]).to("cuda")
    task = torch.stack([x[2] for x in items]).to("cuda")
    golds = [x[1][:200].tolist() for x in items]
    firsts = []
    for s0 in range(0, len(items), 8):
        ch = ctx[s0:s0 + 8]
        pad = torch.zeros(ch.shape[0], 1, dtype=torch.long, device="cuda")
        with torch.no_grad():
            logits = model(ch, task[s0:s0 + 8], pad)
        firsts.append(logits[:, 0, :].float().cpu())
    first = torch.cat(firsts)
    greedy = [int(first[k].argmax()) for k in range(len(items))]
    any16 = []
    for k in range(len(items)):
        probs = torch.softmax(first[k] / 0.8, dim=-1)
        g = torch.Generator().manual_seed(1000 + k)        # sweep's seed
        draws = torch.multinomial(probs, K, replacement=True, generator=g)
        any16.append(bool((draws == golds[k][0]).any()))

    gold0 = [g[0] for g in golds]
    cnt = Counter(gold0)
    maj, maj_n = cnt.most_common(1)[0]
    is_maj = [g == maj for g in gold0]
    nm = [k for k in range(len(items)) if not is_maj[k]]

    def acc(ix, pred):
        return sum(pred[k] for k in ix) / max(1, len(ix))

    # decode a gold window per top code (first episode carrying it)
    def decode_window(code):
        for k, g in enumerate(golds):
            if g[0] == code:
                idx_t = torch.tensor([g], dtype=torch.long, device="cuda")
                toks = ds.model.decode(idx_t).argmax(-1)[0].cpu()
                return ds.tok.decode(toks.tolist())
        return ""

    top = []
    for code, n in cnt.most_common(5):
        top.append({"code": int(code), "n": n, "share": round(n / len(items), 4),
                    "decodes_to": decode_window(code)[:120]})

    res = {
        "ckpt": args.ckpt, "n": len(items), "majority_code": int(maj),
        "majority_share": round(maj_n / len(items), 4),
        "greedy_acc_all": acc(range(len(items)), [g == gd for g, gd in zip(greedy, gold0)]),
        "greedy_hits": sum(g == gd for g, gd in zip(greedy, gold0)),
        "greedy_hits_that_are_majority": sum(greedy[k] == gold0[k] for k in range(len(items)) if is_maj[k]),
        "greedy_pred_majority_rate": round(sum(g == maj for g in greedy) / len(items), 4),
        "greedy_acc_non_majority": acc(nm, [greedy[k] == gold0[k] for k in range(len(items))]),
        "any16_T0.8_all": acc(range(len(items)), any16),
        "any16_T0.8_non_majority": acc(nm, any16),
        "n_non_majority": len(nm),
        "top5_first_codes": top,
    }
    (ROOT / args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2), flush=True)
    print("MAJORITY_DONE", flush=True)


if __name__ == "__main__":
    main()
