"""k-NN probe on the trunk latents (ruling 0a, branch F).

Bypasses the head. For each of the 160 held-out episodes, find the k
nearest TRAIN episodes by cosine similarity of the pooled task latents
(the same 16x1536 vectors the head receives) and ask: is the gold first
code among the neighbours' first codes?

  kNN any@16 >> head pass@16  -> the latents carry first-code information
                                 the head fails to extract (head bottleneck)
  kNN any@16 ~ majority floor -> the latents carry little; the trunk's
                                 input (issue text only) is the bottleneck
Reported with the majority-code floor so a high-floor corpus cannot fool it.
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
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--n-train", type=int, default=4000)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--out", default="results/knn_latent_probe.json")
    args = ap.parse_args()
    import torch
    from src.nib_data import NibDataset

    ds = NibDataset("data/episodes/*.jsonl", ROOT / "models" / "codec_v1.pt",
                    device="cuda", extra_mined="data/nib_sft/episodes.jsonl",
                    allow_empty_canvas=True)
    idx = list(range(len(ds)))
    random.Random(42).shuffle(idx)
    n_val = max(2, int(len(ds) * 0.1))
    val_idx = sorted(idx[:n_val])[:args.n]
    train_pool = idx[n_val:]
    random.Random(7).shuffle(train_pool)
    train_idx = sorted(train_pool[:args.n_train])

    pool = torch.load(ROOT / "runs" / "nib" / "task_cache_pl001.pt").float()
    pool = pool.reshape(len(ds), -1)
    pool = torch.nn.functional.normalize(pool, dim=-1).to("cuda")
    print(f"latents {tuple(pool.shape)}", flush=True)

    t0 = time.time()
    def first_codes(ix):
        out = []
        for n, i in enumerate(ix):
            out.append(int(ds[i][1][0]))            # gold first code
            if (n + 1) % 500 == 0:
                print(f"  encoded {n + 1}/{len(ix)}", flush=True)
        return out
    fc_val = first_codes(val_idx)
    fc_tr = first_codes(train_idx)
    print(f"encoded in {time.time() - t0:.0f}s", flush=True)

    a = pool[val_idx]
    b = pool[train_idx]
    sims = a @ b.T                                   # (n_val, n_train)
    top = sims.topk(args.k, dim=1).indices.tolist()
    any_hit = sum(fc_val[v] in {fc_tr[j] for j in top[v]}
                  for v in range(len(val_idx))) / len(val_idx)
    vote_hit = sum(Counter(fc_tr[j] for j in top[v]).most_common(1)[0][0]
                   == fc_val[v] for v in range(len(val_idx))) / len(val_idx)
    floor = Counter(fc_tr).most_common(1)[0][1] / len(fc_tr)
    rand_hit = sum(fc_val[v] in {fc_tr[j] for j in
                                 random.Random(v).sample(range(len(fc_tr)),
                                                         args.k)}
                   for v in range(len(val_idx))) / len(val_idx)
    res = {"n_val": len(val_idx), "n_train": len(train_idx), "k": args.k,
           "knn_any_hit": round(any_hit, 4), "knn_vote_top1": round(vote_hit, 4),
           "random_k_any_hit": round(rand_hit, 4),
           "majority_floor_train": round(floor, 4),
           "head_pl006_same_episodes": {"greedy": 0.0875, "any16_T0.8": 0.256}}
    (ROOT / args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2), flush=True)
    print("KNN_PROBE_DONE", flush=True)


if __name__ == "__main__":
    main()
