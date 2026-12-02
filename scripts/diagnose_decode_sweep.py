"""Decode sweep (DECISION_TREES_PL003, arm 2): can decode-time search
open the door without any training?

Three tiers on the 64-episode ledger set (same load path as
diagnose_rollout.py, F19 law):
- Tier 0  parallel decode: the NCM paper generates all codes within a
  level in PARALLEL. Ours was trained teacher-forced sequential. One
  forward, argmax at all 200 first-window positions with pad input -
  measures the parallel-mode price (informs rung-2 design).
- Tier 1  first-code best-of-K x temperature: does sampling ever place
  the GOLD first code among K=16 draws (10% greedy baseline)?
- Tier 2  sampled rollouts (first 100 codes, n=16 candidates):
  any-survival past the door, best first-error, content per-code of
  the oracle-best candidate vs the mean, and a realistic no-gold
  selector (self-confidence by teacher-forced scoring).

Usage:
  uv run python scripts/diagnose_decode_sweep.py [--n-rollout 24]
Output: results/decode_sweep.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TEMPS = [0.2, 0.4, 0.6, 0.8]
ROLLOUT_TEMPS = [0.2, 0.6]
K = 16


def first_code_hits(logits_row: list[float], gold: int,
                    temps: list[float], k: int,
                    seed: int = 0) -> dict[float, float]:
    """Fraction of temps where any of k sampled first codes equals gold.
    Pure: softmax over a 1-D logit row, multinomial draws."""
    import torch
    g = torch.Generator().manual_seed(seed)
    row = torch.tensor(logits_row, dtype=torch.float64)
    out = {}
    for t in temps:
        probs = torch.softmax(row / t, dim=-1)
        draws = torch.multinomial(probs, k, replacement=True,
                                  generator=g)
        out[round(t, 2)] = float((draws == gold).any())
    return out


def best_first_error(candidates: list[list[int]],
                     gold: list[int]) -> int:
    """Longest survival over candidates: first mismatch index, or
    len(pred) if the candidate matches gold through its own length."""
    best = 0
    for pred in candidates:
        fe = len(pred)
        for i, (p, gd) in enumerate(zip(pred, gold)):
            if p != gd:
                fe = i
                break
        best = max(best, fe)
    return best


def per_code_acc(pred: list[int], gold: list[int], n: int) -> float:
    """Mean per-code accuracy over the first n positions."""
    if n <= 0:
        return 0.0
    m = sum(1 for i in range(min(n, len(pred)))
            if pred[i] == gold[i])
    return m / n


def blank_ctx(ctx):
    """Ablation (ruling 0a/F): replace the canvas codes with the zero
    padding the blind corpus carried, keeping shape and dtype."""
    import torch
    return torch.zeros_like(ctx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--n-rollout", type=int, default=24)
    ap.add_argument("--tier1-only", action="store_true",
                    help="print Tier 1 (first-code greedy + best-of-K per "
                         "temperature) and exit; skips Tiers 0 and 2")
    ap.add_argument("--blank-canvas", action="store_true",
                    help="ablation: zero the canvas codes before the head "
                         "(does the head read the canvas?)")
    ap.add_argument("--rollout-len", type=int, default=100)
    ap.add_argument("--ckpt", default="runs/nib/best.pt")
    ap.add_argument("--n-task-views", type=int, default=1,
                    help="must match the checkpoint's head width (pl005=4)")
    args = ap.parse_args()

    import torch

    from src.nib import Nib, load_weights
    from src.nib_data import NibDataset, attach_task_pool

    torch.manual_seed(0)
    ds = NibDataset("data/episodes/*.jsonl", ROOT / "models" / "codec_v1.pt",
                    device="cuda", extra_mined="data/nib_sft/episodes.jsonl",
                    allow_empty_canvas=True)   # diagnostic: prints, never gates
    pool = torch.load(ROOT / "runs" / "nib" / "task_cache_pl001.pt").float()
    attach_task_pool(ds, pool)

    idx = list(range(len(ds)))
    random.Random(42).shuffle(idx)
    n_val = max(2, int(len(ds) * 0.1))
    val_idx = sorted(idx[:n_val])

    model = Nib(n_task_views=args.n_task_views).to("cuda")
    st = torch.load(ROOT / args.ckpt, map_location="cuda")
    load_weights(model, st["model"] if "model" in st else st)
    model.eval()

    t0 = time.time()
    items = [ds[i] for i in val_idx[:args.n]]
    ctx = torch.stack([x[0] for x in items]).to("cuda")
    if args.blank_canvas:
        ctx = blank_ctx(ctx)
        print("ABLATION blank-canvas: ctx codes zeroed", flush=True)
    task = torch.stack([x[2] for x in items]).to("cuda")
    golds = [x[1][:200].tolist() for x in items]
    n_real = [min(200, int(x[4]["n_real_tgt_codes"])) for x in items]

    # ---- Tier 1: first-code best-of-K x temperature (chunked) ----
    firsts = []
    for s0 in range(0, len(items), 8):
        ch = ctx[s0:s0 + 8]
        pad = torch.zeros(ch.shape[0], 1, dtype=torch.long,
                         device="cuda")
        with torch.no_grad():
            logits = model(ch, task[s0:s0 + 8], pad)
        firsts.append(logits[:, 0, :].float().cpu())
    first = torch.cat(firsts)
    greedy = [int(first[k].argmax()) for k in range(len(items))]
    t1 = {"greedy_acc": sum(g == gld[0] for g, gld in
                            zip(greedy, golds)) / len(items)}
    for t in TEMPS:
        hits = 0
        for k in range(len(items)):
            probs = torch.softmax(first[k] / t, dim=-1)
            g = torch.Generator().manual_seed(1000 + k)
            draws = torch.multinomial(probs, K, replacement=True,
                                      generator=g)
            hits += int((draws == golds[k][0]).any())
        t1[f"any_hit_T{t}"] = hits / len(items)
    # Tier 1 is the decision metric (first code under the deployment
    # sampler); print it before the slow tiers so a Tier-1-only run can
    # stop here. Tier 2's 24 sampled rollouts cost ~22 min each.
    print("TIER1 " + json.dumps(t1), flush=True)
    if args.tier1_only:
        return

    # ---- Tier 0: parallel first-window decode (one forward) ----
    # (chunked: a B=64 plain forward at 1816 positions OOMs 12 GB)
    par_acc = []
    for s0 in range(0, len(items), 8):
        ch = ctx[s0:s0 + 8]
        pad800 = torch.zeros(ch.shape[0], 200, dtype=torch.long,
                             device="cuda")
        with torch.no_grad():
            par = model(ch, task[s0:s0 + 8], pad800)
        for k in range(par.shape[0]):
            p = par[k].argmax(-1).tolist()
            par_acc.append(per_code_acc(p, golds[s0 + k],
                                        n_real[s0 + k]))
    # sequential greedy on the same window for the paired comparison
    # (chunked: a growing-decode batch of 64 OOMs a 12 GB card)
    seq_acc = []
    for s0 in range(0, len(items), 8):
        with torch.no_grad():
            seq = model.generate(ctx[s0:s0 + 8], task[s0:s0 + 8],
                                 max_len=200)
        for k in range(seq.shape[0]):
            sq = seq[k].tolist()
            seq_acc.append(per_code_acc(sq, golds[s0 + k], n_real[s0 + k]))

    # ---- Tier 2: sampled rollouts, n=16 candidates ----
    t2 = []
    for k in range(args.n_rollout):
        it = items[k]
        c = it[0].unsqueeze(0).to("cuda")
        tk = it[2].unsqueeze(0).to("cuda")
        n = min(args.rollout_len, n_real[k])
        row = {"episode": val_idx[k], "n": n, "temps": {}}
        for t in ROLLOUT_TEMPS:
            torch.manual_seed(2000 + 13 * k + int(t * 10))
            with torch.no_grad():
                cands = model.sample(c, tk, n=K, temperature=t,
                                     max_len=n)      # (K, n)
            cl = cands.tolist()
            gold_n = golds[k][:n]
            best_fe = best_first_error(cl, gold_n)
            accs = [per_code_acc(cd, gold_n, n) for cd in cl]
            # self-confidence selector (no gold): teacher-forced
            # self-scoring of each candidate
            ti = torch.zeros(K, n, dtype=torch.long, device="cuda")
            ti[:, 1:] = cands[:, :-1]
            with torch.no_grad():
                lg = model(c.repeat(K, 1), tk.repeat(K, 1, 1), ti)
                lp = torch.log_softmax(lg.float(), dim=-1)  # over V
                conf = lp.gather(
                    2, cands.unsqueeze(-1)).squeeze(-1).mean(-1)
            pick = int(conf.argmax())
            row["temps"][f"T{t}"] = {
                "best_first_error": best_fe,
                "any_past_door": best_fe > 2,
                "acc_oracle_best": max(accs),
                "acc_mean": sum(accs) / len(accs),
                "acc_selfconf_pick": accs[pick],
                "conf_pick_index": pick,
            }
        t2.append(row)
        print(f"[tier2 {k + 1}/{args.n_rollout}] "
              f"T0.2 best_fe "
              f"{row['temps']['T0.2']['best_first_error']} "
              f"({time.time() - t0:.0f}s)", flush=True)

    def _agg(temp_key, field):
        v = [r["temps"][temp_key][field] for r in t2]
        return sum(v) / len(v) if v else 0.0

    out = {
        "ckpt": args.ckpt, "n_episodes": len(items),
        "tier1_first_code": t1,
        "tier0_parallel": {
            "par_acc_mean": sum(par_acc) / len(par_acc),
            "seq_acc_mean": sum(seq_acc) / len(seq_acc),
        },
        "tier2_rollouts": {
            "n": len(t2), "k": K, "rollout_len": args.rollout_len,
            "T0.2": {f: _agg("T0.2", f) for f in
                     ["best_first_error", "any_past_door",
                      "acc_oracle_best", "acc_mean",
                      "acc_selfconf_pick"]},
            "T0.6": {f: _agg("T0.6", f) for f in
                     ["best_first_error", "any_past_door",
                      "acc_oracle_best", "acc_mean",
                      "acc_selfconf_pick"]},
        },
        "per_episode_rollouts": t2,
        "seconds": round(time.time() - t0, 1),
    }
    (ROOT / "results" / "decode_sweep.json").write_text(
        json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items()
                      if k != "per_episode_rollouts"}), flush=True)


if __name__ == "__main__":
    main()
