"""F19 launch gate: walk EVERY model input before a long training run.

Prints a measured table; exits nonzero if any REQUIRED row fails. Born from
F17 (unshifted gold), F19 (task pool dropped), and the stale-cache near-miss
(1053-entry pool vs 2178-episode dataset). A long run may not start until
every row is green. Run with the SAME args as the planned trainer.

Usage:
  uv run python scripts/preflight_g1c.py [--tag leg3] [--device cuda]
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEFAULT_OUT = ROOT / "runs" / "nib"

CHECKS: list[tuple] = []          # (name, ok, detail, required)


def check(name, ok, detail="", required=True):
    CHECKS.append((name, bool(ok), detail, required))
    print(f"[{'OK ' if ok else 'FAIL'}] {name:28s} {detail}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="leg3")
    ap.add_argument("--episodes", default="data/episodes/*.jsonl")
    ap.add_argument("--mined", default="data/nib_sft/episodes.jsonl")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    from src.nib import shift_right
    from src.nib_data import NibDataset, attach_task_pool, assert_disjoint

    t0 = time.time()
    ds = NibDataset(episodes_glob=args.episodes,
                    codec_ckpt=ROOT / "models" / "codec_v1.pt",
                    device="cpu", extra_mined=args.mined)
    n = len(ds)
    check("dataset episodes", n > 0, f"n={n}")

    cache = DEFAULT_OUT / f"task_cache_{args.tag}.pt"
    if cache.exists():
        pool = cache and __import__("torch").load(
            cache, map_location="cpu").float()
        try:
            attach_task_pool(ds, pool)
            check("task pool attached (F19)", True,
                  f"{tuple(pool.shape)} mean|l|={pool.abs().mean():.3f}")
        except ValueError as e:
            check("task pool attached (F19)", False, str(e))
            pool = None
    else:
        pool = None
        # Absent cache is NOT a launch blocker: g1c_nib_train builds it fresh
        # from the CURRENT dataset at launch (g1c_nib_train.py:88-91) and
        # attach_task_pool enforces the same F19 guards at runtime (length
        # mismatch + all-zero crash). A cache that EXISTS and mismatches
        # still hard-fails above — that is the stale-cache gate.
        check("task cache exists", False,
              f"{cache.name} absent — trainer builds fresh at launch "
              f"(F19 attach guards at runtime)", required=False)

    # sample real items — measured magnitudes, not assumptions
    idx = list(range(n))
    random.Random(42).shuffle(idx)
    n_val = max(2, int(n * args.val_frac))
    val_idx, train_idx = idx[:n_val], idx[n_val:]
    try:
        assert_disjoint([ds.keys[i] for i in train_idx],
                        [ds.keys[i] for i in val_idx])
        check("split disjoint (leak law)", True,
              f"train={len(train_idx)} val={len(val_idx)}")
    except AssertionError as e:
        check("split disjoint (leak law)", False, str(e)[:80])

    ctx, tgt, task, mask, meta = ds[train_idx[0]]
    n_distinct = len(set(ctx.tolist()))
    check("ctx codes sane", 100 < n_distinct <= 4096,
          f"distinct={n_distinct} max={int(ctx.max())} "
          f"(windows EOS-packed by design)")
    if pool is not None:
        check("task tensor DELIVERED", task.abs().max() > 0,
              f"abs-max={task.abs().max():.2f} (F19: was 0.0)")
    # gold-length distribution (sampled): are stop-padded episodes present?
    import statistics
    lens = []
    for i in train_idx[:60]:
        _c, _t, _tk, m, _mt = ds[i]
        lens.append(int(m.sum()))
    full = sum(1 for L in lens if L == 800)
    check("gold lengths (F20 info)", True,
          f"n={len(lens)} median={statistics.median(lens):.0f} "
          f"full-window={full}/{len(lens)} (by design: stop=EOS-filler "
          f"codes, decode_exact is p^800 — see F20)", required=False)
    check("gold code range", 0 <= int(tgt[mask].max()) < 4096,
          f"max code={int(tgt[mask].max())}")

    # F17 contract live-fire: shift does the shift
    fixture = [[5, 6, 7, 8]]
    want = [[0, 5, 6, 7]]
    import torch
    got = shift_right(torch.tensor(fixture)).tolist()
    check("shift contract (F17)", got == want, f"got={got}")

    # source guards: the fixes must be IN the trainer on disk
    src = (ROOT / "scripts" / "g1c_nib_train.py").read_text()
    check("trainer shift_right x3", src.count("shift_right") >= 3,
          f"count={src.count('shift_right')}")
    check("trainer attaches pool", "attach_task_pool" in src, "F19 fix on disk")

    # val distribution: mined vs dev mix
    mined_keys = set()
    with open(args.mined) as mf:
        for line in mf:
            d = json.loads(line)
            mined_keys.add((d.get("repo"), d.get("pr_number", d.get("pr"))))
    mined_val = sum(1 for i in val_idx if ds.keys[i] in mined_keys)
    check("val mix sanity", True,
          f"mined-in-val={mined_val}/{len(val_idx)}")

    # MLflow db reachable
    db = ROOT / "runs" / "mlflow.db"
    check("mlflow db present", db.exists(), f"{db.name}")

    fails = [c for c in CHECKS if not c[1] and c[3]]
    print(f"\n{len(CHECKS) - len(fails)}/{len(CHECKS)} green "
          f"({time.time() - t0:.0f}s); {'CLEARED FOR LAUNCH' if not fails else 'BLOCKED'}",
          flush=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
