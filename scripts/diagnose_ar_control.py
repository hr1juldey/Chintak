"""AR control arm (DECISION_TREES_PL003, arm 3; owner ruling: the AR
head is a LAB INSTRUMENT, zero production roles).

The question the oracle left open: the NCM head cannot read its
conditioning at the opening - but is that because the latents/task
are unusable, or because THIS head cannot use them? The control: the
frozen trunk's own native FIM generation (its pretrained strength,
13T tokens of code) on the SAME 64 ledger episodes, predicted middle
encoded through the SAME codec, scored by the SAME per-code referee
on content positions.

Read of the result:
- trunk FIM scores high (>= 40% content per-code in FREE generation):
  the body is capable, the codec is fine, the wall is the NCM head.
  Rung-2 graft gains priority; pl003 remains the rung-1 fix.
- trunk FIM also dies (< 15%): the task/codec is the wall; re-examine
  episode design before any rung-2 investment.

Usage: uv run python scripts/diagnose_ar_control.py [--n 64]
Output: results/ar_control_diag.json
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

from scripts.diagnose_decode_sweep import per_code_acc  # noqa: E402
from scripts.diagnose_rollout import first_error_pos    # noqa: E402


def norm_text(s: str) -> str:
    """Whitespace-normalized text for exact-match scoring."""
    return re.sub(r"\s+", " ", s.strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--max-new", type=int, default=512)
    args = ap.parse_args()

    import torch

    from src.nib_data import (NibDataset, _encode, attach_task_pool)
    from src.writer import generate_middle, load_writer

    ds = NibDataset("data/episodes/*.jsonl", ROOT / "models" / "codec_v1.pt",
                    device="cuda", extra_mined="data/nib_sft/episodes.jsonl")
    pool = torch.load(ROOT / "runs" / "nib" / "task_cache_pl001.pt").float()
    attach_task_pool(ds, pool)
    idx = list(range(len(ds)))
    random.Random(42).shuffle(idx)
    n_val = max(2, int(len(ds) * 0.1))
    val_idx = sorted(idx[:n_val])[:args.n]

    wr, tok_w = load_writer()           # trunk on cuda, bf16, frozen

    t0 = time.time()
    rows = []
    for k, i in enumerate(val_idx):
        prefix, gold, suffix = ds.splits[i]
        _ctx, tgt, _task, _mask, meta = ds[i]
        n_real = min(800, int(meta["n_real_tgt_codes"]))
        max_new = min(args.max_new, len(tok_w.encode(gold)) + 32)
        pred_text = generate_middle(wr, tok_w, prefix, suffix,
                                    max_new_tokens=max_new)
        with torch.no_grad():
            pred_codes = _encode(ds.model, ds.tok, pred_text,
                                 ds.n_tgt)[:len(tgt)].tolist()
        # compare on min(n_real, pred length) content positions
        n_cmp = min(n_real, len(pred_codes))
        acc = per_code_acc(pred_codes, tgt.tolist(), n_cmp)
        fe = first_error_pos(pred_codes, tgt.tolist()[:n_cmp]) \
            if n_cmp else 0
        rows.append({
            "episode": i, "n_real": n_real, "n_cmp": n_cmp,
            "acc_content": acc, "first_error": fe,
            "text_exact": norm_text(pred_text) == norm_text(gold),
        })
        if (k + 1) % 8 == 0:
            print(f"[{k + 1}/{args.n}] acc {acc:.3f} "
                  f"({time.time() - t0:.0f}s)", flush=True)

    accs = [r["acc_content"] for r in rows]
    out = {
        "n": len(rows),
        "acc_content_mean": sum(accs) / len(accs),
        "acc_content_median": sorted(accs)[len(accs) // 2],
        "first_error_median": sorted(
            r["first_error"] for r in rows)[len(rows) // 2],
        "dies_at_pos0": sum(1 for r in rows if r["first_error"] == 0),
        "text_exact": sum(r["text_exact"] for r in rows) / len(rows),
        "rows": rows,
        "seconds": round(time.time() - t0, 1),
    }
    (ROOT / "results" / "ar_control_diag.json").write_text(
        json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items()
                      if k != "rows"}), flush=True)


if __name__ == "__main__":
    main()
