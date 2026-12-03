"""Full-edit rollouts from the NCM head -> text, for the functional judge.

The door metrics (first code / first line, exact) are prior-dominated
(ruling 0b). This produces the thing the functional judge needs: the
head's COMPLETE generated edit as text, decoded through the same codec
the targets were encoded with, cut at the first EOS. Greedy (k=0) or k
sampled candidates at a temperature. Same 160-episode held-out selection
as the Tier-1 sweep; --arena-only keeps episodes whose repo is on disk
(those have F2P tests and venvs).

Output: JSONL {repo, pr, cond, k, text} -> scripts/functional_judge.py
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
EOS = 50256


def codes_to_text(codec, tok, codes: list[int]) -> str:
    """(800,) codes -> 4 windows x 200 -> tokens -> text, cut at first EOS."""
    import torch
    n_win = len(codes) // 200
    idx = torch.tensor([codes[:n_win * 200]], dtype=torch.long,
                       device=next(codec.parameters()).device)
    toks = codec.decode(idx).argmax(-1)[0].tolist()      # n_win*48 tokens
    if EOS in toks:
        toks = toks[:toks.index(EOS)]
    return tok.decode(toks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/nib_pl006/best.pt")
    ap.add_argument("--n-task-views", type=int, default=1)
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--k", type=int, default=0, help="0 = greedy; else K samples")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--arena-only", action="store_true")
    ap.add_argument("--out", default="results/pl006_gens.jsonl")
    ap.add_argument("--selftest", action="store_true",
                    help="decode the GOLD codes of the first batch and print "
                         "similarity to the gold text (decoder sanity)")
    args = ap.parse_args()
    import torch
    from src.nib import Nib, load_weights
    from src.nib_data import NibDataset, attach_task_pool

    ds = NibDataset("data/episodes/*.jsonl", ROOT / "models" / "codec_v1.pt",
                    device="cuda", extra_mined="data/nib_sft/episodes.jsonl",
                    allow_empty_canvas=True)
    attach_task_pool(ds, torch.load(ROOT / "runs" / "nib" / "task_cache_pl001.pt").float())
    idx = list(range(len(ds)))
    random.Random(42).shuffle(idx)
    n_val = max(2, int(len(ds) * 0.1))
    val_idx = sorted(idx[:n_val])[:args.n]
    if args.arena_only:
        on_disk = {p.name for p in (ROOT / "data" / "repos").iterdir()}
        val_idx = [i for i in val_idx if ds.keys[i][0] in on_disk]
    print(f"episodes: {len(val_idx)}", flush=True)

    model = Nib(n_task_views=args.n_task_views).to("cuda")
    st = torch.load(ROOT / args.ckpt, map_location="cuda")
    load_weights(model, st["model"] if "model" in st else st)
    model.eval()

    cond = "greedy" if args.k == 0 else f"T{args.temperature}"
    out_path = ROOT / args.out
    n_written, t0 = 0, time.time()
    with open(out_path, "w") as f:
        for s0 in range(0, len(val_idx), args.batch):
            ix = val_idx[s0:s0 + args.batch]
            items = [ds[i] for i in ix]
            ctx = torch.stack([x[0] for x in items]).to("cuda")
            task = torch.stack([x[2] for x in items]).to("cuda")
            with torch.no_grad():
                if args.k == 0:
                    codes = model.generate(ctx, task, max_len=800)      # (B,800)
                    cands = [codes]
                else:
                    torch.manual_seed(3000 + s0)
                    codes = model.sample(ctx, task, n=args.k,
                                         temperature=args.temperature,
                                         max_len=800)                # (B*k,800)
                    cands = [codes[b * args.k:(b + 1) * args.k]
                             for b in range(len(ix))]
            for b, i in enumerate(ix):
                repo, pr = ds.keys[i]
                if args.selftest and s0 == 0:
                    # harness self-check: the GOLD codes through this same
                    # decoder must give back the gold text. If not, the
                    # decoder is wrong, not the head.
                    import difflib
                    back = codes_to_text(ds.model, ds.tok, items[b][1][:800].tolist())
                    gold = ds.splits[i][1]
                    print(f"  SELFTEST {repo}#{pr}: gold-decode similarity "
                          f"{difflib.SequenceMatcher(None, back, gold).ratio():.3f} "
                          f"| back[:60]={back[:60]!r}", flush=True)
                for k, row in enumerate(cands[b].tolist()):
                    text = codes_to_text(ds.model, ds.tok, row)
                    f.write(json.dumps({"repo": repo, "pr": pr, "cond": cond,
                                        "k": k, "text": text}) + "\n")
                    n_written += 1
            print(f"  {s0 + len(ix)}/{len(val_idx)} episodes "
                  f"({time.time() - t0:.0f}s)", flush=True)
    print(f"ROLLOUTS_DONE written {n_written} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
