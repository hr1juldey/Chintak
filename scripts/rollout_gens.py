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


def codes_to_text(codec, tok, codes: list[int]):
    """(800,) codes -> n windows x 200 -> 48 tokens each -> text, reassembled
    under the windowing law the TARGETS were built with (codec_retention
    ._windows, F16): non-overlapping 48-token windows; a final leftover
    r>0 backs the last window up to the final 48 tokens, so its first
    48-r tokens duplicate the previous window's tail. Decoding windows
    whole duplicates that chunk (gold-decode similarity 0.40-0.64, 10:20).

    END OF THE MIDDLE: the codec never decodes EOS (p(EOS) ~1e-4 on pad
    positions). Where the target had EOS padding it emits INVENTED code,
    and its argmax confidence collapses: real positions median 1.00 (p05
    0.96), pad positions median 0.05 (p95 0.33). Rule D = first position
    with confidence < 0.3 and at most one confident position in the next
    five: exact length on 52/58 real short golds, misses are 1-3 tokens
    LATE (never truncates real code), 0 false cuts on 315 full windows.
    tok=None -> token ids (tests)."""
    import torch
    n_win = len(codes) // 200
    if n_win == 0:
        return [] if tok is None else ""
    idx = torch.tensor([codes[i * 200:(i + 1) * 200] for i in range(n_win)],
                       dtype=torch.long, device=next(codec.parameters()).device)
    logits = codec.decode(idx)                                  # (n_win,48,V) or (1,n_win*48,V)
    logits = logits.reshape(n_win, 48, -1)
    toks = logits.argmax(-1).tolist()
    conf = logits.float().softmax(-1).max(-1).values.tolist()
    out: list[int] = []
    for j, w in enumerate(toks):
        c = conf[j]
        if EOS in w:
            out.extend(w[:w.index(EOS)])
            break
        cut = next((t for t in range(48)
                    if c[t] < 0.3 and sum(1 for u in c[t + 1:t + 6] if u > 0.5) <= 1), 48)
        if cut == 0:
            break                                   # empty / filler window
        w = w[:cut]
        o = 0
        if j > 0 and out:
            # backed-up final window: largest overlap c in [4, 47] with
            # <=10% token mismatches (codec decode is slightly lossy)
            for ov in range(min(47, len(w) - 1, len(out)), 3, -1):
                mism = sum(1 for a, b in zip(w[:ov], out[-ov:]) if a != b)
                if mism <= max(1, ov // 10):
                    o = ov
                    break
        out.extend(w[o:])
        if cut < 48:
            break
    return out if tok is None else tok.decode(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/nib_pl006/best.pt")
    ap.add_argument("--n-task-views", type=int, default=1)
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--k", type=int, default=0, help="0 = greedy; else K samples")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--arena-only", action="store_true")
    ap.add_argument("--judgeable", default="",
                    help="gold-control JSON; keep only episodes whose gold "
                         "PASSES the functional judge (the honest denominator)")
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
    if args.judgeable:
        cal = json.loads((ROOT / args.judgeable).read_text())
        ok = {(r["repo"], r["pr"]) for r in cal["results"] if r.get("f2p_pass")}
        val_idx = [i for i in val_idx if ds.keys[i] in ok]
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
                    cands = [codes[b:b + 1] for b in range(len(ix))]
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
