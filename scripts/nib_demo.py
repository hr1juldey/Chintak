"""Morning demo: the trained nib FREELY generates edits on held-out episodes.

For each val episode (never seen in training): the task text, the human's gold
edit, and the nib's own edit decoded through the frozen codec — side by side.
--gym N additionally splices the PREDICTED edit into the real repo and runs the
project's own tests (the referee), on the honest subset (gold answer key works).

Laws honored:
- split replicated EXACTLY from g1c_nib_train.py (Random(42), val_frac 0.1)
- decode reuses the codec's trained decode + the dataset's own window layout
  (4 windows x 200 codes); pad-code-0 windows = model self-stop (F16 law: no
  hand-rolled window math)
- gym path identical to codec_retention.full (prepare_workspace + _pytest)
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))
EOS_JUNK = re.compile(r"(<\|endoftext\|>|\x1a)+")


def pred_codes_to_text(model, tok, codes: torch.Tensor) -> tuple[str, int]:
    """codes (800,) -> (text, n_windows_used). All-zero window = self-stop."""
    w = codes.view(4, 200)
    last = -1
    for j in range(4):
        if int(w[j].abs().sum()) > 0:
            last = j
    if last < 0:
        return "", 0
    with torch.no_grad():
        toks = torch.argmax(model.decode(w[: last + 1]), dim=-1)  # (n,48)
    pieces = []
    for j in range(last + 1):
        t = tok.decode(toks[j].tolist())
        t = EOS_JUNK.sub("", t)
        pieces.append(t)
    return "".join(pieces).strip(), last + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", default="data/episodes/*.jsonl")
    ap.add_argument("--nib-ckpt", default="runs/nib/best.pt")
    ap.add_argument("--task-cache", default="runs/nib/task_cache_leg1.pt")
    ap.add_argument("--out", default="runs/nib/demo_val.jsonl")
    ap.add_argument("--report", default="runs/nib/demo_morning.md")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--gym", type=int, default=0,
                    help="also run the referee on the first N episodes")
    args = ap.parse_args()

    from src.nib import Nib
    from src.nib_data import NibDataset

    ds = NibDataset(episodes_glob=args.episodes,
                    codec_ckpt=ROOT / "models" / "codec_v1.pt",
                    device=args.device)
    pool = torch.load(args.task_cache, map_location="cpu").float()

    idx = list(range(len(ds)))
    random.Random(42).shuffle(idx)
    n_val = max(2, int(len(ds) * 0.1))
    val_idx = idx[:n_val]

    nib = Nib().to(args.device)
    nib.load_state_dict(torch.load(args.nib_ckpt, map_location=args.device))
    nib.eval()

    recs = []
    todo = val_idx[: args.limit]
    for b0 in range(0, len(todo), args.batch):
        batch = todo[b0: b0 + args.batch]
        items = [ds[i] for i in batch]
        ctx = torch.stack([it[0] for it in items]).to(args.device)
        task = torch.stack([it[2] for it in items]).to(args.device)
        print(f"generate {b0 + len(batch)}/{len(todo)}", flush=True)
        with torch.no_grad():
            pred = nib.generate(ctx, task)                      # (B,800)
        for k, it in enumerate(items):
            _ctx, tgt, _task, mask, meta = it
            key = ds.keys[batch[k]]
            ep = ds.eps[key]
            codes_exact = int(
                (pred[k, : int(mask.sum())] ==
                 tgt[: int(mask.sum())].to(args.device)).all())
            text, nw = pred_codes_to_text(
                ds.model, ds.tok, pred[k].cpu())
            gold = meta["gold_text"]
            import difflib
            sim = difflib.SequenceMatcher(None, gold, text).ratio()
            recs.append({
                "repo": key[0], "pr": key[1],
                "task": (ep.task_text or "")[:300],
                "gold": gold, "pred": text,
                "codes_exact": codes_exact, "n_windows_used": nw,
                "text_exact": int(text == gold), "similarity": round(sim, 3),
            })

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")

    if args.gym:
        from scripts.bench_base import prepare_workspace
        from scripts.codec_retention import _pytest, WORKROOT
        for r in recs[: args.gym]:
            rec = json.loads((ROOT / "runs" / "overnight" / "audit" /
                              f"{r['repo']}_{r['pr']}.json").read_text())
            gold_ok = rec.get("gold_f2p", {}).get("exit") == 0 \
                if isinstance(rec.get("gold_f2p"), dict) else False
            venv = Path(rec.get("venv") or "")
            ep = ds.eps[(r["repo"], r["pr"])]
            if not gold_ok:
                r["gym"] = "skipped-stale-answerkey"
                continue
            wd = WORKROOT / f"demo_{r['repo']}_{r['pr']}"
            from src import arena
            try:
                arena.cleanup(ROOT / "data" / "repos" / r["repo"], wd)
            except Exception:
                pass
            p = prepare_workspace(ep, r["pred"], wd,
                                  venv if venv.exists() else None)
            if p is None:
                r["gym"] = "prep-failed"
                continue
            targets = ep.f2p_nodes or ep.f2p_files
            res = _pytest(venv, wd, targets) if venv else {"exit": -1}
            r["gym"] = "PASS" if res["exit"] == 0 else "FAIL"
            print(f"gym {r['repo']}#{r['pr']}: {r['gym']}", flush=True)
            try:
                arena.cleanup(ROOT / "data" / "repos" / r["repo"], wd)
            except Exception:
                pass
        with open(args.out, "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")

    # ---- markdown report ----
    n_exact = sum(r["codes_exact"] for r in recs)
    n_text = sum(r["text_exact"] for r in recs)
    lines = [
        "# Nib morning demo — freely generated edits on unseen episodes",
        "",
        f"{len(recs)} held-out episodes (never trained on). "
        f"Codes exact: **{n_exact}/{len(recs)}**, text byte-exact: "
        f"**{n_text}/{len(recs)}**.",
        "",
    ]
    for r in recs:
        lines += [f"## {r['repo']} #{r['pr']}",
                  f"**Task:** {r['task'][:200] or '(no task text)'}",
                  ]
        lines += ["", "**Human's edit (gold):**", "```python",
                  r["gold"][:1500], "```", ""]
        lines += ["**Nib's edit (generated, greedy):**", "```python",
                  r["pred"][:1500] or "(empty)", "```", "",
                  f"codes_exact={r['codes_exact']} "
                  f"text_exact={r['text_exact']} sim={r['similarity']}"
                  f" windows={r['n_windows_used']}"
                  + (f" gym={r['gym']}" if "gym" in r else ""), ""]
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text("\n".join(lines))
    print(f"REPORT {args.report}")
    print(f"codes_exact {n_exact}/{len(recs)}  text_exact {n_text}/{len(recs)}")


if __name__ == "__main__":
    main()
