"""Decode-the-rollout probe (owner interpretability directive, 2026-12-01):

"We won't know what is happening inside it without decoding the text."

Takes the earliest-dying and longest-surviving episodes from the
divergence ledger (results/rollout_diag.json), free-decodes them,
decodes BOTH the prediction and the gold through the codec, and writes
them side by side so a human can SEE what the NCM head actually writes
when it dies at code 0 vs when it survives.

Usage:
  uv run python scripts/diagnose_text_examples.py [--n-deaths 6] [--n-surv 2]
Output: results/rollout_text_examples.md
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


def pick_episodes(ledger, n_deaths: int, n_surv: int):
    """earliest-death + longest-survival episodes from the ledger,
    deduplicated, deaths first. Pure function over dicts - no GPU."""
    with_fe = [e for e in ledger if e.get("first_error") is not None]
    alive = [e for e in ledger if e.get("first_error") is None]
    deaths = sorted(with_fe, key=lambda e: e["first_error"])[:n_deaths]
    chosen = {e["episode"] for e in deaths}
    survivors = [e for e in sorted(with_fe,
                                   key=lambda e: -e["first_error"])
                 if e["episode"] not in chosen][:n_surv]
    chosen |= {e["episode"] for e in survivors}
    rest = [e for e in alive if e["episode"] not in chosen]
    return deaths + survivors + rest[: max(0, n_surv - len(survivors))]


def codes_to_text(model, tok, codes: list[int]) -> str:
    """codes (n_windows*200 flat) -> text via codec decode + detokenize.
    Mirrors scripts/codec_probe.py's proven decode path."""
    n_windows = len(codes) // 200
    dev = next(model.parameters()).device
    idx = torch.tensor(codes[: n_windows * 200],
                       dtype=torch.long).view(n_windows, 200).to(dev)
    with torch.no_grad():
        logits = model.decode(idx)
    pred = torch.argmax(logits, dim=-1)          # (n_windows, 48)
    return tok.decode(pred.reshape(-1).tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-deaths", type=int, default=6)
    ap.add_argument("--n-surv", type=int, default=2)
    ap.add_argument("--ckpt", default="runs/nib/best.pt")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from src.nib import Nib
    from src.nib_data import NibDataset, attach_task_pool

    ds = NibDataset("data/episodes/*.jsonl", ROOT / "models" / "codec_v1.pt",
                    device="cuda", extra_mined="data/nib_sft/episodes.jsonl")
    cache = ROOT / "runs" / "nib" / "task_cache_pl001.pt"
    attach_task_pool(ds, torch.load(cache).float())

    ledger = []
    diag = ROOT / "results" / "rollout_diag.json"
    if diag.exists():
        ledger = json.loads(diag.read_text())["ledger"]
    else:
        idx = list(range(len(ds)))
        random.Random(42).shuffle(idx)
        n_val = max(2, int(len(ds) * 0.1))
        ledger = [{"episode": i, "first_error": None}
                  for i in sorted(idx[:n_val])[:args.n_deaths]]
    picks = pick_episodes(ledger, args.n_deaths, args.n_surv)
    if not picks:
        picks = ledger[: args.n_deaths]

    model = Nib().to("cuda")
    st = torch.load(ROOT / args.ckpt, map_location="cuda")
    model.load_state_dict(st["model"] if "model" in st else st)
    model.eval()
    tok = AutoTokenizer.from_pretrained("gpt2")

    out = ["# Rollout text examples (what the NCM head actually writes)",
           "", f"Checkpoint: {args.ckpt}",
           f"Episodes: {len(picks)} (earliest deaths + longest survivors)",
           "Prediction decoded through the codec, side by side with the",
           "codec-gold. first_error marks the first wrong code position.", ""]
    for e in picks:
        i = e["episode"]
        ctx, tgt, task, mask, _meta = ds[i]
        n = int(mask.sum())
        with torch.no_grad():
            pred = model.generate(ctx.unsqueeze(0).to("cuda"),
                                  task.unsqueeze(0).to("cuda"))
        p_codes = pred[0][:n].tolist()
        g_codes = tgt[:n].tolist()
        p_text = codes_to_text(ds.model, tok, p_codes)
        g_text = codes_to_text(ds.model, tok, g_codes)
        fe = e.get("first_error")
        out += [f"## Episode {i}  (n_codes {n}, "
                f"first_error {fe}, survival {e.get('survival_frac')})",
                "", "### GOLD (codec-decoded):", "```",
                g_text[:2000], "```", "",
                "### NCM HEAD WROTE (codec-decoded):", "```",
                p_text[:2000], "```", ""]
        print(f"episode {i}: fe={fe} n={n}", flush=True)

    (ROOT / "results" / "rollout_text_examples.md").write_text("\n".join(out))
    print("wrote results/rollout_text_examples.md", flush=True)


if __name__ == "__main__":
    main()
