"""Codec diagnostics part 2: contamination detail + per-level codebook
utilization (encode() returns flat [B, 200]; level offsets are cumulative
sums of [4,6,10,14,20,26,32,40,48]).
Writes results/codec_diag2.json and a contamination filter file for the
eval path: data/codecorpus/eval_contaminated.json (list of 48-int windows).
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reference" / "ncm"))

from scripts.codec_probe import build_model, eval_windows  # noqa: E402
from transformers import GPT2TokenizerFast  # noqa: E402

WINDOWS = ROOT / "data" / "codecorpus" / "windows_final.npy"
OUT = ROOT / "results" / "codec_diag2.json"
FILTER = ROOT / "data" / "codecorpus" / "eval_contaminated.json"
LEVELS = [4, 6, 10, 14, 20, 26, 32, 40, 48]
OFFS = np.cumsum([0] + LEVELS)  # [0,4,10,20,34,54,80,112,152,200]

import argparse  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cuda",
                help="cpu keeps the live training run untouched")
ap.add_argument("--ckpt", default=str(ROOT / "runs" / "codec" / "best.pt"))
ap.add_argument("--out", default=str(OUT))
ap.add_argument("--skip-contam", action="store_true",
                help="skip the slow np.unique contamination pass (filter "
                     "already exists and is applied by eval_windows)")
ARGS = ap.parse_args()
DEV = ARGS.device
OUT = Path(ARGS.out)


@torch.no_grad()
def codes(model, arr, bs=256):
    model.eval()
    out = []
    for i in range(0, len(arr), bs):
        x = torch.tensor(np.ascontiguousarray(arr[i:i + bs]), dtype=torch.long,
                         device=DEV)
        out.append(model.encode(x).cpu().numpy())
    return np.concatenate(out)


def main():
    model = build_model("60m", 3).to(DEV)
    model.load_state_dict(torch.load(ARGS.ckpt, map_location=DEV))
    model.eval()
    tok = GPT2TokenizerFast.from_pretrained("gpt2")

    print("eval windows...", flush=True)
    repo_w = eval_windows(500)
    rng = np.random.default_rng(11)
    corpus = np.load(WINDOWS, mmap_mode="r")
    stack_w = np.ascontiguousarray(corpus[rng.integers(0, len(corpus),
                                                size=2000)])

    res = {}
    if ARGS.skip_contam:
        print("skipping contamination pass (--skip-contam)", flush=True)
    else:
        print("contamination detail (np.unique over 41.67M rows)...", flush=True)
        arr = np.ascontiguousarray(corpus[:])
        rows = arr.view(np.dtype((np.void, arr.shape[1] * arr.itemsize)))
        uniq = np.unique(rows)
        ev = np.ascontiguousarray(np.array(repo_w, dtype=arr.dtype))
        evrows = ev.view(np.dtype((np.void, ev.shape[1] * ev.itemsize)))
        pos = np.searchsorted(uniq, evrows)
        pos = np.minimum(pos, len(uniq) - 1)
        hit_mask = uniq[pos] == evrows
        contam_idx = np.nonzero(hit_mask)[0].tolist()
        contam_windows = [repo_w[i].tolist() for i in contam_idx]
        FILTER.parent.mkdir(parents=True, exist_ok=True)
        FILTER.write_text(json.dumps(contam_windows))
        res.update({"n_contaminated": len(contam_idx),
                    "contam_preview": [tok.decode(repo_w[i])[:60]
                                       for i in contam_idx[:9]]})
        del rows, uniq, arr

    print("per-level utilization...", flush=True)
    for tag, w in [("repo500", repo_w), ("stack2000", stack_w)]:
        c = codes(model, w)
        res[f"util_{tag}"] = {}
        for lv in range(9):
            seg = c[:, OFFS[lv]:OFFS[lv + 1]].ravel()
            res[f"util_{tag}"][f"level{lv}"] = {
                "len": int(LEVELS[lv]),
                "unique": int(len(np.unique(seg))),
                "util": round(len(np.unique(seg)) / 4096, 3)}

    OUT.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
