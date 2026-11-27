"""Codec diagnostics on the leg-1 checkpoint (best.pt), per external review.

Answers, with numbers:
  1. dtype: were we training fp32 or bf16? (docs said bf16 — verify)
  2. in-distribution vs domain-shift: window/token-exact on held-out STACK
     windows (the training distribution) vs our 9-repo windows (the target).
  3. contamination: are the 500 repo eval windows literally inside the 41.67M
     training rows? (exact uint32-row membership)
  4. error anatomy: mismatch tokens bucketed by corpus token-frequency decile
     and by position; window-exact SE at n.
  5. codebook health: unique codes used per level / 4096 (utilization).
"""
from __future__ import annotations
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reference" / "ncm"))

from models.vqvae import VQVAE  # noqa: E402
from scripts.codec_probe import build_model, eval_windows  # noqa: E402

WINDOWS = ROOT / "data" / "codecorpus" / "windows_final.npy"
OUT = ROOT / "results" / "codec_diag.json"
DEV = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def batch_eval(model, arr, bs=256):
    model.eval()
    exact = tok_c = tok_t = 0
    mism_tokens = Counter()
    mism_pos = Counter()
    n = len(arr)
    for i in range(0, n, bs):
        x = torch.tensor(np.ascontiguousarray(arr[i:i + bs]), dtype=torch.long,
                         device=DEV)
        idx = model.encode(x)
        pred = torch.argmax(model.decode(idx), dim=-1)
        eq = pred == x
        exact += int(eq.all(dim=-1).sum())
        tok_c += int(eq.sum())
        tok_t += x.numel()
        bad = (~eq)
        for j in range(x.shape[0]):
            rows = bad[j].nonzero(as_tuple=True)[0]
            for p in rows.tolist():
                mism_tokens[int(x[j, p])] += 1
                mism_pos[p // 4] += 1  # bucket positions in 12 x 4-token bins
    return {"window_exact": exact / n, "token_exact": tok_c / tok_t,
            "mism_tokens": mism_tokens, "mism_pos": mism_pos}


@torch.no_grad()
def utilization(model, arr, bs=256):
    """Per-level unique-code counts over arr; encode() return introspected."""
    model.eval()
    idx = model.encode(torch.tensor(np.ascontiguousarray(arr[:bs]),
                                    dtype=torch.long, device=DEV))
    if isinstance(idx, (list, tuple)):
        n_levels = len(idx)
        counters = [set() for _ in range(n_levels)]
        for i in range(0, len(arr), bs):
            x = torch.tensor(np.ascontiguousarray(arr[i:i + bs]),
                             dtype=torch.long, device=DEV)
            codes = model.encode(x)
            for lv in range(n_levels):
                c = codes[lv].detach().cpu().numpy().ravel()
                counters[lv].update(c.tolist())
        return {f"level{lv}_unique": len(counters[lv])
                for lv in range(n_levels)}
    return {"encode_returns": str(type(idx)), "shape": list(idx.shape)}


def save(res):
    OUT.write_text(json.dumps(res, indent=2))


def main():
    print("loading model...", flush=True)
    model = build_model("60m", 3).to(DEV)
    sd = torch.load(ROOT / "runs" / "codec" / "best.pt", map_location=DEV)
    model.load_state_dict(sd)
    model.eval()
    p0 = next(model.parameters())
    res = {"param_dtype": str(p0.dtype)}
    save(res)

    print("eval sets...", flush=True)
    repo_w = eval_windows(500)
    rng = np.random.default_rng(11)
    corpus = np.load(WINDOWS, mmap_mode="r")
    stack_idx = rng.integers(0, len(corpus), size=5000)
    stack_w = np.ascontiguousarray(corpus[stack_idx])

    r_repo = batch_eval(model, repo_w)
    r_stack = batch_eval(model, stack_w)
    res["repo_500"] = {k: round(v, 4) for k, v in r_repo.items()
                       if isinstance(v, float)}
    res["repo_500"]["se_pp"] = round(100 * (r_repo["window_exact"] *
                             (1 - r_repo["window_exact"]) / 500) ** 0.5, 2)
    res["stack_5000"] = {k: round(v, 4) for k, v in r_stack.items()
                         if isinstance(v, float)}
    res["stack_5000"]["se_pp"] = round(100 * (r_stack["window_exact"] *
                               (1 - r_stack["window_exact"]) / 5000) ** 0.5, 2)
    save(res)

    print("contamination membership (exact rows)...", flush=True)
    arr = np.ascontiguousarray(corpus[:])
    rows = arr.view(np.dtype((np.void, arr.shape[1] * arr.itemsize)))
    uniq = np.unique(rows)
    ev = np.ascontiguousarray(np.array(repo_w, dtype=arr.dtype))
    evrows = ev.view(np.dtype((np.void, ev.shape[1] * ev.itemsize)))
    pos = np.searchsorted(uniq, evrows)
    hits = int((pos < len(uniq)).sum() and
               (uniq[np.minimum(pos, len(uniq) - 1)] == evrows).sum())
    res["eval_rows_in_corpus"] = hits
    res["corpus_unique_rows"] = int(len(uniq))
    save(res)
    del rows, uniq, arr

    print("token-frequency buckets...", flush=True)
    fr_rng = np.random.default_rng(12)
    sample = np.ascontiguousarray(corpus[fr_rng.integers(0, len(corpus),
                                                        size=2_000_000)])
    freq = np.bincount(sample.ravel(), minlength=50304).astype(np.float64)
    freq /= freq.sum()
    def bucket(tok_id):
        f = freq[tok_id]
        if f == 0: return "0-unseen"
        if f < 1e-6: return "1-<1e-6"
        if f < 1e-5: return "2-<1e-5"
        if f < 1e-4: return "3-<1e-4"
        if f < 1e-3: return "4-<1e-3"
        return "5->=1e-3"
    res["repo_mismatch_by_freq"] = {b: 0 for b in
             ["0-unseen", "1-<1e-6", "2-<1e-5", "3-<1e-4", "4-<1e-3", "5->=1e-3"]}
    for t, c in r_repo["mism_tokens"].items():
        res["repo_mismatch_by_freq"][bucket(t)] += c
    res["repo_mismatch_by_posbin"] = {str(k): v for k, v in
                                      sorted(r_repo["mism_pos"].items())}
    save(res)

    print("codebook utilization...", flush=True)
    try:
        res["util_repo500"] = utilization(model, repo_w)
    except Exception as e:
        res["util_error"] = repr(e)

    OUT.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
