"""G1b probe — fresh code-codec dual-size probe on The Stack Python sample.

Trains the NCM VQVAE architecture from scratch on our sampled public-Python
windows at TWO sizes (60M = paper recipe n_layers=6, 120M = doubled n_layers=12
— the user's capacity hunch as a pre-registered arm), same data, same batches,
same seed. 1k updates each, then evaluates on HELD-OUT windows from OUR OWN
repos (the dialect the nib will write in).

Gate (probe-level): window-exact >= 0.30 at 1k updates AND rising, ast.parse
>= 0.60, both arms compared head-to-head. Full run inherits the winner.

Usage: uv run python scripts/codec_probe.py [--updates 1000]
"""
from __future__ import annotations
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reference" / "ncm"))

from models.vqvae import VQVAE  # noqa: E402

WINDOWS = ROOT / "data" / "codecorpus" / "windows_final.npy"
OUTDIR = ROOT / "results"
VOCAB = 50304
CTX = 48
LR = 1e-3


def eval_windows(n: int = 500, seed: int = 11) -> np.ndarray:
    """Held-out eval windows from OUR repos — the dialect we will write in."""
    rng = random.Random(seed)
    files = [f for f in (ROOT / "data" / "repos").rglob("*.py")
             if "/.venv" not in str(f) and f.stat().st_size < 200_000]
    rng.shuffle(files)
    from transformers import GPT2TokenizerFast
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    out = []
    for f in files:
        try:
            ids = tok(f.read_text(errors="ignore"), add_special_tokens=False)["input_ids"]
        except Exception:
            continue
        for k in range(0, len(ids) - CTX + 1, CTX):
            out.append(ids[k: k + CTX])
        if len(out) >= n * 3:
            break
    rng.shuffle(out)
    return np.asarray(out[:n], dtype=np.int64)


def build_model(n_layers: int, seed: int) -> VQVAE:
    torch.manual_seed(seed)
    vq_cfg = OmegaConf.create({
        "clss": "multiscale_residual_vector_quantizer",
        "decay": 0.99, "epsilon": 1e-5, "commitment_cost": 0.25,
        "learned_l1_sampling": True, "learned_l1_cascade": True,
        "learned_l1_cascade_base": 4, "learned_all_sampling": False,
        "quant_resi": {"enabled": True, "ratio": 0.5, "share_mode": 0,
                       "learnable_ratio": False},
        "aux": {"fine_drop": {"prob": 0.5, "min_keep": 1}},
        "levels": {"use_manual_levels": True,
                   "manual_levels": [4, 6, 10, 14, 20, 26, 32, 40, 48]},
        "learned_l1_cascade_norm": True, "learned_l1_cascade_norm_final": True,
    })
    m = VQVAE(in_vocab_size=VOCAB, context_length=CTX, embed_dim=384,
              vqvae_vocab_size=[4096] * 9, n_layers=n_layers,
              vector_quantizer_config=vq_cfg, compression_factor=1,
              dropout=0.1, pre_quant_groupnorm=8, use_qk_norm=True,
              pre_quant_dropout=0.25)
    return m


@torch.no_grad()
def evaluate(model: VQVAE, ev: np.ndarray, tok, bs: int = 64) -> dict:
    model.eval()
    exact = 0
    tok_correct = tok_total = 0
    parses = 0
    n = len(ev)
    texts = []
    for i in range(0, n, bs):
        x = torch.tensor(ev[i: i + bs], dtype=torch.long, device="cuda")
        idx = model.encode(x)
        logits = model.decode(idx)
        pred = torch.argmax(logits, dim=-1)
        eq = (pred == x).all(dim=-1)
        exact += int(eq.sum())
        tok_correct += int((pred == x).sum())
        tok_total += x.numel()
        for j in range(x.shape[0]):
            texts.append(tok.decode(pred[j].tolist()))
    for t in texts:
        try:
            import ast
            ast.parse(t)
            parses += 1
        except Exception:
            pass
    model.train()
    return {"window_exact": round(exact / n, 4),
            "token_exact": round(tok_correct / tok_total, 4),
            "ast_parse_rate": round(parses / n, 4)}


def train_arm(name: str, n_layers: int, windows: np.ndarray, ev: np.ndarray,
              updates: int, bs: int, seed: int, tok) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_model(n_layers, seed).cuda()
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.999),
                            weight_decay=0.01)
    t0 = time.time()
    hist = []
    steps_per_epoch = max(1, len(windows) // bs)
    for step in range(1, updates + 1):
        if step % steps_per_epoch == 1:  # reshuffle epoch cursor
            pass
        i = rng.integers(0, len(windows) - bs)
        x = torch.tensor(windows[i: i + bs], dtype=torch.long, device="cuda")
        logits, vq_loss, _, _, _ = model(x)
        ce = F.cross_entropy(logits.view(-1, VOCAB), x.view(-1))
        loss = ce + vq_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0 or step == 1:
            hist.append({"step": step, "ce": round(float(ce), 4),
                         "vq": round(float(vq_loss), 4)})
            print(f"{name} step {step}: ce={float(ce):.3f} vq={float(vq_loss):.3f}",
                  flush=True)
    ev_metrics = evaluate(model, ev, tok)
    return {"arm": name, "n_layers": n_layers, "params_m": round(n_params, 1),
            "updates": updates, "batch": bs, "lr": LR,
            "seconds": round(time.time() - t0, 1),
            "loss_tail": hist[-6:], "eval": ev_metrics, "loss_hist": hist}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--updates", type=int, default=1000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--seed", type=int, default=3)
    args = ap.parse_args()

    assert WINDOWS.exists(), f"corpus missing: {WINDOWS} (run sample_codecorpus.py)"
    windows = np.load(WINDOWS, mmap_mode="r")
    print(f"train windows: {len(windows):,} ({len(windows)*CTX/1e9:.2f}B tokens)",
          flush=True)
    ev = eval_windows(500)
    print(f"eval windows from OUR repos: {len(ev)}", flush=True)
    from transformers import GPT2TokenizerFast
    tok = GPT2TokenizerFast.from_pretrained("gpt2")

    arms = {}
    for name, n_layers in [("60m", 6), ("120m", 12)]:
        print(f"=== ARM {name} (n_layers={n_layers}) ===", flush=True)
        arms[name] = train_arm(name, n_layers, windows, ev, args.updates,
                               args.bs, args.seed, tok)
        print(json.dumps(arms[name]["eval"]), flush=True)

    verdict = {
        "corpus": "bigcode/the-stack data/python sample",
        "train_windows": int(len(windows)),
        "eval_source": "our 9 repos, held out",
        "updates": args.updates,
        "arms": arms,
        "gate": {"probe_window_exact_min": 0.30, "probe_ast_parse_min": 0.60,
                 "note": "probe-level trajectory gate; full-run gate is 0.95 window-exact"},
    }
    out = OUTDIR / "codec_probe.json"
    out.write_text(json.dumps(verdict, indent=2))
    print(json.dumps(verdict["arms"]["60m"]["eval"]), flush=True)
    print(json.dumps(verdict["arms"]["120m"]["eval"]), flush=True)
    print(f"WROTE {out}", flush=True)


if __name__ == "__main__":
    main()
