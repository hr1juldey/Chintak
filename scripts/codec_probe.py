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
    """Held-out eval windows from OUR repos — the dialect we will write in.

    Contamination guard (diag 2026-11-27): 9/500 windows matched Stack corpus
    rows exactly. If data/codecorpus/eval_contaminated.json exists (written
    by scripts/codec_diag2.py), those exact rows are dropped and replaced
    with the next windows in the shuffled stream."""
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
    filt = ROOT / "data" / "codecorpus" / "eval_contaminated.json"
    if filt.exists():
        bad = {tuple(w) for w in json.loads(filt.read_text())}
        out = [w for w in out if tuple(w) not in bad]
    return np.asarray(out[:n], dtype=np.int64)


def build_model(arm: str, seed: int, ema_decay: float = 0.99) -> VQVAE:
    """arm='60m': exact paper recipe (60.63M). arm='120m': ~2x capacity via
    embed_dim 768, dec_layers 2, heads 12 (~120M). n_layers is HEAD COUNT in
    this codebase, not depth — depth lives in enc_layers/dec_layers."""
    torch.manual_seed(seed)
    if arm == "60m":
        embed_dim, heads, enc_layers, dec_layers = 384, 6, 0, 1
    elif arm == "tiny":
        # ~6M: fast CPU arm for smoke tests / regression tests only
        embed_dim, heads, enc_layers, dec_layers = 64, 2, 0, 1
    else:
        embed_dim, heads, enc_layers, dec_layers = 768, 12, 0, 2
    vq_cfg = OmegaConf.create({
        "clss": "multiscale_residual_vector_quantizer",
        "decay": ema_decay, "epsilon": 1e-5, "commitment_cost": 0.25,
        "learned_l1_sampling": True, "learned_l1_cascade": True,
        "learned_l1_cascade_base": 4, "learned_all_sampling": False,
        "quant_resi": {"enabled": True, "ratio": 0.5, "share_mode": 0,
                       "learnable_ratio": False},
        "aux": {"fine_drop": {"prob": 0.5, "min_keep": 1}},
        "levels": {"use_manual_levels": True,
                   "manual_levels": [4, 6, 10, 14, 20, 26, 32, 40, 48]},
        "learned_l1_cascade_norm": True, "learned_l1_cascade_norm_final": True,
    })
    m = VQVAE(in_vocab_size=VOCAB, context_length=CTX, embed_dim=embed_dim,
              vqvae_vocab_size=[4096] * 9, n_layers=heads,
              vector_quantizer_config=vq_cfg, compression_factor=1,
              dropout=0.1, pre_quant_groupnorm=8, use_qk_norm=True,
              pre_quant_dropout=0.25, enc_layers=enc_layers,
              dec_layers=dec_layers)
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


def train_arm(name: str, windows: np.ndarray, ev: np.ndarray,
              updates: int, bs: int, seed: int, tok) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_model(name, seed).cuda()
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    if name == "120m":
        assert n_params > 100, f"120m arm is only {n_params:.1f}M — scaling failed"
    if name == "60m":
        assert 55 < n_params < 70, f"60m arm drifted: {n_params:.1f}M"
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.999),
                            weight_decay=0.01)
    t0 = time.time()
    hist = []
    checkpoints = {}
    ckpt_every = max(1, updates // 3)
    for step in range(1, updates + 1):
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
        if step % ckpt_every == 0 or step == updates:
            checkpoints[step] = evaluate(model, ev, tok)
            print(f"{name} EVAL@{step}: {json.dumps(checkpoints[step])}", flush=True)
    return {"arm": name, "params_m": round(n_params, 1),
            "updates": updates, "batch": bs, "lr": LR,
            "seconds": round(time.time() - t0, 1),
            "checkpoints": checkpoints, "loss_hist": hist}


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
    for name in ["60m", "120m"]:
        print(f"=== ARM {name} ===", flush=True)
        arms[name] = train_arm(name, windows, ev, args.updates,
                               args.bs, args.seed, tok)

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
    for name in ["60m", "120m"]:
        final = arms[name]["checkpoints"]
        last_step = max(final)
        print(f"ARM {name} final ({last_step}): {json.dumps(final[last_step])}",
              flush=True)
    print(f"WROTE {out}", flush=True)


if __name__ == "__main__":
    main()
