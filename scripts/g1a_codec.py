"""G1a — codec-on-code: is the XSum VQ codec viable NIB MATERIAL on code?

Roundtrips 48-token spans of mined repo code through the frozen codec + per
level codebook utilization + structure/value bucket split. Verdict:
roundtrip >= 0.90 AND utilization >= 0.40/level -> PASS.
"""
from __future__ import annotations
import argparse
import ast
import json
import random
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reference" / "ncm"))
from tokenization.vqvae_tokenizer import VQVAETokenizer  # noqa: E402
from src.track import gate_run  # noqa: E402

CONFIG = "reference/ncm/config/eval/xsum.yaml"
CKPT = "~/.cache/huggingface/hub/models--hazyresearch--ncm-checkpoints/snapshots/171e156fdf51d73e5013087e8eb45eb68c31fd39/xsum"
CONTEXT = 48


def spans_from_repos(n: int, seed: int = 0) -> list[str]:
    rng = random.Random(seed)
    files = []
    for pat in ("**/*.py",):
        files = [f for f in (ROOT / "data" / "repos").rglob(pat)
                 if "/.venv" not in str(f)]
    files = [f for f in files if f.stat().st_size < 200_000]
    rng.shuffle(files)
    out = []
    for f in files:
        try:
            text = f.read_text(errors="ignore")
        except Exception:
            continue
        lines = text.splitlines()
        for i in range(0, len(lines), 20):  # ~48 GPT-2 tokens ≈ 20 lines of code
            chunk = "\n".join(lines[i:i + 20]).strip()
            if 40 < len(chunk) < 800:
                out.append(chunk)
        if len(out) >= n * 3:
            break
    rng.shuffle(out)
    return out[:n]


def structure_texts(n: int) -> list[str]:
    """Closed-vocabulary structure strings: AST node names per file."""
    out = []
    files = [f for f in (ROOT / "data" / "repos").rglob("*.py")
             if "/.venv" not in str(f) and f.stat().st_size < 100_000][:200]
    for f in files:
        try:
            tree = ast.parse(f.read_text(errors="ignore"))
        except SyntaxError:
            continue
        out.append(" ".join(type(x).__name__ for x in ast.walk(tree)))
    return out[:n]


def roundtrip(tokenizer, texts: list[str]):
    exact = 0
    pooled = [[] for _ in range(9)]
    for t in texts:
        ids = tokenizer.pre_tokenizer.encode(t)[:CONTEXT]
        if len(ids) < 8:
            continue
        padded = ids + [tokenizer.pre_tokenizer.pad_token_id] * (CONTEXT - len(ids))
        codes = tokenizer.vqvae.encode(
            torch.tensor([padded], dtype=torch.long, device="cuda"))
        flat = codes.view(-1).tolist()
        start = 0
        for lvl, size in enumerate([4, 6, 10, 14, 20, 26, 32, 40, 48]):
            pooled[lvl].extend(flat[start:start + size])
            start += size
        logits = tokenizer.vqvae.decode(codes)
        recon = torch.argmax(logits, dim=-1).view(-1).tolist()
        if recon[:len(ids)] == ids:
            exact += 1
    n = max(1, len(texts))
    util = [len(set(p)) / 200 for p in pooled]
    return exact / n, util, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--out", default="results/g1a_codec.json")
    args = ap.parse_args()

    config = OmegaConf.load((ROOT / CONFIG).resolve())
    ckpt = Path(CKPT).expanduser().resolve()
    config.tokenizer.vqvae.checkpoint_path = str(ckpt / config.checkpoints.tokenizer)
    tokenizer = VQVAETokenizer.from_config(config.tokenizer)
    tokenizer.vqvae.cuda().eval()

    code_texts = spans_from_repos(args.n)
    struct_texts = structure_texts(300)
    with torch.inference_mode():
        r_code, util_code, n_code = roundtrip(tokenizer, code_texts)
        r_struct, util_struct, n_struct = roundtrip(tokenizer, struct_texts)

    verdict = "PASS" if (r_code >= 0.90 and min(util_code) >= 0.40) else "FAIL"
    payload = {"n_code": n_code, "roundtrip_code": round(r_code, 4),
               "utilization_code": [round(u, 4) for u in util_code],
               "n_struct": n_struct, "roundtrip_structure": round(r_struct, 4),
               "utilization_structure": [round(u, 4) for u in util_struct],
               "threshold": {"roundtrip": 0.90, "util": 0.40},
               "verdict": verdict}
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload))
    with gate_run("g1a", params={"codec": "xsum", "n": n_code}) as r:
        r.log_metrics({"roundtrip_code": r_code,
                       "util_min_code": min(util_code)})
        r.log_verdict(verdict == "PASS", f"roundtrip={r_code:.3f}")


if __name__ == "__main__":
    main()
