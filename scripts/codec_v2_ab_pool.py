"""Page pool for the A/B test on a copy of the codebook checkpoint (owner's order, 2026-12-05 22:40).

Read-only everywhere: takes one language, reads complete parquet files from the data folder with the
trainer's own page builder (codec_v2_data.file_to_blocks: same cleaning, same held-out rule, same
packing), keeps the first pages it needs plus a margin, shuffles them with a fixed seed, writes ONE file.
It never touches the run folder, the feeder's ledger, the reserve ledger or the transit folder.

    uv run python scripts/codec_v2_ab_pool.py --lang python --need 16640 --out runs/codec_v2_ab/pool_python.npy
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import codec_v2_data as D  # noqa: E402


def build_pool(lang: str, need: int, out: Path, seed: int = 0, data: Path | None = None) -> dict:
    from transformers import AutoTokenizer

    cfg = json.loads((ROOT / "runs" / "codec_v2" / "config.json").read_text())["model"]
    ctx = cfg["ctx"]
    tok = AutoTokenizer.from_pretrained(cfg["tokenizer"])
    data = data or ROOT / "data" / "stack_v2" / "dedup" / "data"
    files = sorted((data / lang).glob("*.parquet"))
    if not files:
        raise SystemExit(f"no parquet files for {lang} under {data}")
    want = int(need * 1.1) + 8
    got, used = [], []
    for f in files:
        blocks, _, st = D.file_to_blocks(f, tok, ctx, 0, D.SEP_ID)
        got.extend(blocks)
        used.append({"file": f.name, "blocks": st.get("blocks"), "tokens": st.get("tokens"), "docs": st.get("docs")})
        if len(got) >= want:
            break
    if len(got) < want:
        raise SystemExit(f"{lang}: only {len(got)} pages from {len(used)} file(s), need {want}")
    idx = list(range(len(got)))
    random.Random(f"{seed}-{lang}").shuffle(idx)
    pick = np.stack([got[i] for i in idx[:want]]).astype(np.int32)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, pick)
    meta = {"lang": lang, "need": need, "pages": int(pick.shape[0]), "ctx": ctx, "seed": seed, "files": used,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"), "source": str(data / lang)}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description="Page pool for the A/B test on a copy")
    ap.add_argument("--lang", required=True, choices=("python", "c", "rust"))
    ap.add_argument("--need", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    m = build_pool(a.lang, a.need, Path(a.out), a.seed)
    print(f"{a.lang}: {m['pages']:,} pages of {m['ctx']} from {len(m['files'])} file(s) in {time.time() - t0:.0f} s -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
