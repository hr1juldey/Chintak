"""Sample the Stage-A Python corpus for the code codec retrain (G1a-fail branch).

Streams a seeded sample of The Stack's permissive-license Python parquet
shards, tokenizes to 48-token GPT-2 windows (the codec's grain), and writes
data/codecorpus/windows_uint32.bin + stats.json. Eval windows are held out
separately from OUR repos (never from this public corpus).

Usage: uv run python scripts/sample_codecorpus.py [--shards 24]
"""
from __future__ import annotations
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DS = "bigcode/the-stack"
OUT = ROOT / "data" / "codecorpus"
WINDOW = 48
TARGET_TOKENS = 2_000_000_000  # cap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=int, default=24)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    files = [f for f in api.list_repo_files(DS, repo_type="dataset")
             if f.startswith("data/python/") and f.endswith(".parquet")]
    print(f"python shards available: {len(files)}", flush=True)
    rng = random.Random(args.seed)
    rng.shuffle(files)
    picked = files[: args.shards]

    OUT.mkdir(parents=True, exist_ok=True)
    import pyarrow.parquet as pq
    from transformers import GPT2TokenizerFast
    tok = GPT2TokenizerFast.from_pretrained("gpt2")

    t0 = time.time()
    sink = np.lib.format.open_memmap(OUT / "windows_uint32.bin", mode="w+",
                                     dtype=np.uint32, shape=(TARGET_TOKENS // WINDOW, WINDOW))
    n_windows = 0
    n_files = n_rows = 0
    for i, fname in enumerate(picked):
        try:
            local = hf_hub_download(DS, fname, repo_type="dataset")
        except Exception as e:
            print(f"shard {i} download failed: {str(e)[:80]}", flush=True)
            continue
        try:
            tbl = pq.read_table(local, columns=None)
        except Exception as e:
            print(f"shard {i} read failed: {str(e)[:80]}", flush=True)
            continue
        cols = tbl.column_names
        content_col = "content" if "content" in cols else ("code" if "code" in cols else "text")
        size_col = "size" if "size" in cols else None
        df = tbl.to_pandas()
        texts = df[content_col].dropna().tolist()
        if size_col:
            keep = (df[size_col] > 200) & (df[size_col] < 200_000)
            texts = df.loc[keep, content_col].dropna().tolist()
        del df, tbl
        n_files += 1
        n_rows += len(texts)
        # batch tokenize; files -> token id lists -> 48-token windows
        B = 512
        for j in range(0, len(texts), B):
            batch = [t[:400_000] for t in texts[j: j + B]]
            enc = tok(batch, add_special_tokens=False)["input_ids"]
            for ids in enc:
                if len(ids) < WINDOW:
                    continue
                for k in range(0, len(ids) - WINDOW + 1, WINDOW):
                    if n_windows >= sink.shape[0]:
                        break
                    sink[n_windows] = np.asarray(ids[k: k + WINDOW], dtype=np.uint32)
                    n_windows += 1
            if n_windows >= sink.shape[0]:
                break
        print(f"shard {i+1}/{len(picked)}: rows={n_rows} windows={n_windows:,} "
              f"({n_windows*WINDOW/1e9:.2f}B tokens) {time.time()-t0:.0f}s", flush=True)
        if n_windows >= sink.shape[0]:
            break

    if n_windows == 0:
        (OUT / "windows_uint32.bin").unlink(missing_ok=True)
        (OUT / "stats.json").write_text(json.dumps(
            {"error": "no windows written — downloads failed (gated access?)",
             "files_read": n_files, "rows": n_rows}))
        print("SAMPLER FAILED: no windows written", flush=True)
        raise SystemExit(1)

    sink.flush()
    final = OUT / "windows_final.npy"
    np.save(final, sink[:n_windows])
    (OUT / "windows_uint32.bin").unlink(missing_ok=True)
    stats = {"shards_picked": len(picked), "files_read": n_files, "rows": n_rows,
             "n_windows": n_windows, "n_tokens": n_windows * WINDOW,
             "window": WINDOW, "source": DS, "subset": "data/python",
             "seed": args.seed, "seconds": round(time.time() - t0, 1),
             "bytes_on_disk": final.stat().st_size}
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
