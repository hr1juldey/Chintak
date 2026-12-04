#!/usr/bin/env bash
# Run this ON THE KOLKATA MACHINE (the NAS box), as the user who owns the `work` folder.
#   usage:  bash nas_seed_kolkata.sh /path/to/work
# It downloads The Stack (Python, Rust, C) from Hugging Face straight onto the NAS disk, so the
# data crosses the internet once, at that machine's own line speed. Nothing outside
# <work>/chintak is touched. Safe to re-run: finished files are skipped, partial ones resumed.
#
# Before the first run, on that machine:
#   1) have the `hf` command:  uv tool install "huggingface_hub[cli]"      (or: pipx install huggingface_hub)
#   2) log in once with a READ-ONLY token of a Hugging Face account that has accepted the
#      terms of The Stack:   hf auth login
#   3) open the dataset page once with that account and click agree:
#      https://huggingface.co/datasets/bigcode/the-stack-dedup
set -euo pipefail

WORK="${1:?usage: nas_seed_kolkata.sh /path/to/work}"
DEST="$WORK/chintak/data/stack"
DATASET="${DATASET:-bigcode/the-stack-dedup}"   # owner's choice 2026-12-04: 55 GB. Fallback: DATASET=bigcode/the-stack (109 GB)

command -v hf >/dev/null 2>&1 || { echo "hf command missing: see step 1 at the top of this file"; exit 1; }
hf auth whoami >/dev/null 2>&1 || { echo "not logged in to Hugging Face: run  hf auth login  (step 2)"; exit 1; }
mkdir -p "$DEST"
export HF_HUB_DISABLE_XET=1                  # plain downloads were the faster route from India
START=$(date +%s)
for lang in python rust c; do
  echo "== $DATASET  $lang  $(date '+%H:%M:%S')"
  hf download "$DATASET" --repo-type dataset --include "data/$lang/*" \
      --local-dir "$DEST" --max-workers 8
done
echo "== checksums  $(date '+%H:%M:%S')"
( cd "$DEST" && find data -name '*.parquet' -print0 | xargs -0 sha256sum > ../MANIFEST.sha256 )
echo "done: $(du -sh "$DEST" | cut -f1) in $(( ($(date +%s) - START) / 60 )) minutes, at $DEST  $(date '+%Y-%m-%d %H:%M')"
