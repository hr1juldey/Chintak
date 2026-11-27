#!/usr/bin/env bash
# LEG 2 — corrected codec recipe (Sonnet-reviewed). NOT run without user go.
#
# What changed vs leg 1 and why (all from external review + paper Appendix C.1):
#   1. --accum 16            effective batch 64 -> 1,024 (paper: 4,096)
#   2. --ema-decay 0.999375  per-micro-batch decay so 16 micro-updates == one
#                            0.99 update: fixes the noisy-codebook problem that
#                            accumulation alone cannot (EMA lives in forward).
#   3. --lr-peak 1.5e-4      paper peak 5e-4 @ batch 4,096, sqrt-scaled to 1,024
#                            (leg 1 ran 1e-3 @ 64 = ~16x too hot)
#   4. --lr-floor 5e-5       paper floor
#   5. --updates 15000       15k updates x 16 micro x 64 bs x 48 tok
#                            = 737M positions (~1.6x leg-1 exposure)
#                            at ~0.5 updates/s (24.6k pos/s fixed by GPU)
#                            = ~8.2 h. WALL-CLOCK MATH (F13): tokens/sec is
#                            fixed; accum makes updates 16x bigger, not
#                            faster. (300k updates would have been ~83 h.)
#   6. --eval-every 2500     eval + full-state checkpoint every ~1.4 h
#   7. --eval-n 2000         SE ~1.1pp instead of ~2pp (review: eval noise)
#   8. --resume best.pt      leg-1 weights (state.pt did not exist: leg 1
#                            predates the full-state patch — F13b). Weights
#                            warm-start, fresh optimizer, step from 1.
#
# Wall-clock: ~8.2 h (see F13 math above). Preflight: refuses to launch
# unless tests are green, GPU is free, and the checkpoint exists.

set -euo pipefail
cd "$(dirname "$0")/.."

echo "== preflight: tests =="
uv run pytest tests/ -q || { echo "REFUSING: tests red"; exit 1; }

echo "== preflight: checkpoint =="
test -f runs/codec/best.pt || { echo "REFUSING: runs/codec/best.pt missing"; exit 1; }

echo "== preflight: GPU =="
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '
  { if ($1 > 1500) { print "REFUSING: GPU has " $1 " MiB in use"; exit 1 } }'

echo "== stale log guard =="
if [ -e runs/codec/train_log.jsonl ] && [ "${LEG2_APPEND:-1}" = "1" ]; then
  echo "(train_log.jsonl will be appended — leg-2 lines follow leg-1)"
fi

echo "== LAUNCHING LEG 2 =="
exec uv run python scripts/g1b_codec_train.py \
  --updates 15000 \
  --bs 64 \
  --accum 16 \
  --ema-decay 0.999375 \
  --lr-peak 1.5e-4 \
  --lr-floor 5e-5 \
  --eval-every 2500 \
  --eval-n 2000 \
  --resume runs/codec/best.pt
