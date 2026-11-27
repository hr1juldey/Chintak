#!/usr/bin/env bash
# LEG 3 — continuation of leg 2 from its full state checkpoint, sized to keep
# the GPU training until ~09:00 (user directive: no idle GPU hours while they
# sleep). Same corrected recipe; resumes model+optimizer+step from
# runs/codec/state.pt; +7000 updates (~3.9 h at 0.5 upd/s, ~0.34B positions).
# LR continues on the cosine tail (~7e-5 -> 5e-5): gentle continuation phase.
# NEW script — the trainer itself is untouched. Preflight as launch_leg2.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== preflight: tests =="
uv run pytest tests/ -q || { echo "REFUSING: tests red"; exit 1; }

echo "== preflight: state checkpoint =="
test -f runs/codec/state.pt || { echo "REFUSING: runs/codec/state.pt missing"; exit 1; }

STEP=$(uv run python -c "import torch; print(torch.load('runs/codec/state.pt', map_location='cpu')['step'])")
UPD=$((STEP + 9000))
echo "== resuming from step $STEP -> $UPD =="

echo "== preflight: GPU =="
# threshold 3000: machine idle baseline (desktop + remnant) measures
# ~1526 MiB; a real training job is 5.7 GB. 1500 was below the floor and
# refused a free GPU (F15).
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '
  { if ($1 > 3000) { print "REFUSING: GPU has " $1 " MiB in use"; exit 1 } }'

echo "== LAUNCHING LEG 3 (chain-to-09:00) =="
exec uv run python scripts/g1b_codec_train.py \
  --updates "$UPD" \
  --bs 64 \
  --accum 16 \
  --ema-decay 0.999375 \
  --lr-peak 1.5e-4 \
  --lr-floor 5e-5 \
  --eval-every 2500 \
  --eval-n 2000 \
  --resume runs/codec/state.pt
