#!/usr/bin/env bash
# OVERNIGHT CHAIN (user directive 2026-11-27: GPU must stay usefully busy
# until ~09:00; stop only at safe points; no vanity runs).
# Waits for the CURRENT g1b_codec_train process to exit cleanly, then
# launches leg 3 from the freshest state.pt (+7000 updates -> ~09:00-09:30).
# If leg 2 crashes before its first eval (no state.pt yet), leg-3 preflight
# refuses and the completion notification wakes the agent to handle it.
# Safe-stop law: state.pt is written every 2500 updates (~1.4 h) — any
# human stop request lands on the next checkpoint, never a random kill.
set -uo pipefail
cd "$(dirname "$0")/.."

echo "[chain] waiting for current trainer to exit..."
while pgrep -f "scripts/g1b_codec_train.py" > /dev/null 2>&1; do
  sleep 60
done
echo "[chain] trainer exited at $(date '+%H:%M:%S')"

sleep 30   # let file writes settle
if [ ! -f runs/codec/state.pt ]; then
  echo "[chain] ABORT: no state.pt — leg 2 died before first eval. Not launching."
  exit 1
fi

bash scripts/launch_leg3.sh 2>&1 | grep -v "hint\|Warning\|Token indices"
