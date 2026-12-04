#!/usr/bin/env bash
# Codebook v2: the ONE entry point. Manual start, cron nurse (every 5 minutes), boot guard.
# Idempotent: a live unit -> exit 0. A STOP file -> hold (log it, exit 0).
# A checkpoint in runs/codec_v2 -> the trainer resumes it itself and prints RESUMED at step N.
# Also restores the MLflow page (:5020) and the live page (:8768): each is its own system service.
UNIT=cb2-codebook-v2
ROOT=/home/riju279/Documents/code/Chintak
UV=/home/riju279/.local/bin/uv
OUT=$ROOT/runs/codec_v2
LOG=$OUT/train.log
export XDG_RUNTIME_DIR=/run/user/$(id -u)      # cron has no bus for systemctl --user without this
mkdir -p "$OUT"
say() { echo "$(date '+%F %T') $*" >> "$OUT/guard.log"; }
if [ -f "$OUT/STOP" ]; then say "hold: STOP present"; exit 0; fi
if systemctl --user is-active --quiet "$UNIT"; then exit 0; fi
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
if [ "${used:-0}" -gt 2500 ]; then say "gpu busy: ${used} MiB held by another program, not launching"; exit 0; fi
if ! systemctl --user is-active --quiet codec_v2_mlflow; then
  systemd-run --user --unit=codec_v2_mlflow -p MemoryMax=4G --collect --working-directory="$ROOT" \
    /bin/bash -c "$UV run mlflow ui --backend-store-uri sqlite:///runs/mlflow.db --host 127.0.0.1 --port 5020 >> $OUT/mlflow_ui.log 2>&1"
  say "mlflow page started on :5020"
fi
if ! systemctl --user is-active --quiet codec_v2_live; then
  systemd-run --user --unit=codec_v2_live -p MemoryMax=2G --collect --working-directory="$ROOT" \
    /bin/bash -c "$UV run python scripts/codec_v2_monitor.py >> $OUT/live_page.log 2>&1"
  say "live page started on :8768"
fi
say "launch: gpu ${used:-?} MiB in use before start, $( [ -f "$OUT/LATEST.json" ] && echo resuming || echo fresh start )"
systemd-run --user --unit="$UNIT" -p MemoryMax=40G --collect --working-directory="$ROOT" \
  --setenv=PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  /bin/bash -c "echo \"=== \$(date '+%F %T') launch\" >> $LOG; $UV run python scripts/codec_v2_train.py >> $LOG 2>&1; echo EXIT=\$? >> $LOG"
