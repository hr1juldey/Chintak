#!/usr/bin/env bash
# The TEXT-path writer: the ONE entry point (the codebook's launcher pattern). Manual start, cron nurse (every 5
# minutes), boot guard after a power cut.
# Idempotent: a live unit -> exit 0. A STOP file -> hold. A red line -> hold until the owner removes
# STOP_REASON.txt (the run stopped itself; the nurse never starts it again by itself).
# A checkpoint in runs/writer_v1/ckpt/state.pt -> the trainer resumes it itself.
# The MLflow page (:5020) is the codebook's own unit: the same database, the experiment chintak.writer.
UNIT=writer-text-v1
ROOT=/home/riju279/Documents/code/Chintak
UV=/home/riju279/.local/bin/uv
OUT=$ROOT/runs/writer_v1
LOG=$OUT/train.log
export XDG_RUNTIME_DIR=/run/user/$(id -u)      # cron has no bus for systemctl --user without this
mkdir -p "$OUT"
say() { echo "$(date '+%F %T') $*" >> "$OUT/guard.log"; }
if [ -f "$OUT/STOP" ]; then say "hold: STOP present"; exit 0; fi
if [ -f "$OUT/STOP_REASON.txt" ] && grep -q '^RL-' "$OUT/STOP_REASON.txt"; then
  say "hold: a red line stopped this run ($(cat "$OUT/STOP_REASON.txt"))"; exit 0
fi
if systemctl --user is-active --quiet "$UNIT"; then exit 0; fi
# a crash is retried from the last checkpoint, at most three times in an hour; then the run holds for the owner
if grep -q 'CRASH' "$OUT/STOP_REASON.txt" 2>/dev/null; then
  n=$(grep '^.* launch:' "$OUT/guard.log" 2>/dev/null | awk -v d="$(date -d '60 min ago' '+%F %T')" '$1" "$2 >= d' | wc -l)
  if [ "${n:-0}" -ge 4 ]; then say "hold: $n launches in the last hour after a crash; the owner reads $OUT/STOP_REASON.txt"; exit 0; fi
fi
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
if [ "${used:-0}" -gt 2500 ]; then say "gpu busy: ${used} MiB held by another program, not launching"; exit 0; fi
# The owner's word after a red line: a file named RAMP_RESTART makes this one launch start the ramp over
# (--ramp-restart). It is used once and removed after the launch, so a relaunch after a power cut resumes plainly.
EXTRA=""
[ -f "$OUT/RAMP_RESTART" ] && EXTRA="--ramp-restart"
if ! systemctl --user is-active --quiet codec_v2_mlflow; then
  systemd-run --user --unit=codec_v2_mlflow -p MemoryMax=4G --collect --working-directory="$ROOT" \
    /bin/bash -c "$UV run mlflow ui --backend-store-uri sqlite:///runs/mlflow.db --host 127.0.0.1 --port 5020 >> $OUT/mlflow_ui.log 2>&1"
  say "mlflow page started on :5020"
fi
say "launch: gpu ${used:-?} MiB in use before start, $( [ -n "$EXTRA" ] && echo 'the ramp starts over, ' )$( [ -f "$OUT/ckpt/state.pt" ] && echo resuming || echo fresh start )"
systemd-run --user --unit="$UNIT" -p MemoryMax=40G --collect --working-directory="$ROOT" \
  --setenv=PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  --setenv=CUDA_VISIBLE_DEVICES=0 --setenv=MLFLOW_DISABLE_AGENT_HINT=1 \
  /bin/bash -c "echo \"=== \$(date '+%F %T') launch\" >> $LOG; $UV run python scripts/writer_exp/writer_train.py --out $OUT $EXTRA >> $LOG 2>&1; echo EXIT=\$? >> $LOG" \
  && rm -f "$OUT/RAMP_RESTART"
