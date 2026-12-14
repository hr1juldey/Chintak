#!/usr/bin/env bash
# THE PRINTER, a long run: the ONE entry point (the codebook's launcher pattern). Manual start, cron nurse (every
# 5 minutes), boot guard after a power cut.
# Idempotent: a live unit -> exit 0. A run that stopped itself (STOP_REASON.txt) -> hold, until the owner removes
# the file: the last resort is never undone by a machine. A run that is complete (summary.json) -> nothing to do.
# A crash or a cut of the power is retried from the last checkpoint, at most three times in an hour; then it holds.
# A checkpoint in the run's folder is ALWAYS resumed from: a relaunch without it trains from step 0 in silence,
# while every health signal reads normal (the chronicle of 30 Nov). Read the trainer's own line, "resumed from".
# Prove the job left the agent's cage (long-run, law 32): on the trainer's PID,
#   cat /sys/fs/cgroup$(cut -d: -f3 /proc/<pid>/cgroup)/memory.max      -> 42949672960, never 4294967296
# To stop the run by hand, use the guard and not the service alone:
#   scripts/printer_launch.sh stop      writes STOP and stops the service; the nurse holds from then on.
#                                       (A service stopped without STOP dies without a stop reason, and the nurse
#                                       would bring it back from its checkpoint within five minutes.)
#   rm runs/printer/week_b_then_a/STOP && scripts/printer_launch.sh      lets it go on, from its checkpoint.
UNIT=printer-week
ROOT=/home/riju279/Documents/code/Chintak
UV=/home/riju279/.local/bin/uv
OUT=$ROOT/runs/printer/week_b_then_a
GYM=$OUT/gym.toml
LOG=$OUT/run.log
# --steps is the run's ceiling AND the last step of the learning rate's curve (a warm-up, then a cosine fall to a
# tenth). 181,500 at the launch on 13 December. 30,000,000 by the owner's word on 14 December at 10:35 ("Make the
# ceiling 30 million, not 900,000"), after 900,000 at 10:20. At that length the curve is flat for the week: the
# rate stays at its full doubled value (the factor is at or above 0.99 until step 2,017,381).
# --pages is the meal an update eats, --micro how many pages sit on the card at once: the loop adds the gradients of
# the micro-batches, each weighed one over the pages. 8 and 8 from the launch on 13 December until 14 December, 19:26.
# 64 and 8 from 19:26 until 23:15 on 14 December: ROAD B, the owner's word at 18:55 ("I choose B ... test the path of B,
# and then you go forward"), after nine hours of flat floors with every prepared fix spent. ENDED by his word at 22:20
# ("end it"): in 3,200 steps the lesson's loss fell 27 percent and the exam on the printer's own codes fell on eight
# forced floors (none up); the lesson is learned faster and the exam gets worse, because the lesson shows the true codes
# below and the exam shows nothing. The record is docs/chronicle/021. Back to 8 and 8.
FLAGS="--pages 8 --micro 8 --steps 30000000 --exam-every 100 --exam-batch 24 --save-minutes 55 --compile on --mlflow --gym-config $GYM"
export XDG_RUNTIME_DIR=/run/user/$(id -u)      # cron has no bus for systemctl --user without this
mkdir -p "$OUT"
say() { echo "$(date '+%F %T') $*" >> "$OUT/guard.log"; }
if [ "${1:-}" = "stop" ]; then              # the owner's off switch, safe under the nurse: STOP first, then the service
  echo "$(date '+%F %T') by hand" > "$OUT/STOP"
  say "stop: STOP written by hand; the service stopped"
  systemctl --user stop "$UNIT" 2>/dev/null
  exit 0
fi
[ -f "$GYM" ] || { say "hold: there is no gym file at $GYM"; exit 0; }
[ -f "$OUT/STOP" ] && { say "hold: STOP present"; exit 0; }
[ -f "$OUT/STOP_REASON.txt" ] && { say "hold: the run stopped itself: $(head -c 200 "$OUT/STOP_REASON.txt")"; exit 0; }
[ -f "$OUT/summary.json" ] && { say "done: summary.json is there; nothing to launch"; exit 0; }
if systemctl --user is-active --quiet "$UNIT"; then exit 0; fi
if tail -n 2 "$LOG" 2>/dev/null | head -n 1 | grep -q "the run may not start on this config" && [ ! "$GYM" -nt "$LOG" ]; then
  # The door refused the file itself: the same launch would be refused again, and it is not a crash. It holds
  # until the gym file is changed: a file newer than the refusal in the log is tried once more (the note goes).
  [ -f "$OUT/DOOR_REFUSED.txt" ] || {
    tail -n 2 "$LOG" | head -n 1 | sed 's/^.*: the run may not start on this config: //' > "$OUT/DOOR_REFUSED.txt"
    say "hold: the door refuses the config; its reasons are in DOOR_REFUSED.txt"; }
  exit 0
fi
rm -f "$OUT/DOOR_REFUSED.txt"
n=$(grep ' launch: ' "$OUT/guard.log" 2>/dev/null | awk -v d="$(date -d '60 min ago' '+%F %T')" '$1" "$2 >= d' | wc -l)
if [ "${n:-0}" -ge 4 ]; then say "hold: $n launches in the last hour; the owner reads $LOG"; exit 0; fi
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
if [ "${used:-0}" -gt 2500 ]; then say "gpu busy: ${used} MiB held by another program, not launching"; exit 0; fi
RESUME=""
[ -s "$OUT/checkpoint.pt" ] && RESUME="--resume $OUT/checkpoint.pt"
if ! systemctl --user is-active --quiet codec_v2_mlflow; then
  systemd-run --user --unit=codec_v2_mlflow -p MemoryMax=4G --collect --working-directory="$ROOT" \
    /bin/bash -c "$UV run mlflow ui --backend-store-uri sqlite:///runs/mlflow.db --host 127.0.0.1 --port 5020 >> $ROOT/runs/mlflow_ui.log 2>&1"
  say "mlflow page started on :5020"
fi
say "launch: gpu ${used:-?} MiB in use before start, $([ -n "$RESUME" ] && echo resuming || echo 'fresh start')"
systemctl --user reset-failed "$UNIT" 2>/dev/null
systemd-run --user --unit="$UNIT" -p MemoryMax=40G --collect --working-directory="$ROOT" \
  --setenv=CUDA_VISIBLE_DEVICES=0 --setenv=UV_NO_SYNC=1 --setenv=HF_HUB_OFFLINE=1 --setenv=MLFLOW_DISABLE_AGENT_HINT=1 \
  /bin/bash -c "echo \"=== \$(date '+%F %T') launch\" >> $LOG; $UV run python scripts/writer_exp/printer_train.py --out $OUT $RESUME $FLAGS >> $LOG 2>&1; echo \"EXIT=\$? at \$(date '+%F %T')\" >> $LOG"
