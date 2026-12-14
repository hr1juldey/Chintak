#!/bin/bash
# THE PAPER'S RECIPE RUN (the owner, 14 December 2026, 22:50: "Build a pull request where we follow the paper fully
# and see what happens ... Data is ours, recipe is theirs, that is the thing. ... this has to run in a clean way,
# proper way from start" / "build it in a PR branch and commit it after testing and everything and launch ab initio
# properly"). A fresh printer, from zero, every level in one pass, the paper's corruption, its optimizer and rate
# curve, its judge. The recipe with the paper's table and line beside each choice: docs/design/PAPER_RECIPE_RUN_2026-12-14.md.
# The guard is the week's own (scripts/printer_launch.sh): the ONE entry point, the nurse may call it every five
# minutes, STOP holds, a stop is by word, a relaunch is from the checkpoint. The config lives in the repository and is
# copied into the run once; the door edits the run's copy and every edit is on the line in MLflow.
UNIT=paper-recipe
ROOT=/home/riju279/Documents/code/Chintak
UV=/home/riju279/.local/bin/uv
OUT=$ROOT/runs/printer/paper_recipe
GYM=$OUT/gym.toml
RECIPE=$ROOT/configs/gym.paper_recipe.toml
LOG=$OUT/run.log
# --pages 256: the paper's global batch for OpenWebText, 256 sequences of 1,024 tokens an update (Table 6); eight on the
# card at a time, their gradients added, each weighed one over the pages. --micro 0 lets the first step say how many fit.
# --steps 250000: the paper's 250,000 updates, and the end of the rate's curve: a warm-up of 500, then a cosine fall to a
# tenth of the peak, which for the peak of 3e-4 is the paper's floor of 3e-5.
# --exam-every 50 with the config's window of 50: the exam, its judge, a row and a reading of the config every 50 updates.
# --judge-model gpt2: the paper's judge of generation quality, under GPT-2 (the paper: GPT-2-large; the small one is what
# the local cache holds that is not ours). The trainer never talks to the network for it.
FLAGS="--pages 256 --micro 0 --steps 250000 --exam-every 50 --exam-batch 24 --save-minutes 55 --compile on --mlflow --judge-model gpt2 --gym-config $GYM"
export XDG_RUNTIME_DIR=/run/user/$(id -u)      # cron has no bus for systemctl --user without this
mkdir -p "$OUT"
say() { echo "$(date '+%F %T') $*" >> "$OUT/guard.log"; }
if [ "${1:-}" = "stop" ]; then              # the owner's off switch, safe under the nurse: STOP first, then the service
  echo "$(date '+%F %T') by hand" > "$OUT/STOP"
  say "stop: STOP written by hand; the service stopped"
  systemctl --user stop "$UNIT" 2>/dev/null
  exit 0
fi
[ -f "$RECIPE" ] || { say "hold: there is no recipe at $RECIPE"; exit 0; }
[ -f "$GYM" ] || { cp "$RECIPE" "$GYM"; say "the recipe copied into the run from $RECIPE"; }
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
say "launch: gpu ${used:-?} MiB in use before start, $([ -n "$RESUME" ] && echo resuming || echo 'fresh start from zero')"
systemctl --user reset-failed "$UNIT" 2>/dev/null
systemd-run --user --unit="$UNIT" -p MemoryMax=40G --collect --working-directory="$ROOT" \
  --setenv=CUDA_VISIBLE_DEVICES=0 --setenv=UV_NO_SYNC=1 --setenv=HF_HUB_OFFLINE=1 --setenv=MLFLOW_DISABLE_AGENT_HINT=1 \
  /bin/bash -c "echo \"=== \$(date '+%F %T') launch\" >> $LOG; $UV run python scripts/writer_exp/printer_train.py --out $OUT $RESUME $FLAGS >> $LOG 2>&1; echo \"EXIT=\$? at \$(date '+%F %T')\" >> $LOG"
