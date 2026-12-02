#!/usr/bin/env bash
# Auto-recovery after power cuts: starts the Chintak supervisor + MLflow UI.
# The trainer-side recovery is already law (tag-matched --resume, phantom-
# verdict refusal); this closes the missing top link — nothing restarted
# the SUPERVISOR itself after a reboot, so every cut needed a manual
# relaunch. Installed as cron @reboot (2026-11-30): three afternoon cuts
# per day are a design constraint, not an accident.
# Idempotent: skips anything already running (bracket-trick pgrep so this
# script never matches its own pattern).
cd /home/riju279/Documents/code/Chintak || exit 1
LOG=runs/nib/reboot_guard.log
if ! pgrep -f "continuous_pipelin[e]"; then
  nohup /home/riju279/.local/bin/uv run python scripts/continuous_pipeline.py \
    >> runs/nib/pipeline_console.log 2>&1 &
  echo "$(date '+%F %T') reboot_guard: supervisor STARTED" >> "$LOG"
else
  echo "$(date '+%F %T') reboot_guard: supervisor already running" >> "$LOG"
fi
if ! curl -s -o /dev/null --max-time 5 http://localhost:5020; then
  tmux new-session -d -s mlflow5020 \
    "/home/riju279/.local/bin/uv run mlflow ui --backend-store-uri sqlite:///runs/mlflow.db --port 5020"
  echo "$(date '+%F %T') reboot_guard: mlflow UI STARTED" >> "$LOG"
else
  echo "$(date '+%F %T') reboot_guard: mlflow UI already up" >> "$LOG"
fi
# pl006 trainer: detached tmux so it survives Hermes restarts; the guard
# brings it back after power cuts (tag-matched resume inside the script).
# pl006 = pl003 recipe on the POPULATED canvas (Ruling 0 fix, 2026-12-02);
# pl003/pl004 killed by their gates, pl005 killed by the agent on the
# corpus defect (artifacts kept in their dirs).
bash scripts/launch_pl006_tmux.sh
