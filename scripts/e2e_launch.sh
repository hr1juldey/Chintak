#!/usr/bin/env bash
# B (the end-to-end proof, nothing handed): the ONE entry point, the codebook's launcher pattern.
#   scripts/e2e_launch.sh <name> [e2e_train.py flags...]   start a run as runs/e2e/<name> in a user unit e2e-<name>
#   scripts/e2e_launch.sh --smoke [name]                   the whole road in 12 steps on a small pool (reads nothing)
#   scripts/e2e_launch.sh --status <name>                  the unit and the last gateway lines
#   scripts/e2e_launch.sh --stop <name>                    one interrupt to the unit: the run stops and says so
# Idempotent: a live unit -> exit 0. A STOP file in the run's folder -> hold. A finished run is never written over
# (the trainer refuses). The run lives in systemd, not in a terminal: it outlives the agent's session.
ROOT=/home/riju279/Documents/code/Chintak
UV=/home/riju279/.local/bin/uv
export XDG_RUNTIME_DIR=/run/user/$(id -u)      # no bus for systemctl --user without this
case "${1:-}" in
  --status)
    NAME="${2:?name}"; OUT=$ROOT/runs/e2e/${NAME}
    systemctl --user is-active "e2e-${NAME}" 2>/dev/null | sed 's/^/unit: /'
    [ -f "$OUT/train.log" ] && grep -a "GATEWAY" "$OUT/train.log" | tail -4 | cut -c1-400
    [ -f "$OUT/summary.json" ] && echo "summary.json: there (the run finished)" || echo "summary.json: none yet"
    exit 0 ;;
  --stop)
    NAME="${2:?name}"
    if systemctl --user is-active --quiet "e2e-${NAME}"; then
      systemctl --user kill --signal=SIGINT --kill-who=all "e2e-${NAME}" && echo "one interrupt sent to e2e-${NAME}"
    else echo "e2e-${NAME} is not running"; fi
    exit 0 ;;
  --smoke)
    NAME="${2:-smoke}"; shift 2 2>/dev/null
    set -- "$NAME" --smoke "$@" ;;
esac
NAME="${1:?usage: scripts/e2e_launch.sh <name> [--smoke] [flags]}"; shift
OUT=$ROOT/runs/e2e/${NAME}
LOG=$OUT/train.log
mkdir -p "$OUT"
say() { echo "$(date '+%F %T') $*" >> "$OUT/guard.log"; }
[ -f "$OUT/STOP" ] && { say "hold: STOP present"; echo "hold: $OUT/STOP is present"; exit 0; }
if systemctl --user is-active --quiet "e2e-${NAME}"; then echo "e2e-${NAME} is already running"; exit 0; fi
if [ -f "$OUT/summary.json" ]; then echo "$OUT holds a finished run: choose another name"; exit 1; fi
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
if [ "${used:-0}" -gt 2500 ]; then say "gpu busy: ${used} MiB held by another program, not launching"; echo "gpu busy: ${used} MiB held by another program, not launching"; exit 0; fi
say "launch: gpu ${used:-?} MiB in use before start"
echo "=== $(date '+%F %T') launch e2e-${NAME}: $*" >> "$LOG"
systemd-run --user --unit="e2e-${NAME}" -p MemoryMax=40G --collect --working-directory="$ROOT" \
  --setenv=PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  --setenv=CUDA_VISIBLE_DEVICES=0 --setenv=MLFLOW_DISABLE_AGENT_HINT=1 --setenv=HF_HUB_OFFLINE=1 \
  /bin/bash -c "$UV run python scripts/writer_exp/e2e_train.py --out $OUT $* >> $LOG 2>&1; echo EXIT=\$? >> $LOG; echo \"=== \$(date '+%F %T') ended\" >> $LOG" \
  && echo "started e2e-${NAME}: $LOG"
