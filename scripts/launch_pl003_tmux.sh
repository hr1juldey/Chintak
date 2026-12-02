#!/usr/bin/env bash
# pl003 in a detached tmux session - survives Hermes shutdown/restart
# AND machine reboots (called by reboot_guard.sh, idempotent).
# Resume-aware: tag-matched --resume when state.pt exists, full
# pre-registered launch otherwise. The log file is the durable record;
# MLflow (tmux mlflow5020) is the dashboard.
cd /home/riju279/Documents/code/Chintak || exit 1

if tmux has-session -t pl003 2>/dev/null; then
  echo "$(date '+%F %T') launch_pl003: session already running" \
    >> runs/nib/reboot_guard.log
  exit 0
fi

RESUME_ARGS=()
if [ -f runs/nib_pl003/state.pt ]; then
  RESUME_ARGS=(--resume runs/nib_pl003/state.pt)
  echo "$(date '+%F %T') launch_pl003: RESUMING from state.pt" \
    >> runs/nib/reboot_guard.log
else
  echo "$(date '+%F %T') launch_pl003: fresh launch" \
    >> runs/nib/reboot_guard.log
fi

tmux new-session -d -s pl003 \
  "cd /home/riju279/Documents/code/Chintak && \
   PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
   /home/riju279/.local/bin/uv run python scripts/g1c_nib_train.py \
   --episodes 'data/episodes/*.jsonl' \
   --mined data/nib_sft/episodes.jsonl \
   --updates 9000 --bs 4 --accum 2 \
   --lr 1e-4 --lr-floor 3e-5 --eval-every 1250 \
   --curriculum off \
   --first-code-weight 4 --first-code-k 8 --corrupt-rate 0.25 \
   --init-from runs/nib/best.pt \
   ${RESUME_ARGS[*]} \
   --out-dir runs/nib_pl003 --mlflow \
   --kill-gate-eval 3 --kill-gate-content 0.36 --kill-gate-first 0.10 \
   --tag pl003 >> runs/nib_pl003/train.log 2>&1; \
   echo \"PL003_DONE rc=\$?\" >> runs/nib_pl003/train.log; sleep 2"
echo "$(date '+%F %T') launch_pl003: tmux session started" \
  >> runs/nib/reboot_guard.log
