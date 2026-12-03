#!/usr/bin/env bash
# pl007 — branch F of ruling 0a (pre-registered 00:50/00:58, Dec 3;
# selected at 04:53 by threshold: pl006 T0.8@n160 0.256 < 0.30, C 0.3735 < 0.38)
#
# What pl006 showed: the populated canvas DOUBLED greedy first-code (0.044
# -> 0.088) and left pass@16 unchanged (0.244 -> 0.256). The head got
# sharper at its mode; its reach did not widen.
#
# pl007 = the re-proj head (four task views, --n-task-views 4 — the clean
# A/B pl005 never got to run on a real canvas), warm start pl006 best,
# 4,000 steps so eval 4 pairs with pl006's eval 4. CONFOUND, stated up
# front: pl007's eval 4 is at 8k steps of canvas exposure vs pl006's 4k;
# pl006's own slope was +0.5 first-code pts / 1k steps, so pl007 must beat
# that drift to attribute anything to the views. Gate at eval 4: content
# >= 0.3735 AND first_code >= 0.093 (beat pl006's eval 4), else killed.
# Then Tier-1 at n=160 vs pl006 (greedy 0.0875, T0.8 0.256).
# Canvas guard ON. reboot_guard.sh calls this script.
set -u
cd /home/riju279/Documents/code/Chintak || exit 1

# HOLD latch (2026-12-03 08:20): a power cut at 08:15 let reboot_guard
# launch pl007 before the evidence it was gated on existed. With this file
# present the guard logs and exits; remove it to re-arm.
if [ -f runs/nib_pl007/HOLD ]; then
  echo "$(date '+%F %T') launch_pl007: HELD ($(cat runs/nib_pl007/HOLD))" \
    >> runs/nib/reboot_guard.log
  exit 0
fi

RESUME_ARGS=()
if [ -f runs/nib_pl007/state.pt ]; then
  echo "$(date '+%F %T') launch_pl007: resuming from state.pt" >> runs/nib/reboot_guard.log
  RESUME_ARGS=(--resume runs/nib_pl007/state.pt)
else
  echo "$(date '+%F %T') launch_pl007: fresh (branch F: re-proj head V=4 on populated canvas, warm start pl006 best)" \
    >> runs/nib/reboot_guard.log
fi

mkdir -p runs/nib_pl007
tmux new-session -d -s pl007 \
  "cd /home/riju279/Documents/code/Chintak && \
   PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
   /home/riju279/.local/bin/uv run python scripts/g1c_nib_train.py \
   --episodes 'data/episodes/*.jsonl' \
   --mined data/nib_sft/episodes.jsonl \
   --updates 4000 --bs 4 --accum 2 \
   --lr 1e-4 --lr-floor 3e-5 --eval-every 1000 \
   --curriculum off \
   --first-code-weight 4 --first-code-k 8 \
   --corrupt-rate 0.25 \
   --n-task-views 4 \
   --init-from runs/nib_pl006/best.pt \
   ${RESUME_ARGS[*]} \
   --out-dir runs/nib_pl007 --mlflow \
   --kill-gate-eval 4 --kill-gate-content 0.3735 --kill-gate-first 0.093 \
   --tag pl007 >> runs/nib_pl007/train.log 2>&1; \
   echo \"PL007_DONE rc=\$?\" >> runs/nib_pl007/train.log; sleep 2"

echo "$(date '+%F %T') launch_pl007: tmux session started (branch F, re-proj head on canvas)" \
  >> runs/nib/reboot_guard.log
