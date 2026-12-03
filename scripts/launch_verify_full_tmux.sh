#!/usr/bin/env bash
# Full-corpus functional-label verification, clone-free (scripts/verify_functional_labels.py).
# Resumable: receipts under runs/func/verify/ are skipped on restart. Re-run this
# script after any interruption; it never redoes a finished episode unless --force.
# Order: the 17,309 mined episodes first (data/nib_sft), then the 625 arena episodes.
# Heavy dependency trees (torch/tensorflow) are skipped and counted; the run aborts
# if free disk drops below 80 GB.
set -uo pipefail
cd "$HOME/Documents/code/Chintak"
UV=/home/riju279/.local/bin/uv
tmux kill-session -t verify_full 2>/dev/null || true
tmux new-session -d -s verify_full "cd $HOME/Documents/code/Chintak && \
  $UV run python scripts/verify_functional_labels.py --episodes data/nib_sft/episodes.jsonl --workers 6 > runs/func/verify_full_nib.log 2>&1; echo NIB_DONE rc=\$? >> runs/func/verify_full_nib.log; \
  $UV run python scripts/verify_functional_labels.py --episodes 'data/episodes/*.jsonl' --workers 6 > runs/func/verify_full_arena.log 2>&1; echo ARENA_DONE rc=\$? >> runs/func/verify_full_arena.log; \
  echo VERIFY_FULL_DONE >> runs/func/verify_full_arena.log"
tmux ls | grep verify_full && echo "launched $(date '+%H:%M:%S')"
