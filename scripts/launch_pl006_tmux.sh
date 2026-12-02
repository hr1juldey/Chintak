#!/usr/bin/env bash
# pl006 — the canvas experiment (pre-registered 2026-12-02 23:40)
#
# Ruling 0: every run pl001–pl005 trained on a corpus whose code canvas was
# EMPTY for 95.7% of episodes (only 6/583 repos on disk; hunk_split's
# `git show` failed silently). scripts/fetch_base_files.py populated
# data/base_files (15,526 files at their base commits; property-tested:
# every file contains its hunk's old_lines; cache canvas == git canvas on
# all 625 arena episodes). Coverage of populatable canvases 99.8%; the rest
# are new-file PRs whose canvas is empty by nature.
#
# ONE variable against pl003: the canvas. Recipe = pl003 exactly (honest
# mask, first-code weight 4/k 8, corruption 0.25, n_task_views 1), warm
# start = pl003 best (the best blind-canvas head; it must now learn to USE
# the canvas). Judging law: evals 1–3 observation only; judgment at eval 4
# = 100% of budget; bars unchanged (content >= 0.36, first_code > 0.10);
# Tier-1 sweep vs pl003's 25.0 (T0.8/K16) decides the graft recipe.
# The canvas guard is ON (default): the run refuses to start if < 90% of
# episodes have a canvas. reboot_guard.sh calls this script.
set -u
cd /home/riju279/Documents/code/Chintak || exit 1

RESUME_ARGS=()
if [ -f runs/nib_pl006/state.pt ]; then
  echo "$(date '+%F %T') launch_pl006: resuming from state.pt" >> runs/nib/reboot_guard.log
  RESUME_ARGS=(--resume runs/nib_pl006/state.pt)
else
  echo "$(date '+%F %T') launch_pl006: fresh launch (pl003 recipe, populated canvas, warm start pl003 best)" \
    >> runs/nib/reboot_guard.log
fi

mkdir -p runs/nib_pl006
tmux new-session -d -s pl006 \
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
   --init-from runs/nib_pl003/best.pt \
   ${RESUME_ARGS[*]} \
   --out-dir runs/nib_pl006 --mlflow \
   --kill-gate-eval 4 --kill-gate-content 0.36 --kill-gate-first 0.10 \
   --tag pl006 >> runs/nib_pl006/train.log 2>&1; \
   echo \"PL006_DONE rc=\$?\" >> runs/nib_pl006/train.log; sleep 2"

echo "$(date '+%F %T') launch_pl006: tmux session started (canvas experiment)" \
  >> runs/nib/reboot_guard.log
