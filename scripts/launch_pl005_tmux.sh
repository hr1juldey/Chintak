#!/usr/bin/env bash
# pl005 in a detached tmux session - survives Hermes shutdown/restart AND
# machine reboots (called by reboot_guard.sh, idempotent; resume-aware).
#
# PRE-REGISTRATION (pl005 - re-projection head, MoLT arXiv:2611.34923
# Table 2 re-proj. 6/6): V=4 independent projections of the trunk latents
# (view 0 = the trained task_proj, views 1-3 fresh). Mechanism: position 0
# has NO code context - its only input is the 16 latents through one
# projection; the door fails exactly there. All ctx/tgt positions are
# unchanged; V=1 is bit-identical to the committed head (verified on the
# pl003 checkpoint: forward/no-tgt/generate/sample).
# JUDGING-TIME LAW: evals 1-3 OBSERVATION ONLY; single judgment at eval 4 =
# step 4000 = 100% of budget: content >= 0.36, first_code > 0.10. The
# self-fed first-code sweep (T0.8/K16, 64 episodes) on the final checkpoint
# is the mechanism-matched companion measurement, run at the end.
# RECIPE / INIT are set by the pl004 branch rule (22:00):
#   A (pl004 passed) or B (pl004 self-fed >= pl003 self-fed + 5 pts):
#     RECIPE=selfcond INIT=runs/nib_pl004/best.pt
#   C (differential < +5 pts): RECIPE=pl003 INIT=runs/nib_pl003/best.pt
cd /home/riju279/Documents/code/Chintak || exit 1

# The branch (recipe + warm start) is written here at launch time; the
# reboot guard calls this script too, so before the first launch there is
# nothing to guard and the script exits without launching.
ENV_FILE=runs/nib_pl005/recipe.env
if [ -f "$ENV_FILE" ]; then
  . "$ENV_FILE"
else
  echo "$(date '+%F %T') launch_pl005: no recipe.env yet (not launched) - nothing to guard" \
    >> runs/nib/reboot_guard.log
  exit 0
fi
RECIPE="${RECIPE:-pl003}"
INIT="${INIT:-runs/nib_pl003/best.pt}"

if tmux has-session -t pl005 2>/dev/null; then
  echo "$(date '+%F %T') launch_pl005: session already running" \
    >> runs/nib/reboot_guard.log
  exit 0
fi

RESUME_ARGS=()
if [ -f runs/nib_pl005/state.pt ]; then
  RESUME_ARGS=(--resume runs/nib_pl005/state.pt)
  echo "$(date '+%F %T') launch_pl005: RESUMING from state.pt" \
    >> runs/nib/reboot_guard.log
else
  echo "$(date '+%F %T') launch_pl005: fresh launch recipe=$RECIPE init=$INIT" \
    >> runs/nib/reboot_guard.log
fi

if [ "$RECIPE" = "selfcond" ]; then
  # warm-started from pl004 (trained at the eps=0.5 plateau): no ramp
  RECIPE_ARGS=(--self-cond --sc-ramp 1 --sc-max 0.5 --sc-temp 0.8 --sc-topk 16 --corrupt-rate 0.10)
else
  # pl003-best recipe: honest mask + first-code weight + corruption 0.25
  RECIPE_ARGS=(--corrupt-rate 0.25)
fi

mkdir -p runs/nib_pl005
tmux new-session -d -s pl005 \
  "cd /home/riju279/Documents/code/Chintak && \
   PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
   /home/riju279/.local/bin/uv run python scripts/g1c_nib_train.py \
   --episodes 'data/episodes/*.jsonl' \
   --mined data/nib_sft/episodes.jsonl \
   --updates 4000 --bs 4 --accum 2 \
   --lr 1e-4 --lr-floor 3e-5 --eval-every 1000 \
   --curriculum off \
   --first-code-weight 4 --first-code-k 8 \
   ${RECIPE_ARGS[*]} \
   --n-task-views 4 \
   --init-from $INIT \
   ${RESUME_ARGS[*]} \
   --out-dir runs/nib_pl005 --mlflow \
   --kill-gate-eval 4 --kill-gate-content 0.36 --kill-gate-first 0.10 \
   --tag pl005 >> runs/nib_pl005/train.log 2>&1; \
   echo \"PL005_DONE rc=\$?\" >> runs/nib_pl005/train.log; sleep 2"
echo "$(date '+%F %T') launch_pl005: tmux session started recipe=$RECIPE" \
  >> runs/nib/reboot_guard.log
