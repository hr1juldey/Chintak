#!/usr/bin/env bash
# pl004 in a detached tmux session - survives Hermes shutdown/restart
# AND machine reboots (called by reboot_guard.sh, idempotent).
# Resume-aware: tag-matched --resume when state.pt exists, full
# pre-registered launch otherwise. The log file is the durable record;
# MLflow (tmux mlflow5020) is the dashboard.
#
# PRE-REGISTRATION (pl004, Branch B - self-conditioned training):
#   pl003 verdict: honest mask + first-code weight 4 + corruption 0.25
#   did NOT move first_code (6.24/7.26/6.07 over 3 evals; kill gate
#   fired at 42% of budget). pl004 trains the head under the rollout
#   condition: a ramping fraction of input codes replaced by samples
#   from the head's OWN distribution (T=0.8, K=16 - the measured best
#   deployment sampler). Anchors: scheduled sampling (Bengio et al.
#   2015), MoLT arXiv:2611.34923 appendix B.2, oracle verdict fix
#   order #1, PocketRL arXiv:2611.37942 (RFT is the NEXT arm if this
#   one clears first_code >= 0.10).
#   JUDGING-TIME LAW: eps ramps 0->0.5 over 2500 steps, so early
#   evals are OBSERVATION ONLY. Single judgment at eval 4 = step 4000
#   = the final eval (100% of budget): content >= 0.36, first_code
#   > 0.10. pl003 was judged at 42%; pl004 judges at 100%.
#   Model chain: init from runs/nib_pl003/best.pt (pl003 artifacts
#   stay untouched - keep-the-model law); output to runs/nib_pl004.
cd /home/riju279/Documents/code/Chintak || exit 1

if tmux has-session -t pl004 2>/dev/null; then
  echo "$(date '+%F %T') launch_pl004: session already running" \
    >> runs/nib/reboot_guard.log
  exit 0
fi

RESUME_ARGS=()
if [ -f runs/nib_pl004/state.pt ]; then
  RESUME_ARGS=(--resume runs/nib_pl004/state.pt)
  echo "$(date '+%F %T') launch_pl004: RESUMING from state.pt" \
    >> runs/nib/reboot_guard.log
else
  echo "$(date '+%F %T') launch_pl004: fresh launch" \
    >> runs/nib/reboot_guard.log
fi

mkdir -p runs/nib_pl004
tmux new-session -d -s pl004 \
  "cd /home/riju279/Documents/code/Chintak && \
   PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
   /home/riju279/.local/bin/uv run python scripts/g1c_nib_train.py \
   --episodes 'data/episodes/*.jsonl' \
   --mined data/nib_sft/episodes.jsonl \
   --updates 4000 --bs 4 --accum 2 \
   --lr 1e-4 --lr-floor 3e-5 --eval-every 1000 \
   --curriculum off \
   --first-code-weight 4 --first-code-k 8 --corrupt-rate 0.10 \
   --self-cond --sc-ramp 2500 --sc-max 0.5 \
   --sc-temp 0.8 --sc-topk 16 \
   --init-from runs/nib_pl003/best.pt \
   ${RESUME_ARGS[*]} \
   --out-dir runs/nib_pl004 --mlflow \
   --kill-gate-eval 4 --kill-gate-content 0.36 --kill-gate-first 0.10 \
   --tag pl004 >> runs/nib_pl004/train.log 2>&1; \
   echo \"PL004_DONE rc=\$?\" >> runs/nib_pl004/train.log; sleep 2"
echo "$(date '+%F %T') launch_pl004: tmux session started" \
  >> runs/nib/reboot_guard.log
