#!/usr/bin/env bash
# GPU chain 2 (Dec 3, 10:48): the 10:19 chain's Dory step ran the pre-fix
# prompt template (KeyError) and its k=4 step OOMed at batch 4x4. Dory whole-file
# first (answers the live question), then pl006 k=4 at batch 2 (8 sequences).
set -uo pipefail
cd "$HOME/Documents/code/Chintak"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
UV=/home/riju279/.local/bin/uv
tmux kill-session -t gpu_chain2 2>/dev/null || true
tmux new-session -d -s gpu_chain2 "cd $HOME/Documents/code/Chintak && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && \
  $UV run python scripts/dory_functional_gens.py --judgeable results/functional_gold_control.json --out results/dory_functional_gens.jsonl > runs/dory_functional_gens.log 2>&1; echo DORY_GENS rc=\$? >> runs/dory_functional_gens.log; \
  $UV run python scripts/functional_judge.py --gens results/dory_functional_gens.jsonl --cond full --whole --calibrate results/functional_gold_control.json --workers 6 --out results/functional_dory_full.json > runs/functional_dory_full.log 2>&1; echo DORY_FULL_JUDGE rc=\$? >> runs/functional_dory_full.log; \
  $UV run python scripts/functional_judge.py --gens results/dory_functional_gens.jsonl --cond A --normalize --calibrate results/functional_gold_control.json --workers 6 --out results/functional_dory_A72.json > runs/functional_dory_A72.log 2>&1; echo DORY_A72_JUDGE rc=\$? >> runs/functional_dory_A72.log; \
  $UV run python scripts/rollout_gens.py --ckpt runs/nib_pl006/best.pt --arena-only --judgeable results/functional_gold_control.json --k 4 --temperature 0.8 --batch 2 --out results/pl006_gens_t08.jsonl > runs/rollout_pl006_t08.log 2>&1; echo PL006_K4 rc=\$? >> runs/rollout_pl006_t08.log; \
  for k in 0 1 2 3; do $UV run python scripts/functional_judge.py --gens results/pl006_gens_t08.jsonl --cond T0.8 --k \$k --calibrate results/functional_gold_control.json --workers 6 --out results/functional_pl006_t08_k\$k.json > runs/functional_pl006_t08_k\$k.log 2>&1; echo K\$k rc=\$? >> runs/functional_pl006_t08_k\$k.log; done; \
  echo GPU_CHAIN2_DONE >> runs/functional_pl006_t08_k3.log"
tmux ls | grep gpu_chain2 && echo "launched $(date '+%H:%M:%S')"
