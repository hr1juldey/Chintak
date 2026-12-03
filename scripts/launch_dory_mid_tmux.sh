#!/usr/bin/env bash
# Dory reference, fair protocols (Dec 3 13:55): F = fill-the-middle with the
# head's information (prefix+suffix lines, old code hidden); SR = sees the buggy
# region, returns the corrected region. Load-bearing episodes only. Then judge.
set -uo pipefail
cd "$HOME/Documents/code/Chintak"
UV=/home/riju279/.local/bin/uv
tmux kill-session -t dory_mid 2>/dev/null || true
tmux new-session -d -s dory_mid "cd $HOME/Documents/code/Chintak && \
  $UV run python scripts/dory_functional_gens.py --judgeable results/functional_gold_control.json --lb results/load_bearing.json --conds F,SR --out results/dory_mid_gens.jsonl > runs/dory_mid_gens.log 2>&1; echo DORY_MID_GENS rc=\$? >> runs/dory_mid_gens.log; \
  for c in F SR; do $UV run python scripts/functional_judge.py --gens results/dory_mid_gens.jsonl --cond \$c --normalize --calibrate results/functional_gold_control.json --load-bearing results/load_bearing.json --workers 6 --out results/lb_dory_\$c.json > runs/lb_dory_\$c.log 2>&1; echo JUDGE_\${c} rc=\$? >> runs/lb_dory_\$c.log; done; \
  echo DORY_MID_DONE >> runs/lb_dory_SR.log"
tmux ls | grep dory_mid && echo "launched $(date '+%H:%M:%S')"
