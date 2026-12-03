#!/usr/bin/env bash
# API trajectory writers: N parallel gym_pi_run workers over the load-bearing set (described only),
# disjoint episode slices, 1 request/second each (N RPS total), per-worker credit ledgers.
#   scripts/launch_glm_traj_tmux.sh [N=4] [LIMIT=60] [MODEL=glm-5.3-flash]
set -u
N="${1:-4}"; LIMIT="${2:-60}"; MODEL="${3:-glm-5.3-flash}"
cd ~/Documents/code/Chintak || exit 1
export GYM_API_KEY="$(sed -nE 's/^GLM_API_KEY=//p' ~/.hermes/.env | tail -1 | sed -E 's/^"//; s/"$//')"
[ -z "$GYM_API_KEY" ] && { echo "no GYM_API_KEY"; exit 1; }
tmux kill-session -t glm_traj 2>/dev/null
for i in $(seq 0 $((N-1))); do
  CMD="cd ~/Documents/code/Chintak && export GYM_API_KEY=\"\$(sed -nE 's/^GLM_API_KEY=//p' ~/.hermes/.env | tail -1 | sed -E 's/^\"//; s/\"\$//')\" && echo 'W$i START '\$(date +%H:%M:%S) && /home/riju279/.local/bin/uv run python scripts/gym_pi_run.py --model $MODEL --base-url https://api.z.ai/api/coding/paas/v4 --limit $LIMIT --only-described --timeout-ms 900000 --context-window 32768 --rps 1 --slice $i/$N --usage-file runs/api_usage_w$i.json --out results/glm_traj_w$i.jsonl 2>&1 | grep -v mlflow | grep -E '^click|^pytest|^networkx|GYM_PI_DONE|Error|Traceback|rror:' ; echo W${i}_DONE"
  if [ "$i" = "0" ]; then tmux new-session -d -s glm_traj "$CMD"; else tmux new-window -t glm_traj -n "w$i" "$CMD"; fi
done
tmux pipe-pane -t glm_traj -o 'cat >> ~/Documents/code/Chintak/runs/glm_traj.log'
echo "launched $N workers, limit $LIMIT each, model $MODEL"
