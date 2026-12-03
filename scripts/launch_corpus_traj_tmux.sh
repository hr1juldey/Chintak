#!/usr/bin/env bash
# Corpus-mode trajectory writers: N parallel workers over VERIFIED corpus episodes (pass receipts),
# slices over REPOS (one worker per repo at a time: the era venv is shared per repo), 1 req/s each.
#   scripts/launch_corpus_traj_tmux.sh [N=4] [LIMIT=100000] [MODEL=glm-5.3-flash] [TIMEOUT_S=1000000]
# TIMEOUT_S enforces the API-writer ceiling; every window is piped to its own log so a death is visible.
set -u
N="${1:-4}"; LIMIT="${2:-100000}"; MODEL="${3:-glm-5.3-flash}"; T="${4:-1000000}"
cd ~/Documents/code/Chintak || exit 1
tmux kill-session -t corpus_traj 2>/dev/null
for i in $(seq 0 $((N-1))); do
  CMD="cd ~/Documents/code/Chintak && export GYM_API_KEY=\\\"\\$(sed -nE 's/^GLM_API_KEY=//p' ~/.hermes/.env | tail -1 | sed -E 's/^\\\"//; s/\\\"\\\$//')\\\" && echo 'C$i START '\\$(date +%H:%M:%S) && timeout $T /home/riju279/.local/bin/uv run python scripts/gym_corpus_run.py --model $MODEL --base-url https://api.z.ai/api/coding/paas/v4 --limit $LIMIT --only-described --rps 1 --slice $i/$N --usage-file runs/api_usage_c$i.json --out results/corpus_traj_c$i.jsonl 2>&1 | grep -v mlflow | grep -E 'eligible|skip|PASS|fail|CORPUS_DONE|Error|Traceback|rror:' ; echo C${i}_DONE \\$(date +%H:%M:%S) rc=\\$?"
  if [ "$i" = "0" ]; then tmux new-session -d -s corpus_traj -n "c$i" "$CMD"; else tmux new-window -t corpus_traj -n "c$i" "$CMD"; fi
  tmux pipe-pane -t "corpus_traj:c$i" -o "cat >> ~/Documents/code/Chintak/runs/corpus_traj_c$i.log"
done
echo "launched $N corpus workers, limit $LIMIT each, model $MODEL, timeout ${T}s"
