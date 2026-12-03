#!/usr/bin/env bash
# Restart ONE corpus worker window (default c3) with the same generated worker script the launcher writes.
# Usage: scripts/restart_corpus_worker.sh [i=3] [TIMEOUT_S] [LIMIT=100000] [MODEL=glm-5.3-flash] [N=4]
set -u
cd ~/Documents/code/Chintak || exit 1
i="${1:-3}"; T="${2:-1000000}"; LIMIT="${3:-100000}"; MODEL="${4:-glm-5.3-flash}"; N="${5:-4}"
cat > "runs/corpus_worker_c$i.sh" <<EOF
#!/usr/bin/env bash
cd ~/Documents/code/Chintak || exit 1
export GYM_API_KEY="\$(sed -nE 's/^GLM_API_KEY=//p' ~/.hermes/.env | tail -1 | sed -E 's/^"//; s/"\$//')"
echo "C$i START \$(date +%H:%M:%S)"
timeout $T /home/riju279/.local/bin/uv run python scripts/gym_corpus_run.py --model $MODEL --base-url https://api.z.ai/api/coding/paas/v4 --limit $LIMIT --only-described --rps 1 --slice $i/$N --usage-file runs/api_usage_c$i.json --out results/corpus_traj_c$i.jsonl < /dev/null 2>&1 | grep -v mlflow | grep -E 'eligible|skip|PASS|fail|CORPUS_DONE|Error|Traceback|rror:'
echo "C${i}_DONE \$(date +%H:%M:%S)"
EOF
chmod +x "runs/corpus_worker_c$i.sh"
for p in $(pgrep -f -- "--slice $i/$N "); do kill "$p" 2>/dev/null; done   # setsid'd workers outlive their window
tmux kill-window -t "corpus_traj:c$i" 2>/dev/null
sleep 2
if tmux has-session -t corpus_traj 2>/dev/null; then
  tmux new-window -d -t corpus_traj -n "c$i" "setsid -w bash runs/corpus_worker_c$i.sh"
else
  tmux new-session -d -s corpus_traj -n "c$i" "setsid -w bash runs/corpus_worker_c$i.sh"
fi
tmux pipe-pane -t "corpus_traj:c$i" -o "cat >> ~/Documents/code/Chintak/runs/corpus_traj_c$i.log"
echo "restarted worker c$i (timeout ${T}s)"
