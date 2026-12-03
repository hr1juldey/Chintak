#!/usr/bin/env bash
# Corpus-mode trajectory writers: N parallel workers over VERIFIED corpus episodes (pass receipts),
# slices over REPOS (one worker per repo at a time: the era venv is shared per repo), 1 req/s each.
#   scripts/launch_corpus_traj_tmux.sh [N=4] [LIMIT=100000] [MODEL=glm-5.3-flash] [TIMEOUT_S=1000000]
# Each worker is a generated script (runs/corpus_worker_c<i>.sh, gitignored) run under `setsid -w`: its
# own session, NO controlling terminal. Some episode setups make a tool print "Enter PEM pass phrase:"
# (OpenSSL reads /dev/tty directly, so stdin=/dev/null does not help); inside a tmux pane that read
# raised SIGTTIN and stopped the worker forever (2026-12-04, twice). Without a tty the prompt fails
# and the episode errors out. TIMEOUT_S enforces the API-writer ceiling; every window is piped to its
# own log so a death is visible.
set -u
N="${1:-4}"; LIMIT="${2:-100000}"; MODEL="${3:-glm-5.3-flash}"; T="${4:-1000000}"
cd ~/Documents/code/Chintak || exit 1
for j in $(seq 0 $((N - 1))); do                # setsid'd workers outlive their session: kill them by their slice
  for p in $(pgrep -f -- "--slice $j/$N "); do kill "$p" 2>/dev/null; done
done
sleep 2
tmux kill-session -t corpus_traj 2>/dev/null
for i in $(seq 0 $((N-1))); do
  cat > "runs/corpus_worker_c$i.sh" <<EOF
#!/usr/bin/env bash
cd ~/Documents/code/Chintak || exit 1
export GYM_API_KEY="\$(sed -nE 's/^GLM_API_KEY=//p' ~/.hermes/.env | tail -1 | sed -E 's/^"//; s/"\$//')"
echo "C$i START \$(date +%H:%M:%S)"
timeout $T /home/riju279/.local/bin/uv run python scripts/gym_corpus_run.py --model $MODEL --base-url https://api.z.ai/api/coding/paas/v4 --limit $LIMIT --only-described --rps 1 --slice $i/$N --usage-file runs/api_usage_c$i.json --out results/corpus_traj_c$i.jsonl < /dev/null 2>&1 | grep -v mlflow | grep -E 'eligible|skip|PASS|fail|CORPUS_DONE|Error|Traceback|rror:'
echo "C${i}_DONE \$(date +%H:%M:%S)"
EOF
  chmod +x "runs/corpus_worker_c$i.sh"
  if [ "$i" = "0" ]; then tmux new-session -d -s corpus_traj -n "c$i" "setsid -w bash runs/corpus_worker_c$i.sh"; else tmux new-window -t corpus_traj -n "c$i" "setsid -w bash runs/corpus_worker_c$i.sh"; fi
  tmux pipe-pane -t "corpus_traj:c$i" -o "cat >> ~/Documents/code/Chintak/runs/corpus_traj_c$i.log"
done
echo "launched $N corpus workers, limit $LIMIT each, model $MODEL, timeout ${T}s"
