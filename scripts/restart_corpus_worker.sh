#!/usr/bin/env bash
# Restart ONE corpus worker window (default c3) from scripts/corpus_worker_template.sh.
# Usage: scripts/restart_corpus_worker.sh [i=3] [TIMEOUT_S=43200] [LIMIT=100000] [MODEL=glm-5.3-flash] [N=4]
set -u
cd ~/Documents/code/Chintak || exit 1
i="${1:-3}"; T="${2:-43200}"; LIMIT="${3:-100000}"; MODEL="${4:-glm-5.3-flash}"; N="${5:-4}"
sed -e "s|@I@|$i|g" -e "s|@N@|$N|g" -e "s|@LIMIT@|$LIMIT|g" -e "s|@MODEL@|$MODEL|g" -e "s|@T@|$T|g" \
    scripts/corpus_worker_template.sh > "runs/corpus_worker_c$i.sh"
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
echo "restarted worker c$i (ceiling ${T}s from now)"
