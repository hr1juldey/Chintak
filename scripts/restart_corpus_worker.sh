#!/usr/bin/env bash
# Restart ONE corpus worker window (default c3) from the launcher's own command line, verbatim.
# Usage: scripts/restart_corpus_worker.sh [i=3] [TIMEOUT_S] [LIMIT=100000] [MODEL=glm-5.3-flash]
set -u
cd ~/Documents/code/Chintak || exit 1
i="${1:-3}"; T="${2:-1000000}"; LIMIT="${3:-100000}"; MODEL="${4:-glm-5.3-flash}"; N=4
line=$(sed -n '10p' scripts/launch_corpus_traj_tmux.sh | sed 's/^  CMD=//')
eval "CMD=$line"                       # the launcher's exact string; expansions happen here as they do there
tmux kill-window -t "corpus_traj:c$i" 2>/dev/null
sleep 2
tmux new-window -d -t corpus_traj -n "c$i" "$CMD"
tmux pipe-pane -t "corpus_traj:c$i" -o "cat >> ~/Documents/code/Chintak/runs/corpus_traj_c$i.log"
echo "restarted worker c$i (timeout ${T}s)"
