#!/usr/bin/env bash
# Corpus-mode trajectory writers: N parallel workers over VERIFIED corpus episodes (pass receipts),
# slices over REPOS (one worker per repo at a time: the era venv is shared per repo), 1 req/s each.
#   scripts/launch_corpus_traj_tmux.sh [N=4] [LIMIT=100000] [MODEL=glm-5.3-flash] [TIMEOUT_S=43200]
# Each worker is generated from scripts/corpus_worker_template.sh into runs/corpus_worker_c<i>.sh (gitignored)
# and run under `setsid -w`: its own session, NO controlling terminal (a passphrase prompt must not SIGTTIN-stop
# it; without a tty the prompt fails and the episode errors out). The worker LOOPS passes until the ceiling, so
# newly verified episodes are picked up. Every window is piped to its own log so a death is visible.
set -u
N="${1:-4}"; LIMIT="${2:-100000}"; MODEL="${3:-glm-5.3-flash}"; T="${4:-43200}"
cd ~/Documents/code/Chintak || exit 1
for j in $(seq 0 $((N - 1))); do                # setsid'd workers outlive their session: kill them by their slice
  for p in $(pgrep -f -- "--slice $j/$N "); do kill "$p" 2>/dev/null; done
done
sleep 2
tmux kill-session -t corpus_traj 2>/dev/null
for i in $(seq 0 $((N-1))); do
  sed -e "s|@I@|$i|g" -e "s|@N@|$N|g" -e "s|@LIMIT@|$LIMIT|g" -e "s|@MODEL@|$MODEL|g" -e "s|@T@|$T|g" \
      scripts/corpus_worker_template.sh > "runs/corpus_worker_c$i.sh"
  chmod +x "runs/corpus_worker_c$i.sh"
  if [ "$i" = "0" ]; then tmux new-session -d -s corpus_traj -n "c$i" "setsid -w bash runs/corpus_worker_c$i.sh"; else tmux new-window -t corpus_traj -n "c$i" "setsid -w bash runs/corpus_worker_c$i.sh"; fi
  tmux pipe-pane -t "corpus_traj:c$i" -o "cat >> ~/Documents/code/Chintak/runs/corpus_traj_c$i.log"
done
echo "launched $N corpus workers, limit $LIMIT each, model $MODEL, ceiling ${T}s from now"
