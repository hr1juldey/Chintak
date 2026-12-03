#!/usr/bin/env bash
# Nib night supervisor in tmux (idempotent: called by reboot_guard.sh after power cuts).
cd ~/Documents/code/Chintak || exit 1
mkdir -p runs/nib_night/logs runs/nib_night/receipts
if tmux has-session -t nib_night 2>/dev/null; then echo "nib_night already running"; exit 0; fi
tmux new-session -d -s nib_night "/home/riju279/.local/bin/uv run python scripts/nib_night.py 2>&1 | tee -a runs/nib_night/logs/supervisor.log"
echo "$(date '+%F %T') nib_night supervisor STARTED" >> runs/nib_night/receipts/guard.log
tmux has-session -t nib_monitor 2>/dev/null || tmux new-session -d -s nib_monitor "/home/riju279/.local/bin/uv run python scripts/nib_monitor.py"
