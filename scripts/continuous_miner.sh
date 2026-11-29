#!/usr/bin/env bash
# Continuous mining supervisor (user directive 2026-11-29: mine toward
# 200k episodes; CPU is otherwise idle — "we are not losing anything").
# Shard $1 of $2: mines its slice of the discovered repo pool forever.
# Resumable: mined repos recorded in data/nib_sft/mined_repos.txt.
set -u
cd "$(dirname "$0")/.."
SHARD=${1:-1}
NSHARDS=${2:-2}
POOL=data/nib_sft/repo_pool.jsonl
DONE=data/nib_sft/mined_repos.txt
LOG=runs/nib/mining_shard${SHARD}.log
touch "$DONE"

while true; do
    if [ ! -s "$POOL" ]; then
        echo "$(date '+%F %T') pool empty — waiting" >> "$LOG"
        sleep 300
        continue
    fi
    # this shard's slice of not-yet-mined slugs
    MAPFILE=()
    i=0
    while read -r slug; do
        [ -z "$slug" ] && continue
        if grep -qxF "$slug" "$DONE"; then continue; fi
        if [ $((i % NSHARDS)) -eq $((SHARD - 1)) ]; then
            MAPFILE+=("$slug")
        fi
        i=$((i + 1))
    done < "$POOL"

    if [ ${#MAPFILE[@]} -eq 0 ]; then
        echo "$(date '+%F %T') shard $SHARD: slice fully mined — sleeping 600s" >> "$LOG"
        sleep 600
        continue
    fi
    for slug in "${MAPFILE[@]}"; do
        echo "$(date '+%F %T') shard $SHARD mining $slug" >> "$LOG"
        uv run python scripts/mine_nib_episodes.py \
            --repos "$slug" --limit-per-repo 1000 --year-slices >> "$LOG" 2>&1
        echo "$slug" >> "$DONE"     # mark done even on MINE-FAIL: skip forever
        wc -l data/nib_sft/episodes.jsonl >> "$LOG"
    done
done
