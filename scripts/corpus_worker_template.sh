#!/usr/bin/env bash
# TEMPLATE for one corpus trajectory worker. Never run directly: scripts/launch_corpus_traj_tmux.sh and
# scripts/restart_corpus_worker.sh fill @I@ @N@ @LIMIT@ @MODEL@ @T@ and write runs/corpus_worker_c<i>.sh,
# which is then run under `setsid -w` (own session, NO controlling terminal: a passphrase prompt must not
# SIGTTIN-stop the worker). The worker loops passes until the ceiling: a pass only sees receipts that existed
# when it started, and the verifier keeps adding them; between passes it sleeps (at most 20 min).
cd ~/Documents/code/Chintak || exit 1
export GYM_API_KEY="$(sed -nE 's/^GLM_API_KEY=//p' ~/.hermes/.env | tail -1 | sed -E 's/^"//; s/"$//')"
i=@I@; N=@N@; LIMIT=@LIMIT@; MODEL='@MODEL@'
CEIL=$(( $(date +%s) + @T@ ))
echo "C$i START $(date +%H:%M:%S) ceiling $(date -d @"$CEIL" +%H:%M:%S)"
while [ "$(date +%s)" -lt "$CEIL" ]; do
  left=$(( CEIL - $(date +%s) )); [ "$left" -le 0 ] && break
  timeout "$left" /home/riju279/.local/bin/uv run python scripts/gym_corpus_run.py --model "$MODEL" \
    --base-url https://api.z.ai/api/coding/paas/v4 --limit "$LIMIT" --only-described --rps 1 --slice "$i/$N" \
    --usage-file "runs/api_usage_c$i.json" --out "results/corpus_traj_c$i.jsonl" < /dev/null 2>&1 \
    | grep -v mlflow | grep -E 'eligible|skip|PASS|fail|CORPUS_DONE|Error|Traceback|rror:'
  echo "C$i PASS_DONE $(date +%H:%M:%S) rows=$(wc -l < "results/corpus_traj_c$i.jsonl")"
  s=$(( CEIL - $(date +%s) )); [ "$s" -le 0 ] && break
  [ "$s" -gt 1200 ] && s=1200
  sleep "$s"
done
echo "C${i}_DONE $(date +%H:%M:%S)"
