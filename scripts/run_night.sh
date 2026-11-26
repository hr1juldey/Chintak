#!/usr/bin/env bash
# Night runner: supervisor + watchdog. Survives supervisor crashes (restart,
# state.json resume) AND pool hangs (no audit progress for 20 min -> kill).
# Exit when the supervisor completes cleanly (DONE flag) or 5 restarts burn.
cd "$(dirname "$0")/.."
mkdir -p runs/overnight

for i in 1 2 3 4 5; do
  [ -f runs/overnight/DONE ] && { echo "DONE flag present — night complete"; break; }
  echo "$(date +%H:%M:%S) launching supervisor (attempt $i)"
  uv run python scripts/overnight.py & SUP=$!
  last=0; stale=0
  while kill -0 $SUP 2>/dev/null; do
    sleep 120
    [ -f runs/overnight/DONE ] && break
    cur=$(ls runs/overnight/audit 2>/dev/null | wc -l)
    if [ "$cur" -eq "$last" ]; then stale=$((stale + 1)); else stale=0; fi
    last=$cur
    hb_age=$(( $(date +%s) - $(stat -c %Y runs/overnight/heartbeat.log 2>/dev/null || echo 0) ))
    stage=$(cut -d= -f2 runs/overnight/heartbeat.log 2>/dev/null)
    if [ "$stage" = "audit" ] && [ "$stale" -ge 10 ]; then
      echo "$(date +%H:%M:%S) WATCHDOG: no audit progress for 20 min -> kill"
      kill -9 $SUP; break
    fi
    if [ "$hb_age" -gt 1200 ]; then
      echo "$(date +%H:%M:%S) WATCHDOG: heartbeat stale ${hb_age}s -> kill"
      kill -9 $SUP; break
    fi
  done
  wait $SUP; rc=$?
  echo "$(date +%H:%M:%S) supervisor exited rc=$rc"
  [ $rc -eq 0 ] && break
  sleep 60
done
echo "NIGHT JOB EXITED"
