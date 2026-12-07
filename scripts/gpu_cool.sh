#!/usr/bin/env bash
# Wait for the GPU to cool before the next phase (owner, 7 Dec: "at least 10 minutes").
# usage: scripts/gpu_cool.sh [since]        since = a time the trainer stopped at (anything `date -d` reads);
#                                          default: when cb2-codebook-v2 went inactive.
# Exit 0 prints COOL <seconds since the stop> <temp C>; exit 1 while the trainer is still active.
set -euo pipefail
unit=cb2-codebook-v2
min_seconds=${GPU_COOL_SECONDS:-600}
max_temp=${GPU_COOL_MAX_TEMP:-50}
if [ "${GPU_COOL_FORCE:-0}" != "1" ] && systemctl --user is-active --quiet "$unit"; then   # FORCE only for a dry test
  echo "STILL TRAINING: $unit is active; nothing starts until it is stopped"
  exit 1
fi
since=${1:-$(systemctl --user show "$unit" -p InactiveEnterTimestamp --value)}
if [ -z "$since" ] || [ "$since" = "n/a" ]; then     # a transient unit keeps no such stamp: the STOP file's time is the stop
  since=$(date -r "$HOME/Documents/code/Chintak/runs/codec_v2/STOP" '+%F %T' 2>/dev/null || true)
fi
if [ -z "$since" ]; then
  echo "no stop time for $unit and none given"
  exit 1
fi
t0=$(date -d "$since" +%s)
while :; do
  now=$(date +%s)
  temp=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits | head -1)
  waited=$((now - t0))
  if [ "$waited" -ge "$min_seconds" ] && [ "${temp:-0}" -le "$max_temp" ]; then
    echo "COOL ${waited}s since the stop, GPU ${temp} C (min ${min_seconds}s, max ${max_temp} C)"
    exit 0
  fi
  echo "waiting: ${waited}s since the stop, GPU ${temp} C  (need ${min_seconds}s and <= ${max_temp} C)"
  sleep 20
done
