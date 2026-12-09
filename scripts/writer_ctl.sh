#!/usr/bin/env bash
# The TEXT-path writer control:  scripts/writer_ctl.sh status [hours] | stop | resume | restart-ramp | log [lines] | judge
# stop   = saves a checkpoint and stops within seconds; the nurse holds while runs/writer_v1/STOP exists
# resume = lifts the stop; the trainer picks up its last checkpoint. A red line that stopped the run holds the
#          nurse until the owner deletes runs/writer_v1/STOP_REASON.txt (it is never deleted by resume).
# restart-ramp = the owner's word after a red line: the hold is lifted and the next launch starts the ramp over
#          from the checkpoint (d from 0, the brake's readings forgotten; what was served is kept).
# status = the one progress reader (scripts/codec_v2_progress.py --writer); hours: 0 = the whole stretch
ROOT=/home/riju279/Documents/code/Chintak
OUT=$ROOT/runs/writer_v1
UNIT=writer-text-v1
export XDG_RUNTIME_DIR=/run/user/$(id -u)
case "${1:-status}" in
  stop)
    touch "$OUT/STOP"
    systemctl --user stop "$UNIT" 2>/dev/null
    echo "stop requested: checkpoint saved, the trainer exits within seconds. The nurse holds while $OUT/STOP exists."
    ;;
  resume)
    rm -f "$OUT/STOP"
    if [ -f "$OUT/STOP_REASON.txt" ] && grep -q '^RL-' "$OUT/STOP_REASON.txt"; then
      echo "a red line stopped this run: $(cat "$OUT/STOP_REASON.txt")"
      echo "the owner decides: read the judges ($0 judge), then delete $OUT/STOP_REASON.txt to allow a resume,"
      echo "or say $0 restart-ramp: the same, and the ramp starts over from the checkpoint (d from 0)."
      exit 1
    fi
    bash "$ROOT/scripts/writer_launch.sh"
    sleep 30
    "$0" status
    ;;
  restart-ramp)
    # the owner's word after a red line: the hold is lifted and the next launch starts the ramp over
    rm -f "$OUT/STOP" "$OUT/STOP_REASON.txt"
    touch "$OUT/RAMP_RESTART"
    bash "$ROOT/scripts/writer_launch.sh"
    sleep 30
    "$0" status
    ;;
  status)
    echo "unit: $(systemctl --user is-active "$UNIT" 2>/dev/null)   STOP file: $([ -f "$OUT/STOP" ] && echo yes || echo no)"
    cd "$ROOT" && /home/riju279/.local/bin/uv run python scripts/codec_v2_progress.py --writer --hours "${2:-0}"
    echo "MLflow page: http://127.0.0.1:5020   experiment chintak.writer"
    ;;
  log)
    tail -n "${2:-25}" "$OUT/train.log"
    ;;
  judge)
    tail -n 1 "$OUT/judge.jsonl" 2>/dev/null || echo "no judge yet"
    ;;
  *)
    echo "usage: $0 status [hours] | stop | resume | log [lines] | judge"; exit 1
    ;;
esac
