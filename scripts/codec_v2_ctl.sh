#!/usr/bin/env bash
# Codebook v2 control:  scripts/codec_v2_ctl.sh status | stop | resume | log
# stop   = saves a checkpoint and stops within seconds; the nurse will not relaunch while STOP exists
# resume = lifts the stop; the trainer picks up its last checkpoint
ROOT=/home/riju279/Documents/code/Chintak
OUT=$ROOT/runs/codec_v2
UNIT=cb2-codebook-v2
export XDG_RUNTIME_DIR=/run/user/$(id -u)
case "${1:-status}" in
  stop)
    touch "$OUT/STOP"
    systemctl --user stop "$UNIT" 2>/dev/null
    echo "stop requested: checkpoint saved, trainer exits within seconds. Nurse holds while runs/codec_v2/STOP exists."
    ;;
  resume)
    rm -f "$OUT/STOP"
    bash "$ROOT/scripts/codec_v2_launch.sh"
    sleep 20
    "$0" status
    ;;
  status)
    cd "$ROOT" && /home/riju279/.local/bin/uv run python - "$OUT" <<'EOF'
import json, subprocess, sys, time
from pathlib import Path
out = Path(sys.argv[1])
def j(p):
    try:
        return json.loads(p.read_text())
    except Exception:
        return {}
s, c, r = j(out / "status.json"), j(out / "LATEST.json"), j(out / "mlflow_run.json")
unit = subprocess.run(["systemctl", "--user", "is-active", "cb2-codebook-v2"], capture_output=True, text=True).stdout.strip()
age = f"{(time.time() - c['time']) / 60:.0f} min ago" if c else "none"
print(f"unit            : {unit}   STOP file: {'yes' if (out / 'STOP').exists() else 'no'}")
print(f"step / update   : {s.get('step', '-')} / {s.get('update', '-')}   tokens trained: {s.get('tokens', 0):,}")
print(f"loss            : ce {s.get('ce', float('nan')):.3f}  vq {s.get('vq_loss', float('nan')):.3f}  lr {s.get('lr', 0):.2e}  guard scale {s.get('guard/lr_scale', 1)}")
print(f"speed           : {s.get('tokens_per_s_wall', 0):,.0f} tokens/s wall, {s.get('seconds_per_step', 0):.2f} s per micro-step, GPU mem {s.get('gpu_mem_gb', 0):.2f} GB")
print(f"checkpoint      : step {c.get('step', '-')} ({age})")
print(f"reserve         : {s.get('data/reserve_gb', 0):.2f} GB, taken {s.get('data/reserve_taken', 0)}, replaced {s.get('data/reserve_replaced', 0)}, network up: {int(s.get('data/net_up', 1))}, queue {s.get('data/queue_blocks', 0)} blocks")
print(f"last metric at  : {s.get('t', '-')}")
print(f"MLflow          : http://127.0.0.1:5020   run {r.get('run_id', '-')}  experiment {r.get('experiment', '-')}")
print("live page       : http://127.0.0.1:8768")
EOF
    ;;
  log)
    tail -n "${2:-25}" "$OUT/train.log"
    ;;
  *)
    echo "usage: $0 status | stop | resume | log [lines]"; exit 1
    ;;
esac
