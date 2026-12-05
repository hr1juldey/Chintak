"""Live page for codebook v2: http://localhost:8768 (refreshes every 10 seconds).

Reads only what the trainer already writes: runs/codec_v2/status.json, LATEST.json, train.log and
data/stack_v2/reserve_ledger.jsonl. It never touches the training process.
"""
from __future__ import annotations

import html
import json
import subprocess
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "codec_v2"
LEDGER = ROOT / "data" / "stack_v2" / "reserve_ledger.jsonl"


def j(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except Exception:  # noqa: BLE001
        return {}


def tail(path: Path, n: int) -> list[str]:
    try:
        return path.read_text(errors="replace").splitlines()[-n:]
    except Exception:  # noqa: BLE001
        return []


def sh(cmd: str) -> str:
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:  # noqa: BLE001
        return "-"


def page() -> str:
    s, c, r = j(OUT / "status.json"), j(OUT / "LATEST.json"), j(OUT / "mlflow_run.json")
    age = f"{(time.time() - c['time']) / 60:.0f} min ago" if c else "none"
    nan = float("nan")
    rows = [
        ("trainer unit", sh("systemctl --user is-active cb2-codebook-v2") + ("   [STOPPED BY OPERATOR]" if (OUT / "STOP").exists() else "")),
        ("GPU  util %, used MiB, total MiB", sh("nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader")),
        ("step / update", f"{s.get('step', '-')} / {s.get('update', '-')}"),
        ("tokens trained", f"{s.get('tokens', 0):,}   ({s.get('time/train_hours', 0):.2f} training hours)"),
        ("loss  (cross-entropy + vector-quantization)", f"{s.get('ce', nan):.3f} + {s.get('vq_loss', nan):.3f}"),
        ("learning rate, guard scale", f"{s.get('lr', 0):.2e}   x{s.get('guard/lr_scale', 1)}  (skipped {s.get('guard/skipped_updates', 0)}, back-offs {s.get('guard/backoffs', 0)})"),
        ("speed", f"{s.get('tokens_per_s_wall', 0):,.0f} tokens/s wall   {s.get('seconds_per_step', 0):.2f} s per micro-step   {s.get('gpu_mem_gb', 0):.2f} GB"),
        ("checkpoint", f"step {c.get('step', '-')}  saved {age}"),
        ("reserve of code", f"{s.get('data/reserve_gb', 0):.2f} GB   taken {s.get('data/reserve_taken', 0)}   replaced {s.get('data/reserve_replaced', 0)}   awaiting replacement {s.get('data/reserve_pending', 0)}"),
        ("network", "up" if s.get("data/net_up", 1) else "DOWN (stream retrying)"),
        ("buffers  python / C / rust", f"{s.get('data/buffer_python', 0):,} / {s.get('data/buffer_c', 0):,} / {s.get('data/buffer_rust', 0):,} blocks   source now: {'reserve' if s.get('data/source_reserve', 0) else 'stream'}"),
        ("served since start  python / C / rust", f"{s.get('data/served_python', 0):.3f} / {s.get('data/served_c', 0):.3f} / {s.get('data/served_rust', 0):.3f}   target 0.5 / 0.35 / 0.15   dry {s.get('data/dry_python', 0)} / {s.get('data/dry_c', 0)} / {s.get('data/dry_rust', 0)}"),
        ("language shares  python / C / rust", f"{s.get('data/share_python', 0):.3f} / {s.get('data/share_c', 0):.3f} / {s.get('data/share_rust', 0):.3f}   target 0.5 / 0.35 / 0.15"),
        ("passes per language  python / C / rust", f"{s.get('data/epoch_python', 0)} / {s.get('data/epoch_c', 0)} / {s.get('data/epoch_rust', 0)}"),
        ("stream errors so far", f"{s.get('data/stream_errors', 0)}"),
        ("last metric written", f"{s.get('t', '-')}"),
        ("MLflow", f"http://127.0.0.1:5020   run {r.get('run_id', '-')} in {r.get('experiment', '-')}"),
    ]
    trs = "".join(f"<tr><th>{html.escape(k)}</th><td>{html.escape(str(v))}</td></tr>" for k, v in rows)
    log = html.escape("\n".join(tail(OUT / "train.log", 14)))
    led = html.escape("\n".join(tail(LEDGER, 8))) or "(empty: the reserve has never been used)"
    night_dir = OUT.parent / "codec_v2_ab"
    night = ""
    if (night_dir / "NIGHT_REPORT.txt").exists():          # the night of 5 to 6 December: what happened, for the morning
        night = ('<h2 style="font-size:17px;color:#d7dce3">the night of 5 to 6 December: the test on a copy, what happened</h2>'
                 f'<pre>{html.escape((night_dir / "NIGHT_REPORT.txt").read_text().strip())}</pre>')
    elif (night_dir / "NIGHT_ON").exists():
        night = ('<h2 style="font-size:17px;color:#d7dce3">the night supervisor is at work (test on a copy, then the relaunch)</h2>'
                 f'<pre>{html.escape(chr(10).join(tail(night_dir / "night.log", 16)))}</pre>')
    return f"""<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="10">
<title>codebook v2</title><style>body{{background:#0f1115;color:#d7dce3;font:15px/1.45 system-ui;margin:24px}}
th{{text-align:left;color:#8b95a5;font-weight:500;padding:3px 18px 3px 0;white-space:nowrap}}td{{padding:3px 0}}
table{{border-collapse:collapse;margin-bottom:18px}}pre{{background:#171a21;padding:12px;white-space:pre-wrap;font-size:13px}}
h2{{font-size:15px;color:#8b95a5;margin:14px 0 4px}}</style>
<h1 style="font-size:20px;margin:0 0 14px">Codebook v2 training</h1>
{night}
<table>{trs}</table><h2>trainer log</h2><pre>{log}</pre><h2>reserve ledger (the 20 GB is touched only on a network issue)</h2><pre>{led}</pre>
<p style="color:#8b95a5">{time.strftime('%Y-%m-%d %H:%M:%S')}  |  stop: scripts/codec_v2_ctl.sh stop  |  resume: scripts/codec_v2_ctl.sh resume</p>"""


class H(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        b = page().encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def log_message(self, *_a):  # noqa: D102
        pass


if __name__ == "__main__":
    HTTPServer(("127.0.0.1", 8768), H).serve_forever()
