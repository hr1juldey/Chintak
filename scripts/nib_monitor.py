#!/usr/bin/env python
"""Live monitor for the nib chain: http://localhost:8767 (auto-refresh 5 s).

Shows the GPU (nvidia-smi), the chain's stages with receipts, cache/training progress from the
stage logs, the supervisor log tail, the teacher's progress and the tmux sessions. Read-only.

  tmux new-session -d -s nib_monitor "/home/riju279/.local/bin/uv run python scripts/nib_monitor.py"
"""
from __future__ import annotations

import glob
import html
import json
import os
import subprocess
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "runs" / "nib_night"
STAGES = ["extract", "parse_yield", "split", "cache"]
ROUND_STAGES = ["train", "alarms", "exam", "verdict"]


def round_names() -> list[str]:
    d = R / "rounds"
    return sorted(p.name for p in d.iterdir() if p.is_dir()) if d.exists() else []
_cache = {"t": 0.0, "teacher": "?"}


def sh(cmd: str) -> str:
    try:
        return subprocess.check_output(cmd, shell=True, cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except subprocess.CalledProcessError:
        return ""


def teacher() -> str:
    if time.time() - _cache["t"] < 60:
        return _cache["teacher"]
    eps = req = 0
    for f in glob.glob(str(ROOT / "runs" / "api_usage_c*.json")):
        try:
            u = json.load(open(f))
            eps += int(u.get("episodes", 0))
            req += int(u.get("requests", 0))
        except Exception:  # noqa: BLE001
            pass
    _cache.update(t=time.time(), teacher=f"{eps} episodes written, {req} API requests")
    return _cache["teacher"]


def receipt(name: str, sub: str = ""):
    p = (R / sub / f"{name}.json") if sub else (R / "receipts" / f"{name}.json")
    return json.loads(p.read_text()) if p.exists() else None


def tail(path: Path, n: int = 6) -> str:
    if not path.exists():
        return ""
    return "\n".join([l for l in path.read_text(errors="replace").splitlines()[-n:] if "Loading weights" not in l])


def progress() -> str:
    states = R / "states"
    if states.exists():
        n = len(list(states.glob("*.pt")))
        total = (receipt("split") or {}).get("train_turns", 0)
        if total and not receipt("cache"):
            return f"cache: {n} / {total} states ({100 * n / total:.0f}%)"
        for rd in round_names():
            if receipt("cache") and not receipt("verdict", f"rounds/{rd}"):
                tr = R / "logs" / f"{rd}.train.log"
                ex = R / "logs" / f"{rd}.exam.log"
                if tr.exists() and not receipt("train", f"rounds/{rd}"):
                    return f"{rd} train: {tail(tr, 2)}"
                if ex.exists() and not receipt("exam", f"rounds/{rd}"):
                    return f"{rd} exam: {tail(ex, 2)}"
    return ""


def page() -> str:
    gpu = sh("nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader")
    apps = sh("nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader").replace("\n", "; ")
    rows = []
    for s in STAGES:
        r = receipt(s)
        if not r:
            rows.append(f"<tr class=pending><td>{s}</td><td>pending</td><td></td></tr>")
            continue
        cls = "done" if r.get("status") == "done" else "blocked"
        keys = {k: v for k, v in r.items() if isinstance(v, (int, float)) and k != "secs"}
        rows.append(f"<tr class={cls}><td>{s}</td><td>{html.escape(str(r.get('status')))}</td>"
                    f"<td>{html.escape(json.dumps(keys)[:260])}</td></tr>")
    for rd in round_names():
        for s in ROUND_STAGES:
            r = receipt(s, f"rounds/{rd}")
            if not r:
                rows.append(f"<tr class=pending><td>{rd}.{s}</td><td>pending</td><td></td></tr>")
                continue
            cls = "done" if r.get("status") == "done" else "blocked"
            keys = {k: v for k, v in r.items() if isinstance(v, (int, float)) and k != "secs"}
            if s == "exam":
                keys = {arm: v.get("pass") for arm, v in r.items() if isinstance(v, dict)}
            if s == "train":
                keys = {k: r.get(k) for k in ("layers", "params_m", "steps_run", "top1_l1", "top1_l2", "top1_l3", "top1_l4", "l1_exact", "zero_task_delta", "zero_top1_change", "zero_kl")}
            rows.append(f"<tr class={cls}><td>{rd}.{s}</td><td>{html.escape(str(r.get('status')))}</td>"
                        f"<td>{html.escape(json.dumps(keys)[:260])}</td></tr>")
    mp = R / "MORNING.md"                           # the morning report is the first thing on the page
    morning = (f"<details open><summary><b>MORNING.md</b> (latest verdict, written "
               f"{time.strftime('%H:%M', time.localtime(mp.stat().st_mtime))})</summary><pre>{html.escape(mp.read_text())}</pre></details>"
               if mp.exists() else "")
    return f"""<!doctype html><meta http-equiv="refresh" content="5"><title>nib chain</title>
<style>body{{font:14px/1.35 ui-monospace,Menlo,monospace;background:#0f1115;color:#d7dce3;margin:16px}}
h2{{font-size:15px;margin:14px 0 4px;color:#8b95a8}}table{{border-collapse:collapse}}td{{padding:2px 10px 2px 0;vertical-align:top}}
tr.done td:nth-child(2){{color:#5bd67f}} tr.blocked td:nth-child(2){{color:#e5534b}} tr.pending td:nth-child(2){{color:#8b95a8}}
pre{{background:#161a21;padding:8px;border-radius:6px;white-space:pre-wrap}} .gpu{{font-size:22px}}</style>
{morning}
<h2>GPU</h2><div class=gpu>{html.escape(gpu)}</div><div>{html.escape(apps)}</div>
<h2>chain (runs/nib_night)</h2><table>{''.join(rows)}</table><div>{html.escape(progress())}</div>
<h2>supervisor log</h2><pre>{html.escape(tail(R / 'logs' / 'supervisor.log', 8))}</pre>
<h2>teacher (glm-5.3-flash)</h2><div>{html.escape(teacher())}</div>
<h2>tmux</h2><div>{html.escape(sh('tmux ls 2>/dev/null | cut -d: -f1 | tr "\\n" " "'))}</div>
<div>load {html.escape(sh('cut -d" " -f1-3 /proc/loadavg'))} · {time.strftime('%H:%M:%S')} · MLflow <a href="http://localhost:5020">localhost:5020</a></div>"""


def live_run() -> None:
    """Once a minute: a `live.<date>` run in chintak.nib-night with the night's progress as metrics."""
    import sys
    sys.path.insert(0, str(ROOT))
    import mlflow
    from src.tracking import study_run
    states = R / "states"
    n_states = len(list(states.glob("*.pt"))) if states.exists() else 0
    total = (receipt("split") or {}).get("train_turns", 0) or 1
    gpu = sh("nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits").split(",")
    stage = ("cache" if not receipt("cache") else
             next((f"{rd}.{s}" for rd in round_names() for s in ROUND_STAGES if not receipt(s, f"rounds/{rd}")), "complete"))
    with study_run("night", f"live.{time.strftime('%Y-%m-%d')}", stage="live") as run:
        for k, v in {"states_cached": n_states, "cache_frac": n_states / total, "gpu_mem_mb": int(gpu[0] or 0),
                     "gpu_util": int(gpu[1] or 0), "stage_index": (0 if stage == "cache" else 1 + [f"{rd}.{s}" for rd in round_names() for s in ROUND_STAGES].index(stage)) if stage != "complete" else 99}.items():
            mlflow.log_metric(k, v, step=int(time.time() // 60))
        mlflow.set_tag("current_stage", stage)
        mlflow.set_tag("teacher", teacher())
        mlflow.set_tag("updated", time.strftime("%H:%M:%S"))


_last_live = {"t": 0.0}


class H(BaseHTTPRequestHandler):
    def log_message(self, fmt, *a):  # noqa: D401
        return

    def do_GET(self):
        if time.time() - _last_live["t"] > 60:
            _last_live["t"] = time.time()
            try:
                live_run()
            except Exception as e:  # noqa: BLE001  (the page must never die on tracking)
                print(f"live_run failed: {e}", flush=True)
        body = page().encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    print("nib monitor on http://localhost:8767", flush=True)
    ThreadingHTTPServer(("127.0.0.1", 8767), H).serve_forever()
