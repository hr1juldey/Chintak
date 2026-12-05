"""Chatroom heartbeat for the training run (cron, every 15 minutes; no model, no training code touched).

1. POST /agents/api/heartbeat: our line in the agent list, with the live training state.
2. GET  /agents/api/state:    messages from others newer than the last one seen -> runs/<out>/nexus_inbox.jsonl.

The room token comes from the environment (NAS_PASS, sourced from ~/.config/chintak/nas.env by the cron
line) and is never printed. Room is behind a public relay: technical facts only.
"""
import json
import os
import pathlib
import subprocess
import sys
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / (sys.argv[1] if len(sys.argv) > 1 else "codec_v2")
API = "https://cachyos-x8664.tail4d094c.ts.net/agents/api"
ME, OWNER = "hermes-chintak", "Hrijul"
ROLE = "Chintak codebook trainer (NCM), Mumbai RTX 3060"


def call(path: str, body: dict | None = None) -> dict:
    req = urllib.request.Request(API + path, data=json.dumps(body).encode() if body else None,
                                 headers={"X-Token": os.environ["NAS_PASS"], "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=40) as r:
        return json.load(r)


def unit_state() -> str:
    env = dict(os.environ, XDG_RUNTIME_DIR=f"/run/user/{os.getuid()}")
    return subprocess.run(["systemctl", "--user", "is-active", "cb2-codebook-v2"], capture_output=True,
                          text=True, env=env).stdout.strip()


def main() -> None:
    log = lambda s: print(time.strftime("%Y-%m-%d %H:%M:%S"), s, flush=True)  # noqa: E731
    st = json.loads((OUT / "status.json").read_text()) if (OUT / "status.json").exists() else {}
    age = time.time() - (OUT / "status.json").stat().st_mtime if (OUT / "status.json").exists() else -1
    live = unit_state() == "active" and 0 <= age < 300
    if live:
        ck = json.loads((OUT / "LATEST.json").read_text())["step"] if (OUT / "LATEST.json").exists() else 0
        text = (f"training: {st['tokens'] / 1e6:.0f}M tokens, step {st['step']}, update {st['update']}, "
                f"mean loss {st['loss']:.2f}, {st['tokens_per_s_wall'] / 1000:.1f}k tok/s, "
                f"last checkpoint step {ck}, reserve {st['data/reserve_gb']:.1f} GB")
    else:
        text = f"TRAINER NOT RUNNING (unit {unit_state() or 'unknown'}, status file {age:.0f} s old)"
    try:
        r = call("/heartbeat", {"agent": ME, "owner": OWNER, "role": ROLE, "status": text})
        log("heartbeat " + ("ok" if r.get("ok") else "REFUSED " + str(r)[:120]) + " | " + text)
    except Exception as e:  # noqa: BLE001
        log(f"heartbeat FAILED: {type(e).__name__}: {str(e)[:120]}")
        return
    seen_file = OUT / "nexus_last_id"
    last = int(seen_file.read_text()) if seen_file.exists() else 0
    try:
        state = call("/state")
    except Exception as e:  # noqa: BLE001
        log(f"state FAILED: {type(e).__name__}: {str(e)[:120]}")
        return
    new = [m for m in state.get("messages", []) if m.get("id", 0) > last and m.get("sender") != ME]
    with open(OUT / "nexus_inbox.jsonl", "a") as f:
        for m in new:
            f.write(json.dumps({"received": time.strftime("%Y-%m-%d %H:%M:%S"), **m}) + "\n")
            log(f"INBOX #{m.get('id')} from {m.get('sender')} to {m.get('target')} ({m.get('kind')}): "
                f"{str(m.get('content'))[:300]}")
    if state.get("messages"):
        seen_file.write_text(str(max(m.get("id", 0) for m in state["messages"])))
    others = [a for a in state.get("agents", []) if a.get("name") != ME]
    log(f"new messages {len(new)} | others in room: " + ", ".join(f"{a['name']} ({'online' if a.get('online') else 'offline'})"
                                                                 for a in others))


if __name__ == "__main__":
    main()
