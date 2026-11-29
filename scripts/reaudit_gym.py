"""Gym enrichment (user directive 2026-11-29): re-audit the broken answer keys.

D9/F16 debt: 78 stale records (gold_f2p exit=4 — even the human gold edit
fails the recorded nodes) + 465 records without a venv field. Each gets a
fresh honest audit via audit_episode (era-venv ladder, gold apply, node-level
F2P). Stale-first ordering. Fully resumable: re-running re-scans and only
broken records remain in the queue. Runs on CPU parallel to GPU training.

Usage:
  uv run python scripts/reaudit_gym.py [--workers 3] [--limit N]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.audit import AUDIT_DIR  # noqa: E402
from src.episodes import load_episodes  # noqa: E402

LOG = ROOT / "runs" / "gym_repair.log"


def broken_records():
    eps = {}
    for f in sorted((ROOT / "data" / "episodes").glob("*.jsonl")):
        for e in load_episodes(f):
            eps[(e.repo, e.pr_number)] = e
    stale, no_venv = [], []
    for p in sorted(AUDIT_DIR.glob("*.json")):
        try:
            r = json.loads(p.read_text())
        except Exception:
            continue
        key = (r.get("repo"), r.get("pr"))
        if key not in eps:
            continue
        g = r.get("gold_f2p")
        gold_ok = isinstance(g, dict) and g.get("exit") == 0
        if not gold_ok:
            stale.append((str(ROOT / "data" / "repos" / key[0]),
                          eps[key].to_dict()))
        elif not r.get("venv"):
            no_venv.append((str(ROOT / "data" / "repos" / key[0]),
                            eps[key].to_dict()))
    return stale, no_venv


def _one(args):
    from src.audit import audit_episode
    repo_dir, ep_dict = args
    t0 = time.time()
    try:
        out = audit_episode(Path(repo_dir), _ep(ep_dict))
        g = out.get("gold_f2p", {})
        return (f"{out.get('repo')}#{out.get('pr')} "
                f"gold_exit={g.get('exit')} venv={bool(out.get('venv'))} "
                f"{time.time() - t0:.0f}s")
    except Exception as e:
        return f"ERROR {e.__class__.__name__}: {str(e)[:120]}"


def _ep(d: dict):
    from src.episodes import Episode
    return Episode.from_dict(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    stale, no_venv = broken_records()
    queue = stale + no_venv
    print(f"repair queue: stale={len(stale)} no-venv={len(no_venv)} "
          f"total={len(queue)}", flush=True)
    with open(LOG, "a") as lf:
        lf.write(f"{time.strftime('%F %T')} queue stale={len(stale)} "
                 f"no_venv={len(no_venv)}\n")
    if args.limit:
        queue = queue[: args.limit]
    with Pool(args.workers) as pool:
        for line in pool.imap_unordered(_one, queue):
            print(line, flush=True)
            with open(LOG, "a") as lf:
                lf.write(line + "\n")
    print("REPAIR PASS DONE — re-run to continue the remaining queue",
          flush=True)


if __name__ == "__main__":
    main()
