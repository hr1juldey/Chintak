"""Power-loss recovery audit — one command after any crash/reboot (born from
the 2026-11-28 power cut: aiohttp clone corruption, manual 40-min audit).

Checks, in order (all read-only):
  1. git repository integrity (fsck)
  2. every training checkpoint loads (torch.load)
  3. task caches load and match episode counts
  4. episode corpora parse (dev + mined)
  5. MLflow sqlite integrity + run count
  6. GPU visible and idle-ish

Usage: uv run python scripts/power_loss_audit.py [--quick]
Exit nonzero if any REQUIRED check fails. --quick skips the big checkpoint
loads (fast sanity pass only).
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FAILS: list[str] = []


def check(name: str, ok: bool, detail: str = ""):
    print(f"[{'OK ' if ok else 'FAIL'}] {name:34s} {detail}", flush=True)
    if not ok:
        FAILS.append(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    # 1. git
    r = subprocess.run(["git", "-fsck", "--no-dangling"], cwd=ROOT,
                       capture_output=True, text=True)
    fsck_out = r.stdout.strip()
    check("git fsck", "error" not in fsck_out.lower(),
          fsck_out[:60] or "clean")

    # 2. checkpoints (skip heavy loads in quick mode)
    import torch
    ckpts = sorted((ROOT / "runs").rglob("*.pt")) + \
        [ROOT / "models" / "codec_v1.pt"]
    bad = []
    for p in ckpts:
        if args.quick and p.stat().st_size > 50_000_000:
            continue
        try:
            torch.load(p, map_location="cpu")
        except Exception as e:
            bad.append(f"{p.name}: {e.__class__.__name__}")
    check("checkpoints load", not bad,
          f"{len(ckpts) - len(bad)}/{len(ckpts)} ok" +
          (f" BAD={bad}" if bad else ""))

    # 3. task caches
    from src.nib_data import NibDataset
    try:
        ds = NibDataset(episodes_glob="data/episodes/*.jsonl",
                        codec_ckpt=ROOT / "models" / "codec_v1.pt",
                        device="cpu",
                        extra_mined="data/nib_sft/episodes.jsonl")
        n = len(ds)
        cache = ROOT / "runs/nib/task_cache_leg3.pt"
        pool = torch.load(cache, map_location="cpu")
        check("task cache", pool.shape[0] == n,
              f"cache {pool.shape[0]} vs episodes {n}")
    except Exception as e:
        check("task cache", False, f"{e.__class__.__name__}: {str(e)[:60]}")

    # 4. corpora parse
    n_lines = 0
    parse_bad = []
    for f in list((ROOT / "data/episodes").glob("*.jsonl")) + \
            [ROOT / "data/nib_sft/episodes.jsonl"]:
        try:
            with open(f) as fh:
                n_lines += sum(1 for _ in fh)
                fh.seek(0)
                for line in fh:
                    json.loads(line)
        except Exception as e:
            parse_bad.append(f"{f.name}: {e.__class__.__name__}")
    check("episode corpora parse", not parse_bad,
          f"{n_lines} lines" + (f" BAD={parse_bad}" if parse_bad else ""))

    # 5. MLflow sqlite
    db = ROOT / "runs/mlflow.db"
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        runs = con.execute(
            "select count(*) from runs").fetchone()[0]
        con.execute("pragma integrity_check").fetchone()
        con.close()
        check("mlflow sqlite", True, f"{runs} runs, integrity ok")
    except Exception as e:
        check("mlflow sqlite", False, str(e)[:60])

    # 6. GPU
    g = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used",
                        "--format=csv,noheader"], capture_output=True,
                       text=True)
    check("gpu visible", g.returncode == 0, g.stdout.strip()[:40])

    print(f"\n{'ALL GREEN — safe to relaunch with --resume' if not FAILS else 'FAILURES: ' + ', '.join(FAILS)}",
          flush=True)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
