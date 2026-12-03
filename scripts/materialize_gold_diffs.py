#!/usr/bin/env python
"""Corpus enrichment (deterministic): materialize the GOLD DIFF of every nib_sft episode whose
repository exists in the clone-free bare cache (runs/func/cache/<owner>__<repo>.git).

Writes data/nib_sft/gold_diffs/<repo>__<pr>.diff  (unified diff of the NON-test hunks only,
sha_base -> sha_merge), skipping files that already exist. Never touches episodes.jsonl.
The verifier populates the bare cache as it runs, so re-run this periodically.

    uv run python scripts/materialize_gold_diffs.py [--workers 2]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.miner import TEST_RE  # noqa: E402

CACHE = ROOT / "runs" / "func" / "cache"
OUT = ROOT / "data" / "nib_sft" / "gold_diffs"


def repo_key(repo: str) -> str:
    """Bare cache name for a repo: the cache stores <owner>__<repo>.git; find by suffix."""
    hits = [p for p in CACHE.glob(f"*__{repo}.git")]
    return hits[0] if len(hits) == 1 else None


def one(ep: dict, gitdir: Path) -> str:
    out = OUT / f"{ep['repo']}__{ep['pr']}.diff"
    if out.exists() and out.stat().st_size > 0:
        return "skip"
    paths = [h["path"] for h in ep["hunks"] if not TEST_RE.search(h["path"])]
    if not paths:
        return "no_src_hunk"
    r = subprocess.run(["git", "--git-dir", str(gitdir), "diff", ep["sha_base"], ep["sha_merge"], "--", *paths],
                       capture_output=True, text=True, timeout=120)
    if r.returncode != 0 or not r.stdout.strip():
        return f"empty:{r.returncode}"
    out.write_text(r.stdout)
    return "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cache = {}
    for p in CACHE.glob("*.git"):
        cache[p.name.split("__", 1)[1][:-4]] = p
    jobs = []
    seen = set()
    for line in open(ROOT / "data" / "nib_sft" / "episodes.jsonl"):
        if not line.strip():
            continue
        ep = json.loads(line)
        g = cache.get(ep["repo"])
        if g is None or (ep["repo"], ep["pr"]) in seen:
            continue
        seen.add((ep["repo"], ep["pr"]))
        jobs.append((ep, g))
    print(f"bare cache repos: {len(cache)} | episodes coverable now: {len(jobs)}", flush=True)
    from collections import Counter
    c = Counter()
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for i, res in enumerate(ex.map(lambda j: one(*j), jobs), 1):
            c[res.split(":")[0]] += 1
            if i % 500 == 0:
                print(f"  {i}/{len(jobs)} {dict(c)}", flush=True)
    print(f"DONE {dict(c)}", flush=True)


if __name__ == "__main__":
    main()
