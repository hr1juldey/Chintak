"""Repo discovery for large-scale mining (user directive 2026-11-29: target
200k episodes — 65 hand-picked repos cannot reach it; discover instead).

gh search repos -> language:python, decent stars, not archived -> full slugs
ranked by stars, deduped against the static REPOS list and already-mined
repos, appended to data/nib_sft/repo_pool.jsonl (one slug per line).

Usage:
  uv run python scripts/discover_repos.py [--top 500] [--min-stars 300]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

POOL = ROOT / "data" / "nib_sft" / "repo_pool.jsonl"
DONE = ROOT / "data" / "nib_sft" / "mined_repos.txt"


def existing_short_names() -> set[str]:
    from src.mine_nib import REPOS
    names = {r.split("/")[1] for r in REPOS}
    if DONE.exists():
        names |= {l.strip().split("/")[1]
                  for l in DONE.read_text().splitlines() if l.strip()}
    return names


def pick_new(found: list[tuple[int, str]], have: set[str],
             known: set[str]) -> list[str]:
    """Pure dedupe for discovery: skip already-pooled slugs, static-REPOS
    collisions by short name, and short-name duplicates within the batch."""
    out, seen_short = [], set()
    for _stars, slug in sorted(found, reverse=True):
        short = slug.split("/")[1]
        if slug in have or short in known or short in seen_short:
            continue
        seen_short.add(short)
        out.append(slug)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=500)
    ap.add_argument("--min-stars", type=int, default=300)
    args = ap.parse_args()

    known = existing_short_names()
    # shard the star ranges so each query stays under the 1000-result cap
    bands = [(args.min_stars, 1000), (1000, 3000), (3000, 10000),
             (10000, 1000000)]
    found: list[tuple[int, str]] = []
    for lo, hi in bands:
        r = subprocess.run(
            ["gh", "search", "repos",
             f"stars:{lo}..{hi}", "--language=python", "--archived=false",
             "--sort=stars", "--limit", "1000", "--json",
             "stargazersCount,fullName,isFork"],
            capture_output=True, text=True, timeout=300)
        if r.returncode != 0:
            print(f"search band {lo}..{hi} failed: {r.stderr[:120]}",
                  flush=True)
            continue
        for it in json.loads(r.stdout):
            if it.get("isFork"):
                continue
            found.append((it["stargazersCount"], it["fullName"]))
    found.sort(reverse=True)
    POOL.parent.mkdir(parents=True, exist_ok=True)
    have = set()
    if POOL.exists():
        have = {l.strip() for l in POOL.read_text().splitlines() if l.strip()}
    new = pick_new(found, have, known)
    with open(POOL, "a") as f:
        for slug in new:
            f.write(slug + "\n")
        have |= set(new)
    print(json.dumps({"discovered": len(found), "new_added": len(new),
                      "pool_total": len(have),
                      "top": found[0] if found else None}), flush=True)


if __name__ == "__main__":
    main()
