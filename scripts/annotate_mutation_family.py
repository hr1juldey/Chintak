"""Annotate mined episodes with a mutation-family label (sidecar).

Reads the episode jsonl files the bank already has, classifies each
episode's ``gold_diff`` with ``src.mutation_family``, and writes one JSON
line per episode to a sidecar keyed by (repo, pr_number). Never writes
into the episode files themselves: the trainer reads those.

    uv run python scripts/annotate_mutation_family.py \
        --episodes 'data/episodes/*.jsonl' --out data/mutation/families.jsonl
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.mutation_family import classify_mutation, families_for_diff  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", nargs="+", default=["data/episodes/*.jsonl"])
    ap.add_argument("--out", default="data/mutation/families.jsonl")
    a = ap.parse_args()

    files = sorted(f for pat in a.episodes for f in glob.glob(pat))
    if not files:
        sys.exit(f"no episode files matched {a.episodes}")
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    n = 0
    with out_path.open("w") as out:
        for f in files:
            for line in open(f):
                line = line.strip()
                if not line:
                    continue
                ep = json.loads(line)
                diff = ep.get("gold_diff") or ""
                fams = families_for_diff(diff)
                primary = fams[0] if fams else "other"
                counts[primary] += 1
                n += 1
                out.write(json.dumps({
                    "repo": ep.get("repo"), "pr_number": ep.get("pr_number"),
                    "mutation_family": primary, "mutation_families": fams,
                    "f2p_count": len(ep.get("f2p_nodes") or []),
                }) + "\n")
    print(f"wrote {n} rows -> {out_path}")
    for k, v in counts.most_common():
        print(f"  {k:16s} {v:6d}  {v / max(1, n):5.1%}")


if __name__ == "__main__":
    main()
