"""One bench episode in an isolated subprocess (crash containment).

bench_base.py orchestrates; this runs ONE (repo, pr): checkout, FIM-generate,
write middle, run F2P nodes, print one JSON line. Exit code != 0 => episode
error, parent records and continues.
"""
from __future__ import annotations
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import arena  # noqa: E402
from src.audit import _pytest  # noqa: E402
from src.episodes import load_episodes  # noqa: E402
from src.writer import load_writer, generate_middle  # noqa: E402


def find_episode(repo: str, pr: int):
    for f in sorted((ROOT / "data" / "episodes").glob("*.jsonl")):
        for e in load_episodes(f):
            if e.repo == repo and e.pr_number == pr:
                return e
    raise SystemExit(f"episode not found: {repo} {pr}")


def main():
    repo, pr = sys.argv[1], int(sys.argv[2])
    rec = json.loads((ROOT / "runs" / "overnight" / "audit" / f"{repo}_{pr}.json").read_text())
    ep = find_episode(repo, pr)
    venv = Path(rec.get("venv") or "")
    t0 = time.time()
    from scripts.bench_base import hunk_split, WORKROOT
    split = hunk_split(ep)
    if split is None:
        print(json.dumps({"repo": repo, "pr": pr, "skipped": "test_only"}))
        return
    path, prefix, gold, suffix = split
    model, tok = load_writer()
    gen = generate_middle(model, tok, prefix[-1500:], suffix[:1500])
    wd = WORKROOT / f"bench_{repo}_{pr}"
    try:
        arena.cleanup(ROOT / "data" / "repos" / repo, wd)
    except Exception:
        pass
    # canvas-holdout protocol: full gold applied, canvas reverted to base,
    # model's middle spliced; venv reinstalled editable from THIS workspace
    from scripts.bench_base import prepare_workspace
    p = prepare_workspace(ep, gen, wd, venv if venv.exists() else None)
    if p is None:
        print(json.dumps({"repo": repo, "pr": pr, "skipped": "workspace prep failed"}))
        return
    targets = ep.f2p_nodes or ep.f2p_files
    res = _pytest(venv, wd, targets) if venv else {"exit": -1, "err": "no venv"}
    print(json.dumps({"repo": repo, "pr": pr, "path": path,
                      "f2p_pass": res["exit"] == 0, "gen_chars": len(gen),
                      "gold_chars": len(gold),
                      "seconds": round(time.time() - t0, 1)}))
    try:
        arena.cleanup(ROOT / "data" / "repos" / repo, wd)
    except Exception:
        pass


if __name__ == "__main__":
    main()
