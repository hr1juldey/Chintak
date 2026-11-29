"""Mined nib SFT corpus driver (Task 2.6).

Famous test-rich Python repos -> clone -> mine_repo (existing g1v miner:
gh API + git fallback) -> episode_ok structural filter (src/mine_nib.py) ->
leak-guarded data/nib_sft/episodes.jsonl. Target: the user's 10-12k
candidate funnel (structurally valid); F2P audit verification is the
separate downstream stage (D9 lesson: unaudited episodes are TRAINING food
only — never eval).

Usage:
  uv run python scripts/mine_nib_episodes.py --repos all [--limit-per-repo 200]
  uv run python scripts/mine_nib_episodes.py --repos rich --limit-per-repo 20  # smoke
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "data" / "nib_sft"
REPOS_DIR = ROOT / "data" / "repos"


def clone(slug: str) -> Path:
    name = slug.split("/")[1]
    dest = REPOS_DIR / name
    if dest.exists():
        return dest
    subprocess.run(["git", "clone", "--quiet",
                    f"https://github.com/{slug}.git", str(dest)],
                   check=True, timeout=1800)
    print(f"cloned {slug}", flush=True)
    return dest


def resolve_repos(arg: str) -> list[str]:
    """'all' -> static REPOS; short names filter it; full owner/name slugs
    (the discovery pool) extend beyond the static list — the path to the
    user's 200k-episode target."""
    from src.mine_nib import REPOS
    if arg == "all":
        return list(REPOS)
    toks = arg.split(",")
    full = [t for t in toks if "/" in t]
    want = {t for t in toks if "/" not in t}
    return [r for r in REPOS if r.split("/")[1] in want] + full


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos", default="all",
                    help="'all' or comma-separated short names")
    ap.add_argument("--limit-per-repo", type=int, default=200)
    ap.add_argument("--year-slices", action="store_true",
                    help="query each year of the era window separately "
                         "(bypasses the ~1000/query search cap)")
    args = ap.parse_args()

    from src.episodes import load_episodes
    from src.mine_nib import REPOS, episode_ok
    from src.miner import mine_repo
    from transformers import GPT2TokenizerFast
    tok = GPT2TokenizerFast.from_pretrained("gpt2")

    # leak law: every dev/eval key is banned from the new corpus
    banned = set()
    for f in sorted((ROOT / "data" / "episodes").glob("*.jsonl")):
        for e in load_episodes(f):
            banned.add((e.repo, e.pr_number))
    print(f"banned (dev/eval) keys: {len(banned)}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    repos = resolve_repos(args.repos)

    out_path = OUT / "episodes.jsonl"
    seen = set()
    if out_path.exists():                       # resumable: skip mined keys
        for line in out_path.read_text().splitlines():
            try:
                d = json.loads(line)
                seen.add((d["repo"], d["pr"]))
            except Exception:
                pass
    stats, n_total, n_new = {}, 0, 0
    with open(out_path, "a") as out:
        for slug in repos:
            name = slug.split("/")[1]
            try:
                repo = clone(slug)
                if args.year_slices:
                    eps = []
                    for yr in range(2019, 2024):
                        eps += mine_repo(repo, slug,
                                         limit=args.limit_per_repo, year=yr)
                else:
                    eps = mine_repo(repo, slug, limit=args.limit_per_repo)
            except Exception as ex:
                print(f"MINE-FAIL {slug}: {str(ex)[:160]}", flush=True)
                stats[name] = {"error": str(ex)[:160]}
                continue
            kept = 0
            for ep in eps:
                n_total += 1
                key = (ep.repo, ep.pr_number)
                if key in seen or key in banned:
                    continue
                ok, _why = episode_ok(ep, tok, banned)
                if not ok:
                    continue
                out.write(json.dumps({
                    "repo": ep.repo, "pr": ep.pr_number,
                    "merged_at": ep.merged_at,
                    "task_text": ep.task_text,
                    "hunks": [{"path": h.path, "old_start": h.old_start,
                               "old_lines": h.old_lines,
                               "new_lines": h.new_lines}
                              for h in ep.hunks],
                    "f2p_nodes": ep.f2p_nodes, "f2p_files": ep.f2p_files,
                    "sha_base": ep.sha_base, "sha_merge": ep.sha_merge,
                }) + "\n")
                seen.add(key)
                kept += 1
                n_new += 1
            stats[name] = {"mined": len(eps), "kept": kept}
            print(f"{name}: mined {len(eps)}, kept {kept} "
                  f"(total new {n_new})", flush=True)
            out.flush()

    (OUT / "manifest.json").write_text(json.dumps(
        {"repos": stats, "total_new": n_new, "banned_keys": len(banned),
         "limit_per_repo": args.limit_per_repo}, indent=2))
    print(json.dumps({"total_new": n_new, "repos": len(stats)}), flush=True)


if __name__ == "__main__":
    main()
