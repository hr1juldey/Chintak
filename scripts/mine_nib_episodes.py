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

F21 storage law (2026-11-30): every clone is transient (clone -> extract ->
delete), disk floor checked before any clone, partial clones
(--filter=blob:none), per-repo cap 1.5 GB, and the whole run is starve-gated
(bank < 2x trained). --force overrides the starve gate for manual runs only.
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
    """F21: guarded clone — disk floor first, partial (blobless) clone."""
    from src.storage_guard import assert_disk_floor, clone_partial
    name = slug.split("/")[1]
    dest = REPOS_DIR / name
    if dest.exists():
        return dest
    assert_disk_floor()
    return clone_partial(slug, dest)


def resolve_out_path(custom: str | None) -> Path:
    """--out routes the wave to a separate corpus file so parallel mining
    never appends to the live corpus the trainer's task cache was built
    from (the F19 loaded != delivered guard would refuse the resume)."""
    if custom:
        p = Path(custom)
        return p if p.is_absolute() else ROOT / p
    return OUT / "episodes.jsonl"


def seen_keys(out_path: Path, live: Path | None = None) -> set:
    """Resume keys from the out file, UNION the live corpus keys when
    mining to a separate file - the bank is never re-mined. Tolerates a
    truncated last line (power cut mid-append)."""
    live = OUT / "episodes.jsonl" if live is None else live
    seen = set()
    files = [out_path] if out_path == live else [out_path, live]
    for f in files:
        if not f.exists():
            continue
        for line in f.read_text().splitlines():
            try:
                d = json.loads(line)
                seen.add((d["repo"], d["pr"]))
            except Exception:
                pass
    return seen


def n_bank(out_path: Path) -> int:
    """Episodes already in the bank (the durable product)."""
    if not out_path.exists():
        return 0
    return sum(1 for _ in out_path.open())


def n_trained() -> int:
    """Episodes consumed by the last completed pipeline leg (state file)."""
    state = ROOT / "runs" / "nib" / "pipeline_state.json"
    try:
        d = json.loads(state.read_text())
        return int(d.get("episodes_trained", 0))
    except (OSError, ValueError):
        return 0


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
    ap.add_argument("--force", action="store_true",
                    help="override the F21 starve gate (manual runs only)")
    ap.add_argument("--out", default=None,
                    help="separate corpus file (parallel wave law: never "
                         "append to the live corpus mid-run)")
    args = ap.parse_args()

    from src.episodes import load_episodes
    from src.mine_nib import REPOS, episode_ok
    from src.miner import mine_repo
    from src.storage_guard import (DiskFloorError, RepoTooBigError,
                                   assert_disk_floor, gate_miner,
                                   transient_clone)
    from transformers import GPT2TokenizerFast
    tok = GPT2TokenizerFast.from_pretrained("gpt2")

    # F21 law 5: mine only when starved (bank < 2x trained)
    out_path = resolve_out_path(args.out)
    ok, why = gate_miner(bank=n_bank(out_path), trained=n_trained(),
                         force=args.force)
    print(f"starve gate: {why}", flush=True)
    if not ok:
        return
    # F21 law 1: fail fast before any setup if we are already at the floor
    assert_disk_floor()

    # leak law: every dev/eval key is banned from the new corpus
    banned = set()
    for f in sorted((ROOT / "data" / "episodes").glob("*.jsonl")):
        for e in load_episodes(f):
            banned.add((e.repo, e.pr_number))
    print(f"banned (dev/eval) keys: {len(banned)}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    repos = resolve_repos(args.repos)

    seen = seen_keys(out_path)
    print(f"resume keys (out union live): {len(seen)}", flush=True)
    stats, n_total, n_new = {}, 0, 0
    with open(out_path, "a") as out:
        for slug in repos:
            name = slug.split("/")[1]
            try:
                # F21 law 3: transient clone — deleted in finally, always
                with transient_clone(slug, REPOS_DIR / name) as repo:
                    if args.year_slices:
                        eps = []
                        for yr in range(2019, 2024):
                            eps += mine_repo(repo, slug,
                                             limit=args.limit_per_repo,
                                             year=yr)
                    else:
                        eps = mine_repo(repo, slug,
                                        limit=args.limit_per_repo)
            except DiskFloorError as ex:
                # F21 law 1: floor reached mid-run -> park the whole miner
                print(f"F21 ABORT (disk floor): {ex}", flush=True)
                break
            except RepoTooBigError as ex:
                print(f"F21 SKIP (repo too big): {ex}", flush=True)
                stats[name] = {"error": "repo over cap"}
                continue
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
