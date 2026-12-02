"""Fetch the canvas file for every episode whose repo is not on disk.

Ruling 0 (2026-12-02): hunk_split builds the code canvas with
`git -C data/repos/<repo> show <sha_base>:<path>`; only 6 of 583 repos
exist locally, so 95.7% of the corpus trained with an EMPTY canvas. This
script does NOT clone anything: it streams the one file each episode needs,
at the base commit, from raw.githubusercontent into a small cache

    data/base_files/<repo>/<sha_base>/<path>

which hunk_split reads when the repo is absent. Owners come from the
miner's gh_cache filenames (`<owner>__<repo>_prlist_*.json`). The hunk
choice mirrors hunk_split (non-test, single-hunk file preferred) so the
fetched file is exactly the one the canvas is built from.

    uv run python scripts/fetch_base_files.py --workers 8
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.miner import TEST_RE  # noqa: E402

CACHE_DIR = ROOT / "data" / "base_files"
RAW = "https://raw.githubusercontent.com/{owner}/{repo}/{sha}/{path}"
UA = {"User-Agent": "chintak-canvas-fetch/1.0 (research; contact: hr1juldey)"}


def pick_hunk(ep_hunks):
    """Same choice as scripts/bench_base.hunk_split: first non-test hunk in
    a file with exactly one hunk; else the first non-test hunk."""
    per_file: dict[str, int] = {}
    for h in ep_hunks:
        per_file[h["path"]] = per_file.get(h["path"], 0) + 1
    h = next((h for h in ep_hunks
              if not TEST_RE.search(h["path"]) and per_file[h["path"]] == 1), None)
    if h is None:
        h = next((h for h in ep_hunks if not TEST_RE.search(h["path"])), None)
    return h


def owner_map(gh_cache: Path) -> dict[str, set[str]]:
    owners: dict[str, set[str]] = {}
    pat = re.compile(r"^(.+?)__(.+?)_prlist")
    for f in gh_cache.iterdir():
        m = pat.match(f.name)
        if m:
            owners.setdefault(m.group(2), set()).add(m.group(1))
    return owners


def safe_dest(repo: str, sha: str, path: str) -> Path | None:
    if ".." in path.split("/") or path.startswith("/"):
        return None
    return CACHE_DIR / repo / sha / path


def fetch_one(owner: str, repo: str, sha: str, path: str, dest: Path,
              timeout: int = 30) -> str:
    if dest.exists() and dest.stat().st_size > 0:
        return "cached"
    url = RAW.format(owner=owner, repo=repo, sha=sha,
                     path=urllib.parse.quote(path))   # spaces, unicode, '#'
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = r.read()
            if not data:
                return "empty"
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(data)
            tmp.replace(dest)
            return "fetched"
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return "404"
            if e.code in (403, 429):
                time.sleep(5 * (attempt + 1))
                continue
            return f"http{e.code}"
        except Exception as e:  # network hiccups
            if attempt == 2:
                return f"err:{type(e).__name__}"
            time.sleep(2 * (attempt + 1))
    return "err:retries"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", nargs="+",
                    default=["data/episodes/*.jsonl", "data/nib_sft/episodes.jsonl"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    import glob
    owners = owner_map(ROOT / "data" / "gh_cache")
    on_disk = set(p.name for p in (ROOT / "data" / "repos").iterdir())
    jobs, no_owner, ambiguous, already = {}, {}, {}, 0
    for pat in a.episodes:
        for f in sorted(glob.glob(str(ROOT / pat))):
            for line in open(f):
                if not line.strip():
                    continue
                ep = json.loads(line)
                if ep["repo"] in on_disk:
                    already += 1
                    continue
                h = pick_hunk(ep["hunks"])
                if h is None:
                    continue
                key = (ep["repo"], ep["sha_base"], h["path"])
                if key in jobs:
                    continue
                ow = owners.get(ep["repo"], set())
                if len(ow) != 1:
                    (ambiguous if len(ow) > 1 else no_owner)[ep["repo"]] = sorted(ow)
                    continue
                dest = safe_dest(*key)
                if dest is None:
                    continue
                jobs[key] = (next(iter(ow)), dest)

    print(f"episodes with repo on disk (canvas already real): {already}")
    print(f"files to fetch: {len(jobs)} | repos without owner: {len(no_owner)} "
          f"{list(no_owner)[:5]} | ambiguous: {len(ambiguous)} {ambiguous}")
    if a.dry_run:
        return

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    missing = CACHE_DIR / "_missing.jsonl"
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=a.workers) as ex, open(missing, "a") as miss:
        futs = {ex.submit(fetch_one, ow, repo, sha, path, dest): (repo, sha, path)
                for (repo, sha, path), (ow, dest) in jobs.items()}
        for i, fut in enumerate(as_completed(futs), 1):
            repo, sha, path = futs[fut]
            status = fut.result()
            counts[status] = counts.get(status, 0) + 1
            if status in ("404", "empty") or status.startswith(("http", "err")):
                miss.write(json.dumps({"repo": repo, "sha": sha, "path": path,
                                       "status": status}) + "\n")
            if i % 500 == 0:
                print(f"  {i}/{len(jobs)} {counts} {time.time() - t0:.0f}s", flush=True)
    covered = counts.get("fetched", 0) + counts.get("cached", 0)
    print(f"DONE {time.time() - t0:.0f}s: {counts} | files present {covered}/{len(jobs)}")


if __name__ == "__main__":
    main()
