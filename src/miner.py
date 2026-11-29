"""PR-episode miner (GYM_DESIGN §2 + overnight amendment).

Primary path: gh CLI (cached). Fallback: pure-git merge-commit mining —
no API, no review comments, rounds from the commit log.
Window: mergedAt ∈ [2019-06-01, 2023-12-31]; PR must touch >= 1 test file,
<= 10 files, <= 20000 diff chars (all predetermined).
"""
from __future__ import annotations
import json
import re
import subprocess
import time
from pathlib import Path

from src.episodes import Episode, Hunk, Round

ROOT = Path(__file__).resolve().parents[1]
GH_CACHE = ROOT / "data" / "gh_cache"
WINDOW = ("2019-06-01", "2023-12-31")
MAX_FILES, MAX_DIFF = 10, 20000
TEST_RE = re.compile(r"(^|/)(tests?|testing)/|(^|/)(test_[^/]+|[^/]+_test)\.py$")


def _git(repo: Path, *args: str) -> str:
    p = subprocess.run(["git", "-C", str(repo), *args], capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(
            f"git {args[:2]} failed: {p.stderr.decode(errors='replace')[-300:]}")
    return p.stdout.decode(errors="replace")   # repo history can be non-UTF-8


def _gh(args: list[str], retries: int = 3) -> str:
    for i in range(retries):
        p = subprocess.run(["gh", *args], capture_output=True, text=True)
        if p.returncode == 0:
            return p.stdout
        time.sleep(2 ** i * 3)
    raise RuntimeError(f"gh failed: {' '.join(args[:4])} :: {p.stderr[:200]}")


def _pr_list_args(limit: int, year: int | None = None) -> list[str]:
    """F18 fix (re-applied after being lost in a concurrent commit): gh pr
    list must SEARCH the era window, else the newest merged PRs (post-2023
    for active repos) leave the 2019-2023 window empty. Cache key carries
    the limit (+year when sliced) so deep waves don't reuse shallow lists.
    Year slicing bypasses the search API's ~1000-results-per-query cap."""
    lo, hi = ((f"{year}-01-01", f"{year}-12-31") if year
              else (WINDOW[0], WINDOW[1]))
    return ["pr", "list", "-R", "{slug}", "--state", "merged",
            "--search", f"merged:{lo}..{hi}",
            "--limit", str(limit),
            "--json", "number,title,body,mergeCommit,mergedAt"]


def gh_cached(kind: str, slug: str, limit: int, year: int | None = None
              ) -> list | dict:
    GH_CACHE.mkdir(parents=True, exist_ok=True)
    if kind == "pr_list":
        suffix = f"win{limit}" + (f"_{year}" if year else "")
        path = GH_CACHE / f"{slug.replace('/', '__')}_prlist_{suffix}.json"
        if path.exists():
            return json.loads(path.read_text())
        argv = [a.replace("{slug}", slug) for a in _pr_list_args(limit, year)]
        data = json.loads(_gh(argv))
        path.write_text(json.dumps(data))
        return data
    path = GH_CACHE / f"{slug.replace('/', '__')}_{kind}.json"
    if path.exists():
        return json.loads(path.read_text())
    if kind == "pr_reviews":
        out = _gh(["pr", "view", str(limit), "-R", slug,
                   "--json", "reviews,comments"])
        data = json.loads(out)
    else:
        raise ValueError(kind)
    path.write_text(json.dumps(data))
    return data


def parse_hunks(diff: str) -> list[Hunk]:
    hunks, path, cur = [], None, None
    for line in diff.splitlines():
        if line.startswith("diff --git "):
            if cur:                     # BUG FIX 2026-11-27: a pending hunk was
                hunks.append(cur)       # silently DROPPED at every file boundary
            cur = None
            path = line.split(" b/")[-1].strip()
        elif line.startswith("@@"):
            if cur:
                hunks.append(cur)
            m = re.match(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", line)
            if m is None:                      # malformed hunk header — skip
                continue
            cur = Hunk(path=path, old_start=int(m.group(1)))
        elif cur is not None and line[:1] in "+- ":
            if line[:1] == "+":
                cur.new_lines.append(line[1:])
            elif line[:1] == "-":
                cur.old_lines.append(line[1:])
            else:
                cur.old_lines.append(line[1:])
                cur.new_lines.append(line[1:])
    if cur:
        hunks.append(cur)
    return hunks


def test_nodes(hunks: list, test_re) -> list[str]:
    """Per-node F2P ids (SWE-bench protocol): test names changed/added by the PR."""
    nodes = []
    for h in hunks:
        if not test_re.search(h.path) or not h.path.endswith(".py"):
            continue
        for line in h.new_lines + h.old_lines:
            m = re.match(r"\s*(?:async\s+)?def\s+(test_\w+)", line)
            if m:
                node = f"{h.path}::{m.group(1)}"
                if node not in nodes:
                    nodes.append(node)
    return nodes


def build_episode(repo: Path, slug: str, pr: dict, reviews: dict) -> Episode | None:
    sha = (pr.get("mergeCommit") or {}).get("oid")
    merged_at = (pr.get("mergedAt") or "")[:10]
    if not sha or not merged_at:
        return None
    if not (WINDOW[0] <= merged_at <= WINDOW[1]):
        return None
    base = _git(repo, "rev-parse", sha + "^1").strip()
    diff = _git(repo, "diff", base, sha)
    files = _git(repo, "diff", "--name-only", base, sha).splitlines()
    if not files or len(files) > MAX_FILES or len(diff) > MAX_DIFF:
        return None
    if not any(TEST_RE.search(f) for f in files):
        return None
    hunks = [h for h in parse_hunks(diff) if h.path.endswith(".py")]
    if not hunks:
        return None
    f2p = sorted({h.path for h in hunks if TEST_RE.search(h.path)})
    nodes = test_nodes(hunks, TEST_RE)
    other_tests = [f for f in _git(repo, "ls-tree", "-r", "--name-only", base).splitlines()
                   if TEST_RE.search(f) and f not in f2p]
    p2p = other_tests[:5]
    commits = _git(repo, "log", "--format=%H%x1f%s", f"{base}..{sha}").splitlines()
    rounds = []
    for c in commits:
        sha_c, msg = (c.split("\x1f", 1) + [""])[:2]
        rounds.append(Round(sha=sha_c, message=msg))
    comments = []
    for r in (reviews.get("reviews") or []):
        if r.get("body"):
            comments.append(r["body"][:500])
    for c in (reviews.get("comments") or []):
        if c.get("body"):
            comments.append(c["body"][:500])
    rounds[0].review_comments = comments[:10] if rounds else comments[:10]
    context = []
    for h in hunks[:4]:
        try:
            src = _git(repo, "show", f"{base}:{h.path}")
        except RuntimeError:
            src = ""
        context.append({"path": h.path, "snippet": src[:800]})
    return Episode(
        repo=slug.split("/")[-1], pr_number=pr["number"], sha_base=base,
        sha_merge=sha, merged_at=merged_at,
        task_text=(pr.get("title", "") + "\n" + (pr.get("body") or "")[:1500]),
        rules=[], context=context, hunks=hunks, rounds=rounds,
        gold_diff=diff, f2p_files=f2p, f2p_nodes=nodes, p2p_files=p2p)


def mine_repo(repo: Path, slug: str, limit: int = 120,
              year: int | None = None) -> list[Episode]:
    prs = gh_cached("pr_list", slug, 800, year)
    prs = [p for p in prs if WINDOW[0] <= (p.get("mergedAt") or "")[:10] <= WINDOW[1]]
    prs.sort(key=lambda p: p.get("mergedAt") or "", reverse=True)
    prs = prs[:limit]
    eps = []
    for pr in prs:
        try:
            reviews = gh_cached("pr_reviews", slug, pr["number"])
        except RuntimeError:
            reviews = {}
        try:
            ep = build_episode(repo, slug, pr, reviews)
        except RuntimeError:
            ep = None
        except Exception as e:                 # malformed diff/parse — skip PR
            ep = None
        if ep:
            eps.append(ep)
    return eps


def mine_repo_git_fallback(repo: Path, slug: str | None = None, limit: int = 120) -> list[Episode]:
    """Fallback: pure-git merge-commit mining — no gh, no review comments."""
    name = slug.split("/")[-1] if slug else repo.name
    log = _git(repo, "log", "--merges", "--format=%H%x1f%aI%x1f%s",
               f"--since={WINDOW[0]}", f"--until={WINDOW[1]}")
    eps = []
    for line in log.splitlines():
        parts = line.split("\x1f")
        if len(parts) < 3:
            continue
        sha, merged_at, subj = parts[0], parts[1][:10], parts[2]
        m = re.search(r"Merge pull request #(\d+)", subj)
        pr_number = int(m.group(1)) if m else 0
        if not pr_number:
            continue
        pr = {"number": pr_number, "title": subj, "body": "",
              "mergeCommit": {"oid": sha}, "mergedAt": merged_at}
        try:
            ep = build_episode(repo, f"git/{name}", pr, {})
        except RuntimeError:
            ep = None
        if ep:
            eps.append(ep)
        if len(eps) >= limit:
            break
    return eps
