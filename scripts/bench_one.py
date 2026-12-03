"""One bench episode in an isolated subprocess (crash containment).

bench_base.py orchestrates; this runs ONE (repo, pr): checkout, FIM-generate,
write middle, run F2P nodes, print one JSON line. Exit code != 0 => episode
error, parent records and continues.
"""
from __future__ import annotations
import json
import os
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


def pick_gen(path, repo: str, pr: int, cond: str, k: int) -> str | None:
    """Candidate edit text from a generations JSONL (rollout_gens.py /
    dory_reference.py --save-gens). Missing -> None; duplicate -> error."""
    hits = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (r.get("repo") == repo and r.get("pr") == pr
                and r.get("cond") == cond and int(r.get("k", 0)) == int(k)):
            hits.append(r.get("text", ""))
    if len(hits) > 1:
        raise ValueError(f"duplicate candidate for {repo}#{pr} {cond} k={k}")
    return hits[0] if hits else None


def parse_ok(file: Path, path: str) -> bool | None:
    """Does the spliced canvas file still parse? None = not Python."""
    if not path.endswith(".py"):
        return None
    import ast
    try:
        ast.parse(file.read_text())
        return True
    except (SyntaxError, ValueError, UnicodeDecodeError):
        return False


def normalize_middle(cand: str, prefix: str, suffix: str) -> str:
    """Drop candidate lines that duplicate the boundary context (prefix
    tail / suffix head), compared on stripped text. Shape only: a wrong
    fix still fails the tests. Dory re-emits the `def` it completes and
    the line it flows into; 6 of 7 held-out candidates failed ast.parse
    on exactly that (09:50)."""
    if not cand.strip():
        return ""
    lines = cand.strip("\n").splitlines()
    pre = [l.strip() for l in prefix.splitlines() if l.strip()]
    suf = [l.strip() for l in suffix.splitlines() if l.strip()]
    for k in range(min(len(lines), len(pre), 4), 0, -1):
        if [l.strip() for l in lines[:k]] == pre[-k:]:
            lines = lines[k:]
            break
    for k in range(min(len(lines), len(suf), 4), 0, -1):
        if [l.strip() for l in lines[-k:]] == suf[:k]:
            lines = lines[:-k]
            break
    return "\n".join(lines).strip("\n")


from src.miner import TEST_RE  # noqa: E402


def main():
    repo, pr = sys.argv[1], int(sys.argv[2])
    gens, cond, k = (sys.argv[3], sys.argv[4], int(sys.argv[5])) if len(sys.argv) > 5 \
        else (None, None, 0)
    modes = set(sys.argv[6].split(",")) if len(sys.argv) > 6 else set()
    if gens == "none":                       # load-bearing calibration: no candidate
        gens = None
    rec = json.loads((ROOT / "runs" / "overnight" / "audit" / f"{repo}_{pr}.json").read_text())
    ep = find_episode(repo, pr)
    venv = Path(rec.get("venv") or "")
    # rec["venv"] is the venv PYTHON PATH (…/venvs/<repo>_<era>/bin/python),
    # not the venv dir. Some excluded records carry "" or "." — never let
    # those reach `uv pip install --python .` (3 subprocess deaths in the
    # 09:00 control). A candidate without an interpreter is a skip, not a
    # crash. (My 09:03 guard appended bin/python to this path and skipped
    # all 479 — the full control came back JUDGE INVALID on that alone.)
    if not (venv.is_file() and os.access(venv, os.X_OK)):
        print(json.dumps({"repo": repo, "pr": pr, "skipped": "no_venv"}))
        return
    t0 = time.time()
    from scripts.bench_base import hunk_split, WORKROOT
    split = hunk_split(ep)
    if split is None:
        print(json.dumps({"repo": repo, "pr": pr, "skipped": "test_only"}))
        return
    path, prefix, gold, suffix = split
    whole = "whole" in modes
    normalize = "normalize" in modes
    lb_mode = next((m for m in ("lb_whole", "lb_frag") if m in modes), None)
    if lb_mode is not None and gens is None:
        # LOAD-BEARING CALIBRATION (2026-12-03 13:20): "gold passes" is not
        # enough — the canvas must be what makes the tests pass. Workspace =
        # full gold with the canvas reverted to base (whole file, or region);
        # the F2P FILE tests must FAIL for real (pytest exit 1). Exit 4/5 is
        # "nothing ran", never a fail: the arena's own check read exit 4 as
        # red and let 5 non-load-bearing canvases into the judgeable 72
        # (click#1591 canvas is a Windows-only module; any text passed).
        from scripts.bench_base import _base_file_text
        base = _base_file_text(ep, path)
        if lb_mode == "lb_whole":
            gen = base
        else:
            bl = base.splitlines()
            per_file: dict[str, int] = {}
            for hh in ep.hunks:
                per_file[hh.path] = per_file.get(hh.path, 0) + 1
            hh = next(x for x in ep.hunks if x.path == path and not TEST_RE.search(x.path)
                      and per_file[x.path] == 1)
            st = max(0, hh.old_start - 1)
            gen = "\n".join(bl[st:st + len(hh.old_lines)])
        whole = lb_mode == "lb_whole"
    if gens is not None:
        # functional judge: the candidate comes from a generations file
        # (Dory / NCM head rollouts), not from the FIM writer.
        gen = pick_gen(gens, repo, pr, cond, k)
        if gen is None:
            print(json.dumps({"repo": repo, "pr": pr, "skipped": "no_candidate"}))
            return
        if normalize and not whole:
            gen = normalize_middle(gen, prefix, suffix)
        source = f"file:{cond}:k{k}" + (":" + "+".join(sorted(modes)) if modes else "")
    elif lb_mode is None:
        model, tok = load_writer()
        gen = generate_middle(model, tok, prefix[-1500:], suffix[:1500])
        source = "fim"
    wd = WORKROOT / f"bench_{repo}_{pr}"
    try:
        arena.cleanup(ROOT / "data" / "repos" / repo, wd)
    except Exception:
        pass
    # canvas-holdout protocol: full gold applied, canvas reverted to base,
    # model's middle spliced; venv reinstalled editable from THIS workspace
    from scripts.bench_base import prepare_workspace
    p = prepare_workspace(ep, gen, wd, venv if venv.exists() else None, whole=whole)
    if p is None:
        print(json.dumps({"repo": repo, "pr": pr, "skipped": "workspace prep failed"}))
        return
    # F2P FILES, not node ids: the audit validated gold with file-level runs.
    # Node ids mined from the PR's test diff often don't exist as collected
    # names (nested/renamed tests) -> pytest exits 4 "not found" and a
    # correct edit is scored as a fail. 09:40 gold control: pytest 8/45 on
    # nodes, all passing on files.
    targets = ep.f2p_files or ep.f2p_nodes
    parses = parse_ok(wd / path, path)
    res = _pytest(venv, wd, targets) if venv else {"exit": -1, "err": "no venv"}
    if lb_mode is not None and gens is None:
        o = (res.get("out") or "") + (res.get("err") or "")
        tail = [l for l in o.strip().splitlines() if l.strip()][-3:]
        print(json.dumps({"repo": repo, "pr": pr, "path": path, "mode": lb_mode,
                          "exit": res["exit"], "lb_fail": res["exit"] == 1 and "failed" in o,
                          "tail": tail}))
        try:
            arena.cleanup(ROOT / "data" / "repos" / repo, wd)
        except Exception:
            pass
        return
    print(json.dumps({"repo": repo, "pr": pr, "path": path,
                      "source": source, "parse_ok": parses,
                      "targets": "files" if ep.f2p_files else "nodes",
                      "f2p_pass": res["exit"] == 0, "gen_chars": len(gen),
                      "gold_chars": len(gold),
                      "seconds": round(time.time() - t0, 1)}))
    try:
        arena.cleanup(ROOT / "data" / "repos" / repo, wd)
    except Exception:
        pass


if __name__ == "__main__":
    main()
