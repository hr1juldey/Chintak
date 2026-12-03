"""Base control-arm benchmark: the writer AS-IS (AR head intact, greedy FIM).

For each G1v-pass episode: checkout at sha_base, build prefix/suffix around
the first hunk, greedy FIM-generate the middle, write it, run F2P tests.
Output: results/base_bench.json — THE CONTROL-ARM NUMBER. No tuning here.
"""
from __future__ import annotations
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Ruling 0 (2026-12-02): fetched base-commit files for repos that are not
# cloned locally (scripts/fetch_base_files.py). Only 6 of 583 repos are on
# disk; without this fallback 95.7% of training canvases were silently empty.
BASE_FILES = ROOT / "data" / "base_files"


def _base_file_text(ep, path: str) -> str:
    """Text of `path` at ep.sha_base: `git show` in data/repos/<repo>, else
    the fetched cache data/base_files/<repo>/<sha>/<path>, else ""."""
    import subprocess
    out = subprocess.run(
        ["git", "-C", str(ROOT / "data" / "repos" / ep.repo), "show",
         f"{ep.sha_base}:{path}"], capture_output=True
    ).stdout.decode(errors="replace")
    if out:
        return out
    f = BASE_FILES / ep.repo / ep.sha_base / path
    if f.is_file():
        return f.read_text(errors="replace")
    return ""


from src import arena  # noqa: E402
from src.audit import era_venv, _pytest, WORKROOT  # noqa: E402
from src.episodes import load_episodes  # noqa: E402
from src.probe import era_for  # noqa: E402
from src.track import gate_run  # noqa: E402
from src.writer import load_writer, generate_middle  # noqa: E402


def pass_episodes(max_n: int) -> list:
    audit_dir = ROOT / "runs" / "overnight" / "audit"
    eps = {}
    for f in sorted((ROOT / "data" / "episodes").glob("*.jsonl")):
        for e in load_episodes(f):
            eps[(e.repo, e.pr_number)] = e
    out = []
    for f in sorted(audit_dir.glob("*.json")):
        rec = json.loads(f.read_text())
        if rec.get("g1v_status") == "pass":
            ep = eps.get((rec["repo"], rec["pr"]))
            if ep:
                out.append((ep, rec))
    return out[:max_n]


def hunk_split(ep) -> tuple[str, str, str, str] | None:
    """First NON-TEST hunk -> (path, prefix, middle_gold, suffix). Test-file
    canvases would let the model game the reward by writing its own tests."""
    import re as _re
    from src.miner import TEST_RE
    # prefer a hunk in a file with exactly ONE hunk (canvas holdout is clean);
    # fallback: first non-test hunk (same-file other hunks get reverted —
    # accepted, measured by the self-test oracle arm)
    per_file: dict[str, int] = {}
    for h in ep.hunks:
        per_file[h.path] = per_file.get(h.path, 0) + 1
    h = next((h for h in ep.hunks
              if not TEST_RE.search(h.path) and per_file[h.path] == 1), None)
    if h is None:
        h = next((h for h in ep.hunks if not TEST_RE.search(h.path)), None)
    if h is None:
        return None
    base_file = _base_file_text(ep, h.path)
    lines = base_file.splitlines()
    start = max(0, h.old_start - 1)
    end = start + len(h.old_lines)
    prefix = "\n".join(lines[:start])
    suffix = "\n".join(lines[end:])
    gold = "\n".join(h.new_lines)
    return h.path, prefix, gold, suffix


def prepare_workspace(ep, middle: str, wd: Path, venv: Path | None = None,
                      hunk=None, whole: bool = False) -> str | None:
    """Canvas-holdout workspace: apply the FULL gold diff, then restore the
    canvas file to its BASE content and splice ONLY the middle in.

    Found via harness self-test 2026-11-27 (two bugs, both fixed here):
    (a) splicing one hunk without the episode's other hunks = impossible task;
    (b) the venv's editable install points at a DEAD worktree from the audit —
    every bench import fails. Reinstall editable from THIS workspace.
    Canvas must be a non-test hunk in a file with exactly ONE hunk; episodes
    without one are not benchable under this protocol (counted, skipped).

    whole=True (functional judge, 2026-12-03): `middle` is the ENTIRE canvas
    file as written by the candidate (the protocol a language model is
    naturally good at), not a fragment to splice.
    """
    import subprocess
    from src.miner import TEST_RE
    if hunk is None:
        per_file: dict[str, int] = {}
        for hh in ep.hunks:
            per_file[hh.path] = per_file.get(hh.path, 0) + 1
        hunk = next((x for x in ep.hunks
                     if not TEST_RE.search(x.path) and per_file[x.path] == 1), None)
    if hunk is None:
        return None
    h = hunk
    base_file = _base_file_text(ep, h.path)
    lines = base_file.splitlines()
    start = max(0, h.old_start - 1)
    end = start + len(h.old_lines)
    prefix, suffix = "\n".join(lines[:start]), "\n".join(lines[end:])

    arena.checkout(ROOT / "data" / "repos" / ep.repo, ep.sha_base, wd)
    if arena.apply_diff(wd, ep.gold_diff)["exit"] != 0:
        return None
    (wd / h.path).parent.mkdir(parents=True, exist_ok=True)
    if whole:
        # The candidate IS the file. Nothing of the base canvas survives.
        (wd / h.path).write_text(middle if middle.endswith("\n") else middle + "\n")
    else:
        (wd / h.path).write_text(prefix + "\n" + middle.strip("\n") + "\n" + suffix)
    if venv is not None:
        arena.run(["uv", "pip", "install", "--python", str(venv), "-e", str(wd)],
                  cwd=wd, timeout=240)
        tr = wd / "tests" / "requirements.txt"
        if tr.exists():
            arena.run(["uv", "pip", "install", "--python", str(venv),
                       "-r", str(tr)], cwd=wd, timeout=240)
    return h.path



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", default="results/base_bench.json")
    args = ap.parse_args()

    eps = pass_episodes(args.n)
    if not eps:
        print(json.dumps({"error": "no g1v-pass episodes available"}))
        return
    results = []
    t0 = time.time()
    for ep, rec in eps:            # one SUBPROCESS per episode: crash containment
        r = subprocess.run(
            ["uv", "run", "python", "scripts/bench_one.py", ep.repo, str(ep.pr_number)],
            cwd=ROOT, capture_output=True, text=True, timeout=900)
        line = (r.stdout or "").strip().splitlines()
        try:
            results.append(json.loads(line[-1]))
        except Exception:
            results.append({"repo": ep.repo, "pr": ep.pr_number,
                            "error": f"rc={r.returncode}: {(r.stderr or '')[-200:]}"})
        print(f"{ep.repo}#{ep.pr_number}: rc={r.returncode}", flush=True)
    n = max(1, len(results))
    payload = {"episodes": len(results),
               "f2p_pass_rate": round(sum(1 for r in results
                                          if r.get("f2p_pass")) / n, 4),
               "error_rate": round(sum(1 for r in results
                                       if "error" in r) / n, 4),
               "wall_clock_s": round(time.time() - t0, 1),
               "results": results}
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(json.dumps({k: v for k, v in payload.items() if k != "results"}))
    with gate_run("bench_base", params={"writer": "Qwen2.5-Coder-1.5B-Base",
                                        "dtype": "bfloat16",
                                        "decode": "greedy-fim",
                                        "n": len(results)}) as r:
        r.log_metrics({k: payload[k] for k in
                       ("episodes", "f2p_pass_rate", "error_rate")})
        r.log_artifact_json(args.out, payload)


if __name__ == "__main__":
    main()
