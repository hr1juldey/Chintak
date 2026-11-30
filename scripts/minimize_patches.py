"""Patch-minimization driver (R2E-Gym method) over the gold-ok gym episodes.

For each audited gold-ok episode: try removing each gold hunk; if the F2P
tests still pass without it, the hunk was style-only — strip it from the
gold. Output: one JSON per episode under results/patch_min/ with the
minimized diff (resumable — existing result files are skipped).

Tonight law (2026-11-30, runs BESIDE the live pl001 training):
  - CPU only: no torch, no CUDA, no model imports anywhere below
  - no shared writes with the trainer (reads data/, writes results/ and
    transient git worktrees under runs/overnight/work/)
  - NO MLflow: results are plain JSON files — mlflow.db belongs to the
    trainer tonight (the F21-era sqlite lock killed a run once)

Usage:
  uv run python scripts/minimize_patches.py [--limit 82] [--repo NAME]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / "results" / "patch_min"


def split_gold_diff(diff: str) -> list[tuple[str, str]]:
    """Unified diff -> [(hunk_id, block_text)]. A block = the file header
    lines + exactly one @@ hunk. ids are '{path}#{n}' (nth hunk in file).
    git apply accepts the concatenation of any subset of blocks, so the
    minimized diff is just the kept blocks joined in original order."""
    lines = diff.splitlines(keepends=True)
    out: list[tuple[str, list[str]]] = []
    header: list[str] = []
    fname, n, in_hunk = "", 0, False
    for ln in lines:
        if ln.startswith("diff --git "):
            new_fname = ln.split(" b/")[-1].strip()
            if new_fname != fname:      # hunk numbering is PER FILE, not
                fname, n = new_fname, 0  # per diff section — ids stay
            header = [ln]               # unique across reassembled subsets
            in_hunk = False
        elif ln.startswith("@@"):
            n += 1
            out.append((f"{fname}#{n}", header + [ln]))
            in_hunk = True
        elif not in_hunk:
            header.append(ln)          # index / --- / +++ lines
        else:
            out[-1][1].append(ln)      # hunk body
    return [(hid, "".join(b)) for hid, b in out]


def prepare_referee(repo_dir: Path, ep, rec: dict):
    """Build the referee callable for one episode: ref(set_of_hunk_ids)
    -> tests pass. Fresh worktree per call (no state leakage between
    trials); era venv + editable install done once per episode."""
    from src import arena
    from src.audit import WORKROOT, _failed_nodes, _pytest, _pytest_nodes

    venv = rec.get("venv")
    if not venv or not Path(venv).exists():
        from src.audit import era_venv
        venv = str(era_venv(ep.repo, rec.get("era", "3.8")))
    venv = Path(venv)
    wd = WORKROOT / f"pm_{ep.repo}_{ep.pr_number}"
    snap = WORKROOT / f"pm_snap_{ep.repo}_{ep.pr_number}"
    if snap.exists():
        shutil.rmtree(snap)

    arena.cleanup(repo_dir, wd)
    arena.checkout(repo_dir, ep.sha_base, wd)
    # --reinstall: uv no-ops same-version editable installs, skipping the
    # build that regenerates scm-version files in the src tree
    inst = arena.run(["uv", "pip", "install", "--reinstall",
                      "--python", str(venv), "-e", str(wd)],
                     cwd=wd, timeout=600)
    if inst["exit"] != 0:
        raise RuntimeError(f"editable install failed: {inst.get('err', '')[:200]}")
    tr = wd / "tests" / "requirements.txt"
    if tr.exists():
        arena.run(["uv", "pip", "install", "--python", str(venv),
                   "-r", str(tr)], cwd=wd, timeout=240)
    blocks = split_gold_diff(ep.gold_diff)

    # build-generated files (setuptools-scm _version.py, .so, egg-info)
    # exist ONLY in the tree the install ran in; a fresh `git worktree add`
    # wipes them and the venv's editable .pth dies at import. scm-version
    # files are GITIGNORED, so --ignored is required to even see them.
    # Snapshot once, restore after every checkout.
    st = arena.run(["git", "status", "--porcelain", "--ignored",
                    "-uall"], cwd=wd, timeout=60)
    for line in st["out"].splitlines():
        if line[:3] in ("?? ", "!! "):
            rel = Path(line[3:].strip().strip('"'))
            src, dst = wd / rel, snap / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.is_dir():
                shutil.copytree(src, dst, dirs_exist_ok=True)
            else:
                shutil.copy2(src, dst)

    def _restore() -> None:
        if not snap.exists():
            return
        for p in snap.rglob("*"):
            if p.is_file():
                tgt = wd / p.relative_to(snap)
                tgt.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, tgt)

    def ref(ids: set[str]) -> bool:
        arena.cleanup(repo_dir, wd)
        arena.checkout(repo_dir, ep.sha_base, wd)
        _restore()
        diff = "".join(text for hid, text in blocks if hid in ids)
        if diff:
            r = arena.apply_diff(wd, diff)
            if r["exit"] != 0:
                return False
        if ep.f2p_nodes:
            res = _pytest_nodes(venv, wd, ep.f2p_nodes)
            return res["exit"] == 0 and not _failed_nodes(res)
        res = _pytest(venv, wd, ep.f2p_files)
        return res["exit"] == 0

    return ref, blocks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=82)
    ap.add_argument("--repo", default=None, help="restrict to one repo")
    args = ap.parse_args()

    from src.patch_min import Hunk, minimize
    from scripts.bench_base import pass_episodes

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    eps = pass_episodes(args.limit)
    if args.repo:
        eps = [(e, r) for e, r in eps if e.repo == args.repo]
    print(f"patch-min: {len(eps)} gold-ok episodes", flush=True)

    stats = {"ok": 0, "empty": 0, "broken": 0, "skip": 0}
    for i, (ep, rec) in enumerate(eps):
        out_path = OUT_DIR / f"{ep.repo}_{ep.pr_number}.json"
        if out_path.exists():                    # resumable
            stats["skip"] += 1
            continue
        t0 = time.time()
        try:
            ref, blocks = prepare_referee(ROOT / "data" / "repos" / ep.repo,
                                          ep, rec)
            hunks = [Hunk(hid, text) for hid, text in blocks]
            # f2p precondition: the BASE must FAIL the referee. If the
            # empty patch "passes", the environment is lying (trivially-
            # passing tests) and every 'ok' downstream would be false.
            if hunks and ref(set()):
                out_path.write_text(json.dumps({
                    "repo": ep.repo, "pr": ep.pr_number,
                    "status": "error",
                    "err": "referee false-pass: base passes f2p — "
                           "environment broken, results untrustworthy",
                }, indent=2))
                stats["error"] = stats.get("error", 0) + 1
                print(f"[{i+1}/{len(eps)}] {ep.repo}#{ep.pr_number}: ERROR "
                      f"referee false-pass (base passes f2p)", flush=True)
                continue
            r = minimize(hunks, ref)
            minimized = "".join(text for hid, text in blocks
                                if hid in r.kept)
            out_path.write_text(json.dumps({
                "repo": ep.repo, "pr": ep.pr_number,
                "status": r.status, "kept": r.kept, "removed": r.removed,
                "n_hunks": len(hunks),
                "n_referee_calls": r.n_referee_calls,
                "minimized_diff": minimized,
                "seconds": round(time.time() - t0, 1),
            }, indent=2))
            stats[r.status] = stats.get(r.status, 0) + 1
            print(f"[{i+1}/{len(eps)}] {ep.repo}#{ep.pr_number}: "
                  f"{r.status}, kept {len(r.kept)}/{len(hunks)}, "
                  f"removed {len(r.removed)}, {r.n_referee_calls} calls, "
                  f"{time.time()-t0:.0f}s", flush=True)
        except Exception as ex:
            out_path.write_text(json.dumps({
                "repo": ep.repo, "pr": ep.pr_number, "status": "error",
                "err": f"{type(ex).__name__}: {str(ex)[:300]}",
                "seconds": round(time.time() - t0, 1)}, indent=2))
            stats["error"] = stats.get("error", 0) + 1
            print(f"[{i+1}/{len(eps)}] {ep.repo}#{ep.pr_number}: ERROR "
                  f"{type(ex).__name__}: {str(ex)[:120]}", flush=True)
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
