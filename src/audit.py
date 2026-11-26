"""G1v verifier-integrity audit — executed evidence per episode (GATES.md G1v).

For each episode: worktree checkout at sha_base -> era venv (uv, cached per
repo+era) -> editable install -> base must FAIL the F2P files -> apply gold ->
F2P must PASS -> P2P must PASS -> one repeat (flaky check). Verdict written
file-per-episode (atomic) under runs/overnight/audit/ — crash-safe by design.
"""
from __future__ import annotations
import json
import subprocess
import time
from pathlib import Path

from src import arena
from src.episodes import Episode
from src.probe import era_for

ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = ROOT / "runs" / "overnight" / "audit"
VENV_DIR = ROOT / "runs" / "overnight" / "venvs"
WORKROOT = ROOT / "runs" / "overnight" / "work"
# Era-correct test tooling (2026-11-26 lesson: pytest 9.2 hard-rejects 2019-era
# parametrize styles -> gold "fails" via collection errors, not logic).
ERA_PYTEST = {
    "3.8": ["pytest==6.2.5", "pytest-timeout==2.1.0"],    # 2019-2020 repos
    "3.9": ["pytest==7.4.4", "pytest-timeout==2.3.1"],    # 2021
    "3.10": ["pytest==7.4.4", "pytest-timeout==2.3.1"],   # 2022
    "3.11": ["pytest==7.4.4", "pytest-timeout==2.3.1"],   # 2023
}

_venv_cache: dict[str, Path] = {}


def era_venv(repo_name: str, era: str) -> Path:
    """(repo, era) -> venv python with era-pinned pytest. Cached; lock-safe."""
    key = f"{repo_name}_{era}"
    if key in _venv_cache:
        return _venv_cache[key]
    vdir = VENV_DIR / key
    lock = VENV_DIR / f"{key}.lock"
    with _lock(lock):
        py = vdir / "bin" / "python"
        if not py.exists():
            subprocess.run(["uv", "venv", str(vdir), "--python", era],
                           check=True, capture_output=True, timeout=600)
            subprocess.run(["uv", "pip", "install", "--python", str(py),
                            *ERA_PYTEST[era]],
                           check=True, capture_output=True, timeout=600)
    _venv_cache[key] = py
    return py


class _lock:
    def __init__(self, path: Path):
        self.path = path

    def __enter__(self):
        for _ in range(600):                      # up to 10 min
            try:
                self.path.mkdir(parents=True, exist_ok=False)
                return self
            except FileExistsError:
                time.sleep(1)
        raise TimeoutError(f"venv lock stale: {self.path}")

    def __exit__(self, *a):
        self.path.rmdir()


def _pytest(venv_py: Path, wd: Path, files: list[str]) -> dict:
    cmd = [str(venv_py), "-m", "pytest", "-x", "-q", "--timeout=60",
           "-p", "no:cacheprovider", *files]
    return arena.run(cmd, cwd=wd, timeout=300)


def audit_episode(repo_dir: Path, ep: Episode) -> dict:
    """Returns the result dict (also written atomically to AUDIT_DIR)."""
    out = {"repo": ep.repo, "pr": ep.pr_number, "sha_base": ep.sha_base,
           "started": time.time()}
    wd = WORKROOT / f"{ep.repo}_{ep.pr_number}"
    try:
        try:
            arena.cleanup(repo_dir, wd)
        except Exception:
            pass
        arena.checkout(repo_dir, ep.sha_base, wd)
        venv_py = era_venv(ep.repo, era_for(ep.merged_at))
        inst = arena.run(["uv", "pip", "install", "--python", str(venv_py),
                          "-e", str(wd)], cwd=wd, timeout=300)
        if inst["exit"] != 0:
            out.update(g1v_status="excluded", reason="install",
                       err=inst["err"][-1500:])
            return _finish(ep, out)
        tr = wd / "tests" / "requirements.txt"       # repo-declared test deps
        if tr.exists():
            arena.run(["uv", "pip", "install", "--python", str(venv_py),
                       "-r", str(tr)], cwd=wd, timeout=240)
        base_f2p = _pytest(venv_py, wd, ep.f2p_files)
        f2p = list(ep.f2p_files)
        if base_f2p["exit"] == 0:                  # base already passes: not F2P
            out.update(g1v_status="excluded", reason="no_f2p",
                       base_f2p=base_f2p)
            return _finish(ep, out)
        applied = arena.apply_diff(wd, ep.gold_diff)
        if applied["exit"] != 0:
            out.update(g1v_status="excluded", reason="gold_apply",
                       err=applied["err"][-1500:])
            return _finish(ep, out)
        gold_f2p = _pytest(venv_py, wd, f2p)
        if gold_f2p["exit"] != 0:
            out.update(g1v_status="excluded", reason="gold_fails_f2p",
                       gold_f2p=gold_f2p)
            return _finish(ep, out)
        p2p = {}
        if ep.p2p_files:
            p2p = _pytest(venv_py, wd, ep.p2p_files[:3])
            if p2p["exit"] != 0:
                out.update(g1v_status="excluded", reason="p2p", p2p=p2p)
                return _finish(ep, out)
        rep = _pytest(venv_py, wd, f2p)
        if rep["exit"] != 0:
            out.update(g1v_status="excluded", reason="flaky", gold_f2p=gold_f2p)
            return _finish(ep, out)
        out.update(g1v_status="pass", base_f2p_exit=base_f2p["exit"],
                   gold_f2p=gold_f2p, p2p=p2p or {"skipped": True},
                   venv=str(venv_py))
        return _finish(ep, out)
    except Exception as e:                          # timeout, worktree, etc.
        out.update(g1v_status="excluded", reason="exception",
                   err=f"{type(e).__name__}: {str(e)[:300]}")
        return _finish(ep, out)
    finally:
        try:
            arena.cleanup(repo_dir, wd)
        except Exception:
            pass


def _finish(ep: Episode, out: dict) -> dict:
    out["seconds"] = round(time.time() - out["started"], 1)
    out.pop("started")
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = AUDIT_DIR / f"{ep.repo}_{ep.pr_number}.tmp"
    dst = AUDIT_DIR / f"{ep.repo}_{ep.pr_number}.json"
    tmp.write_text(json.dumps(out, default=str))
    tmp.replace(dst)
    return out
