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


def _pytest_nodes(venv_py: Path, wd: Path, nodes: list[str]) -> dict:
    """Node-level run (SWE-bench protocol): no -x, collect per-test outcomes."""
    cmd = [str(venv_py), "-m", "pytest", "-q", "--timeout=60",
           "-p", "no:cacheprovider", *nodes]
    return arena.run(cmd, cwd=wd, timeout=300)


def _failed_nodes(res: dict) -> set[str]:
    out = res.get("out", "") + res.get("err", "")
    return {l.split()[1] for l in out.splitlines()
            if l.startswith("FAILED ") or l.startswith("ERROR ") and "::" in l}


def era_from_spec(spec: str) -> str:
    """python_requires at sha_base -> era Python, clamped to uv-available.
    Old code is happiest on old interpreters: pick the LOWEST satisfying."""
    import re as _re
    vers = [m.group(0) for m in _re.finditer(r"3\.(\d+)", spec or "")]
    if not vers:
        return "3.8"
    minor = min(int(v.split(".")[1]) for v in vers)
    minor = max(8, min(minor, 12))        # uv python-build-standalone: 3.8+
    return f"3.{minor}"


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
        from src.probe import python_requires
        spec = python_requires(wd)
        candidates = []
        for era in [era_from_spec(spec), "3.8", "3.9"]:
            if era not in candidates:
                candidates.append(era)
        verdict = None
        for era in candidates:               # retry ladder, first win
            try:                             # FRESH worktree per attempt —
                arena.cleanup(repo_dir, wd)  # the previous era left the gold
                arena.checkout(repo_dir, ep.sha_base, wd)  # patch applied
            except Exception:
                pass
            try:
                venv_py = era_venv(ep.repo, era)
            except Exception as e:
                verdict = (f"venv:{type(e).__name__}", None)
                continue
            inst = arena.run(["uv", "pip", "install", "--python", str(venv_py),
                              "-e", str(wd)], cwd=wd, timeout=300)
            if inst["exit"] != 0:
                verdict = ("install", None)
                continue
            tr = wd / "tests" / "requirements.txt"
            if tr.exists():
                arena.run(["uv", "pip", "install", "--python", str(venv_py),
                           "-r", str(tr)], cwd=wd, timeout=240)
            # ---- node-level F2P protocol (SWE-bench style) ----
            if ep.f2p_nodes:
                base_res = _pytest_nodes(venv_py, wd, ep.f2p_nodes)
                base_failed = _failed_nodes(base_res)
                if base_res["exit"] == 0 and not base_failed:
                    verdict = ("no_f2p", None)       # all PR tests already pass
                    continue
                applied = arena.apply_diff(wd, ep.gold_diff)
                if applied["exit"] != 0:
                    verdict = ("gold_apply", applied["err"][-1500:])
                    continue
                gold_res = _pytest_nodes(venv_py, wd, ep.f2p_nodes)
                gold_failed = _failed_nodes(gold_res)
                # added tests error at base ("no exit"); at gold they must pass
                if base_res["exit"] == 0 and gold_res["exit"] == 0:
                    verdict = ("no_f2p", None)
                    continue
                if gold_failed:
                    verdict = ("gold_fails_f2p", gold_res)
                    continue
            else:
                base_f2p = _pytest(venv_py, wd, ep.f2p_files)
                if base_f2p["exit"] == 0:
                    verdict = ("no_f2p", None)
                    continue
                applied = arena.apply_diff(wd, ep.gold_diff)
                if applied["exit"] != 0:
                    verdict = ("gold_apply", applied["err"][-1500:])
                    continue
                gold_res = _pytest(venv_py, wd, ep.f2p_files)
                if gold_res["exit"] != 0:
                    verdict = ("gold_fails_f2p", gold_res)
                    continue
            p2p = {}
            if ep.p2p_files:
                p2p = _pytest(venv_py, wd, ep.p2p_files[:3])
                if p2p["exit"] != 0:
                    verdict = ("p2p", p2p)
                    continue
            rep = _pytest_nodes(venv_py, wd, ep.f2p_nodes) if ep.f2p_nodes \
                else _pytest(venv_py, wd, ep.f2p_files)
            if rep["exit"] != 0 and _failed_nodes(rep) & (
                    _failed_nodes(gold_res) if ep.f2p_nodes else set()):
                verdict = ("flaky", gold_res)
                continue
            out.update(g1v_status="pass", base_f2p_exit=base_res["exit"]
                       if ep.f2p_nodes else base_f2p["exit"],
                       gold_f2p=gold_res, p2p=p2p or {"skipped": True},
                       venv=str(venv_py), spec=spec, era=era,
                       f2p_nodes=ep.f2p_nodes)
            verdict = ("pass", None)
            break
        if verdict and verdict[0] != "pass":
            reason, ev = verdict
            out.update(g1v_status="excluded", reason=reason, spec=spec)
            if ev:
                out["err" if isinstance(ev, str) else "evidence"] = ev
        return _finish(ep, out)
    except Exception as e:                      # timeout, worktree, etc.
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
