"""Arena: deterministic git-worktree checkout + contained subprocess.

HARNESS_CONTROL_PLANE.md isolation invariant — episode runtimes are isolated
worktrees; rlimits bound children; nothing touches the host environment.
"""
from __future__ import annotations
import os
import resource
import subprocess
from pathlib import Path


def checkout(repo: Path, sha: str, workdir: Path) -> Path:
    workdir.parent.mkdir(parents=True, exist_ok=True)
    p = subprocess.run(["git", "worktree", "add", "--detach", str(workdir), sha],
                       cwd=repo, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"worktree add failed: {p.stderr[-400:]}")
    return workdir


def checkout_snapshot(repo: Path, sha: str, workdir: Path) -> Path:
    """History-free checkout for RL rollouts: `git archive` -> plain dir, NO .git.

    A worktree shares the parent clone's object database, so the policy under
    training could `git log --all` and mine the gold patch (the documented
    SWE-Bench-Pro root exploit). A snapshot has zero history to mine.
    `git apply` still works here (patch application needs no repo).
    """
    import tarfile, io
    workdir.mkdir(parents=True, exist_ok=True)
    p = subprocess.run(["git", "archive", "--format=tar", sha],
                       cwd=repo, capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(f"git archive failed: {p.stderr[-400:]!r}")
    with tarfile.open(fileobj=io.BytesIO(p.stdout)) as tf:
        try:
            tf.extractall(workdir, filter="data")
        except TypeError:                      # py<3.12: no filter kwarg
            tf.extractall(workdir)
    return workdir



def sandbox_env(workdir: Path) -> dict:
    """Env for child processes in a snapshot sandbox: absolute git ceiling so
    discovery stops before ANY parent repo (the episode repo's objects AND the
    orchestrator's own repo both become invisible; git apply still works)."""
    wd = Path(workdir).resolve()
    return {"GIT_CEILING_DIRECTORIES": str(wd.parent)}


def cleanup_snapshot(workdir: Path) -> None:
    import shutil
    shutil.rmtree(workdir, ignore_errors=True)


def _preexec() -> None:  # child-side limits
    resource.setrlimit(resource.RLIMIT_AS, (6 << 30, 6 << 30))   # 6 GB address space
    resource.setrlimit(resource.RLIMIT_CPU, (300, 300))          # 5 min CPU


def run(cmd: list[str], cwd: Path, timeout: int = 180,
        env_extra: dict | None = None) -> dict:
    env = {**os.environ, **(env_extra or {})}
    p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True,
                       text=True, timeout=timeout, preexec_fn=_preexec())
    return {"exit": p.returncode, "out": p.stdout[-4000:], "err": p.stderr[-4000:]}


def apply_diff(workdir: Path, diff: str) -> dict:
    # 10:45 Dec 3: inside a directory nested in OUR repo (not itself a
    # worktree), git apply silently SKIPS every hunk ("Skipped patch ...")
    # and exits 0 — patches are resolved against the enclosing repo's
    # top level, outside the cwd prefix. Stop repo discovery at the
    # workdir's parent so a plain directory behaves like "no repo".
    import os
    env = {"GIT_CEILING_DIRECTORIES": str(workdir.parent.resolve())}
    p = subprocess.run(["git", "apply", "-"], input=diff, cwd=workdir,
                       capture_output=True, text=True, env={**os.environ, **env})
    if p.returncode == 0 and "Skipped patch" in p.stderr:
        return {"exit": 1, "err": "git apply skipped all hunks: " + p.stderr[-2000:]}
    return {"exit": p.returncode, "err": p.stderr[-2000:]}


def cleanup(repo: Path, workdir: Path) -> None:
    subprocess.run(["git", "worktree", "remove", "--force", str(workdir)],
                   cwd=repo, capture_output=True)
    subprocess.run(["git", "worktree", "prune"], cwd=repo, capture_output=True)
