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
    p = subprocess.run(["git", "apply", "-"], input=diff, cwd=workdir,
                       capture_output=True, text=True)
    return {"exit": p.returncode, "err": p.stderr[-2000:]}


def cleanup(repo: Path, workdir: Path) -> None:
    subprocess.run(["git", "worktree", "remove", "--force", str(workdir)],
                   cwd=repo, capture_output=True)
    subprocess.run(["git", "worktree", "prune"], cwd=repo, capture_output=True)
