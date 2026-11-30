"""F21 storage law — clones are transient scaffolding, never durable data.

Born from the 2026-11-30 disk disaster: 2,101 full clones = 454 GB with no
disk check and no cleanup, against a durable product of 163 MB of episodes
(a 2,700:1 scaffolding-to-product ratio). This module makes that failure
structurally impossible:

  1. DISK FLOOR — no clone begins below MIN_FREE_GB free (checked, not
     assumed, before every clone).
  2. PARTIAL CLONES — --filter=blob:none: full history metadata, file blobs
     fetched lazily only for the commits actually mined (typically 5-10x
     smaller than a full clone).
  3. TRANSIENT — the clone is ALWAYS deleted in a finally block (success or
     failure), except the gym referee repos in KEEP. Pre-existing non-KEEP
     clones (legacy hoard) are consumed once and then deleted too.
  4. CAP — a clone whose on-disk size exceeds MAX_REPO_GB is aborted and
     deleted (no monsters).
  5. STARVE — mining is gated: bank < 2x trained. A fed machine sleeps.

Injection points (run_clone, du_gb, disk_free_gb) are module-global lookups
so tests can monkeypatch them; nothing here touches the network on import.
"""
from __future__ import annotations

import shutil
import subprocess
from contextlib import contextmanager
from pathlib import Path

MIN_FREE_GB = 100.0        # law 1: hard floor below which we never clone
MAX_REPO_GB = 1.5          # law 4: per-repo clone cap
STARVE_FACTOR = 2.0        # law 5: mine only below 2x trained

# law 3 exception: the gym referee repos are durable (data/episodes dev set)
KEEP = {"click", "flask", "networkx", "pytest", "requests", "sqlalchemy"}


class DiskFloorError(RuntimeError):
    """Free disk below the floor — park the miner, free space first."""


class RepoTooBigError(RuntimeError):
    """Clone exceeded the per-repo cap — aborted and deleted."""


def disk_free_gb(path: str = "/") -> float:
    return shutil.disk_usage(path).free / 1e9


def du_gb(path: Path) -> float:
    total = 0
    for p in Path(path).rglob("*"):
        try:
            if p.is_file():
                total += p.stat().st_size
        except OSError:
            pass
    return total / 1e9


def assert_disk_floor(min_free_gb: float = MIN_FREE_GB, path: str = "/") -> float:
    free = disk_free_gb(path)  # late-bound global: tests monkeypatch it
    if free < min_free_gb:
        raise DiskFloorError(
            f"F21 disk floor: {free:.1f} GB free < {min_free_gb} GB required "
            f"— refusing to clone; free space before mining again")
    return free


def clone_partial(slug: str, dest: Path, *, timeout_s: int = 1800) -> Path:
    subprocess.run(["git", "clone", "--quiet", "--filter=blob:none",
                    f"https://github.com/{slug}.git", str(dest)],
                   check=True, timeout=timeout_s)
    return dest


def transient_clone(slug: str, dest: Path, *, run_clone=None, keep=None,
                    min_free_gb: float = MIN_FREE_GB,
                    max_repo_gb: float = MAX_REPO_GB):
    """Context manager: floor -> partial clone -> cap -> yield -> ALWAYS delete.

    Deletion is skipped only for KEEP repos (gym referees). A pre-existing
    dest is reused without re-cloning and still deleted on exit unless KEEP
    (legacy hoard cleanup). All failure paths land in the finally block.
    """
    if run_clone is None:
        run_clone = clone_partial  # late bind for monkeypatching
    if keep is None:
        keep = KEEP
    name = slug.split("/")[-1]
    dest = Path(dest)

    @contextmanager
    def _cm():
        pre_existing = dest.exists()
        if not pre_existing:
            assert_disk_floor(min_free_gb=min_free_gb)   # law 1: before ANY clone
            dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            if not pre_existing:
                run_clone(slug, dest)                    # law 2: partial
                if du_gb(dest) > max_repo_gb:            # law 4: cap
                    raise RepoTooBigError(
                        f"F21 cap: {slug} clone is {du_gb(dest):.2f} GB > "
                        f"{max_repo_gb} GB — aborting and deleting")
            yield dest
        finally:                                         # law 3: transient
            if name not in keep and dest.exists():
                shutil.rmtree(dest, ignore_errors=True)
    return _cm()


def starved(bank: int, trained: int, factor: float = STARVE_FACTOR) -> bool:
    """Law 5: the miner is hungry only below factor x trained."""
    return bank < factor * max(trained, 1)


def gate_miner(bank: int, trained: int, force: bool = False) -> tuple[bool, str]:
    """Entry gate for every mining run. force=True is the human override."""
    if force:
        return True, "forced by operator"
    if starved(bank, trained):
        return True, f"starved: bank {bank} < 2x trained {trained}"
    return False, (f"not starved: bank {bank} >= 2x trained {trained} "
                   f"— a fed machine sleeps (F21)")
