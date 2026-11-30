"""Patch minimization (R2E-Gym method): remove hunks from a gold patch while the
referee (fail-to-pass tests) still passes, yielding the minimal functional edit.

Pure library: the referee is an injected callable `ref(applied_hunk_ids) -> bool`
so unit tests need no venv and no subprocess. The driver (scripts/minimize_patches.py)
supplies the real pytest referee.
"""
from dataclasses import dataclass, field


@dataclass
class Hunk:
    id: str
    text: str


@dataclass
class MinimizeResult:
    kept: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    status: str = "ok"            # ok | empty | broken
    n_referee_calls: int = 0


def minimize(hunks: list[Hunk], ref) -> MinimizeResult:
    """Greedy leave-one-out: try removing each hunk once, in order.
    A hunk is style-only iff the referee passes without it.
    Broken = the FULL gold patch fails the referee (gold not minimizable);
    if tests pass with no hunks at all, the minimal patch is empty by
    definition and the loop simply removes everything."""
    if not hunks:
        return MinimizeResult(status="empty")
    ids = [h.id for h in hunks]
    calls = 1
    if not ref(set(ids)):                     # sanity: full gold must pass
        return MinimizeResult(status="broken", n_referee_calls=1)
    kept = list(ids)
    for h in ids:                            # one pass, deterministic order
        trial = [k for k in kept if k != h]
        calls += 1
        if ref(set(trial)):
            kept = trial
    removed = [i for i in ids if i not in kept]
    return MinimizeResult(kept=kept, removed=removed, n_referee_calls=calls)
