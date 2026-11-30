"""Rung-1 -> rung-2 graft warm-start: strict-shape copy, explicit skip list.
task_proj MUST be in skip (the new body's latent dim differs) — the adapter
learns fresh; everything else transfers or the transfer aborts loudly
(F19-class guard: silence is the enemy)."""
from dataclasses import dataclass


@dataclass
class TransferReport:
    copied: list[str]
    skipped: list[str]


def transfer_weights(src: dict, dst: dict, skip: list[str]) -> TransferReport:
    """Copy same-name, same-shape tensors from src into dst IN PLACE.
    Raises ValueError on any name or shape mismatch not in `skip` —
    a partial silent transfer is strictly worse than a crash."""
    copied, skipped = [], []
    for name, t in src.items():
        if name not in dst:
            raise ValueError(f"destination has no parameter '{name}' — graft skeleton mismatch")
        # skip matches a parameter OR a module prefix (torch-style: skipping
        # "task_proj" covers "task_proj.weight" and "task_proj.bias")
        if any(name == s or name.startswith(s + ".") for s in skip):
            skipped.append(name)
            continue
        if tuple(t.shape) != tuple(dst[name].shape):
            raise ValueError(
                f"shape mismatch for '{name}': {tuple(t.shape)} vs {tuple(dst[name].shape)}")
        dst[name].copy_(t)
        copied.append(name)
    return TransferReport(copied=copied, skipped=skipped)
