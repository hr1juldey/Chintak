"""perturb contracts: the corruption must be deterministic per rng seed,
touch exactly k positions, and never leave a position unchanged (a
no-op corruption would silently weaken the sensitivity measurement)."""
import torch

from scripts.diagnose_perturb import perturb


def _gold():
    return torch.tensor([5, 6, 7, 8, 9, 10, 11, 12])


def test_perturb_changes_exactly_k_positions():
    g = _gold()
    p = perturb(g, 3, seed=0)
    changed = (p != g).sum().item()
    assert changed == 3


def test_perturb_is_deterministic_per_seed():
    a = perturb(_gold(), 2, seed=42)
    b = perturb(_gold(), 2, seed=42)
    assert torch.equal(a, b)


def test_perturb_zero_k_is_identity():
    g = _gold()
    assert torch.equal(perturb(g, 0, seed=0), g)


def test_perturb_values_stay_valid():
    p = perturb(_gold(), 4, seed=1)
    assert ((p >= 0) & (p < 8192)).all()
