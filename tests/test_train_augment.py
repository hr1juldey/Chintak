"""Contracts for the pl003 augmentations: honest mask boundary (F16),
NCM-style corruption (deterministic, PAD-protected), first-k weights."""
import torch

from src.train_augment import (content_len, corrupt_input,
                               position_weights)


def test_content_len_boundaries():
    assert content_len(0) == 0
    assert content_len(1) == 200          # short gold: one padded window
    assert content_len(47) == 200
    assert content_len(48) == 200         # exactly one window
    assert content_len(60) == 400         # leftover backs the last window
    assert content_len(192) == 800        # full 4 windows
    assert content_len(500) == 800        # capped: rest is filler


def test_corrupt_input_is_deterministic():
    t = torch.tensor([[5, 6, 7, 8, 9, 10]])
    assert torch.equal(corrupt_input(t, 0.5, seed=7),
                       corrupt_input(t, 0.5, seed=7))


def test_corrupt_input_zero_rate_is_identity():
    t = torch.tensor([[5, 6, 7]])
    assert torch.equal(corrupt_input(t, 0.0), t)


def test_corrupt_input_rate_one_changes_all_but_pad():
    t = torch.tensor([[0, 5, 6, 7]])
    c = corrupt_input(t, 1.0, seed=3)
    assert c[0, 0] == 0                    # PAD start never corrupted
    assert not torch.equal(c[0, 1:], t[0, 1:])


def test_corrupt_input_values_valid():
    t = torch.zeros(2, 800, dtype=torch.long)
    c = corrupt_input(t, 0.25, seed=1)
    assert ((c >= 0) & (c < 4096)).all()


def test_corrupt_input_hits_about_the_rate():
    t = torch.zeros(1, 800, dtype=torch.long)
    c = corrupt_input(t, 0.25, seed=2)
    frac = (c != 0).float().mean().item()   # pos 0 excluded: 799 slots
    assert 0.15 < frac < 0.35


def test_position_weights_shape():
    w = position_weights(800, 8, 4.0)
    assert w.shape == (800,)
    assert torch.all(w[:8] == 4.0) and torch.all(w[8:] == 1.0)
