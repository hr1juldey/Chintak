"""pl003 training augmentations (diagnostic night 2026-12-01).

1. content_len: the honest-mask boundary. F16 windowing: short inputs
   pad to one EOS window; a leftover backs the last window up; whole
   missing windows are EOS x48 filler whose codes decode to garbage and
   train to 99.1% accuracy as constant freebies (measured 2026-12-01:
   39/64 val episodes avg 49% filler; content 37.4% vs filler 99.1%).
   The mask must mark only real-content codes.
2. corrupt_input: NCM-style conditioning corruption (arXiv:2610.14162
   appendix F.3: moderate corruption helps, excessive hurts) adapted
   to the flat single-level head - uniform random same-codebook
   replacement of input codes at a rate. Deviation from the paper: no
   per-level schedule (flat head has no levels); the rate is a sweep
   flag {0.1, 0.25, 0.5}. Position 0 (the PAD start, F17) is never
   corrupted.
3. position_weights: first-k upweighting - the measured cold-start
   deficit lives at positions 0-2 (10% top-1, 4.7% at position 1).
"""
from __future__ import annotations

import torch

CTX = 48


def content_len(n_ids: int, n_tgt_windows: int = 4,
                codes_per_window: int = 200) -> int:
    """Number of leading target codes that are real content for a gold
    text of n_ids GPT-2 tokens. ceil(n_ids/48) windows carry content,
    capped at n_tgt_windows; n_ids <= 0 gives 0."""
    if n_ids <= 0:
        return 0
    n_windows = min(n_tgt_windows, max(1, -(-n_ids // CTX)))
    return n_windows * codes_per_window


def corrupt_input(t_in: torch.Tensor, rate: float,
                  seed: int = 0) -> torch.Tensor:
    """Replace ~rate of input code positions with uniform random codes
    from the codebook. Deterministic per seed (CPU RNG, moved to the
    input's device). Position 0 (PAD start, F17) is never corrupted.
    Targets stay clean (the model learns to continue correctly from
    imperfect inputs)."""
    from src.nib import N_CODES
    t = t_in.clone()
    gen = torch.Generator().manual_seed(seed)
    bern = (torch.rand(t.shape, generator=gen) < rate).to(t.device)
    bern[..., 0] = False
    rand = torch.randint(0, N_CODES, t.shape,
                         generator=gen).to(t.device)
    return torch.where(bern, rand, t)


def position_weights(n: int, first_k: int, w: float) -> torch.Tensor:
    """(n,) loss weights: w for the first first_k positions, 1.0 after."""
    wts = torch.ones(n)
    k = max(0, min(first_k, n))
    wts[:k] = float(w)
    return wts
