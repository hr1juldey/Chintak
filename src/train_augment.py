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
4. self_condition_input: pl004 scheduled sampling (Bengio et al. 2015
   linear ramp; MoLT arXiv:2611.34923 appendix B.2 exposure-bias
   analysis) - sample codes from the model's OWN distribution
   (deployment-matched temp/topk) and replace a ramping fraction of
   input positions with them. Self-sampled codes are on-manifold
   plausible-wrong context: meaning comes from backwards sequence
   context, so uniform random codes train recovery from nonsense,
   not from mistakes.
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


def self_condition_input(model, ctx, task, t_in, eps, temp, topk,
                         seed=0):
    """pl004: replace ~eps of input code positions with codes sampled
    from the model's own distribution given the current input, at
    sampling temperature temp restricted to topk (the deployment
    sampler: T=0.8, K=16 is the measured best first-code sampler).
    Two-pass step: this is the no-grad pass-1 sampler feeding the
    grad pass-2 loss - the scheduled-sampling move, parallel across
    all positions (a sequential self-feeding pass would be 800x
    slower). The model's guess for target position i becomes the
    input code at position i+1 (F17 shift). Position 0 (PAD start)
    is never replaced. Deterministic per seed."""
    if eps <= 0.0:
        return t_in
    with torch.no_grad():
        logits = model(ctx, task, t_in).float() / max(float(temp), 1e-6)
        k = int(topk) if topk and 0 < int(topk) < logits.shape[-1] else 0
        if k:
            kth = logits.topk(k, dim=-1).values[..., -1:]
            logits = logits.masked_fill(logits < kth, float("-inf"))
        probs = logits.softmax(dim=-1).reshape(-1, logits.shape[-1])
        gen = torch.Generator(device=probs.device)
        gen.manual_seed(seed)
        sampled = torch.multinomial(probs, 1, generator=gen)
        sampled = sampled.reshape(t_in.shape)
    # sampled[i] guesses target position i; input position j needs
    # code tgt[j-1], so shift right by one (position 0 stays as-is).
    sampled = torch.cat([t_in[..., :1], sampled[..., :-1]], dim=-1)
    gen2 = torch.Generator()
    gen2.manual_seed(seed + 1)
    bern = (torch.rand(t_in.shape, generator=gen2) < eps).to(t_in.device)
    bern[..., 0] = False
    return torch.where(bern, sampled, t_in)
