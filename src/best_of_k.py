"""Best-of-K decode + referee selection (R2E-Gym hybrid-verifier lesson):
converts top-K probability mass into functional passes. Pure logic — model
and judge injected; scripts/best_of_k.py wires the real nib + gym referee.

The model contract is NibModel.sample(ctx, task, n, temperature, ...) ->
(B*n, max_len) codes, so temperature=0 reproduces greedy generate() exactly.
"""
from dataclasses import dataclass, field
from typing import Callable
import torch

# The model contract for best_of_k: sample(ctx, task, n, temperature, ...) ->
# (B*n, max_len) code tensor (see NibModel.sample).
SampleFn = Callable[..., torch.Tensor]


@dataclass
class Candidate:
    tokens: list[int]
    text: str = ""


@dataclass
class BestOfKResult:
    winner: Candidate | None
    n_passing: int
    status: str                 # selected | none_passed
    candidates: list[Candidate] = field(default_factory=list)


def best_of_k(model, ctx: torch.Tensor, task: torch.Tensor, k: int,
              temperature: float, judge: Callable[[Candidate], bool],
              max_len: int | None = None) -> BestOfKResult:
    """Sample k candidates, keep the first the referee accepts (R2E-Gym
    best-of-K: the metric is 'a working edit exists in the sample', not
    'the argmax edit works')."""
    kwargs = {"n": k, "temperature": temperature}
    if max_len is not None:
        kwargs["max_len"] = max_len
    samples = model.sample(ctx, task, **kwargs)
    cands = [Candidate(tokens=[int(t) for t in s]) for s in samples]
    passing = [c for c in cands if judge(c)]
    return BestOfKResult(winner=passing[0] if passing else None,
                         n_passing=len(passing),
                         status="selected" if passing else "none_passed",
                         candidates=cands)
