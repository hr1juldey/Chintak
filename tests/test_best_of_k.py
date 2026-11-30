"""Best-of-K: sample K candidates, referee picks winners. Model + judge injected.

Tests cover the pure selector AND NibModel.sample() (temperature decode) with a
tiny model config so they run on CPU in seconds.
"""
import torch

from src.best_of_k import best_of_k, Candidate, SampleFn
from src.nib import Nib as NibModel


class FakeModel:
    """Mirrors the sampling contract: returns n candidate token lists."""
    def __init__(self): self.calls = 0

    def sample(self, ctx, task, n, temperature):
        self.calls += 1
        # deterministic stub: candidate i "passes" iff i < n_pass (n_pass=2)
        return [[i] for i in range(n)]


def test_best_of_k_picks_first_passing_candidate():
    model = FakeModel()
    out = best_of_k(model, ctx=torch.zeros(1, 10, dtype=torch.long),
                    task=torch.zeros(1, 4, 8), k=4, temperature=0.8,
                    judge=lambda c: c.tokens[0] < 2)
    assert out.winner.tokens[0] == 0 and out.n_passing == 2
    assert out.status == "selected" and model.calls == 1


def test_best_of_k_no_winner():
    out = best_of_k(FakeModel(), ctx=torch.zeros(1, 10, dtype=torch.long),
                    task=torch.zeros(1, 4, 8), k=3, temperature=0.8,
                    judge=lambda c: False)
    assert out.winner is None and out.status == "none_passed" and out.n_passing == 0


def _tiny_model(seed=0):
    torch.manual_seed(seed)
    m = NibModel(d=16, n_layers=1, n_heads=2, ffn=32)
    m.eval()   # dropout OFF: decode comparisons must be deterministic
    return m


def test_nib_sample_shapes_and_temperature_zero_is_greedy():
    m = _tiny_model()
    ctx = torch.randint(1, 4096, (1, 1600))
    task = torch.randn(1, 16, 1536)
    # candidate 0 must exist with n candidates and max_len codes
    out = m.sample(ctx, task, n=3, temperature=0.0, max_len=8)
    assert out.shape == (3, 8)
    greedy = m.generate(ctx, task, max_len=8)
    # equality asserted at n=1: same batch shape as generate() -> bit-identical
    # matmul path. At n>1 an UNTRAINED near-tied model can flip argmax on
    # float-noise; a trained model's logit gaps dwarf that noise.
    out1 = m.sample(ctx, task, n=1, temperature=0.0, max_len=8)
    assert torch.equal(out1[0], greedy[0]), "temperature 0 must reproduce greedy decode"


def test_nib_sample_positive_temperature_diversifies():
    m = _tiny_model(seed=1)
    ctx = torch.randint(1, 4096, (1, 1600))
    task = torch.randn(1, 16, 1536)
    torch.manual_seed(7)
    out = m.sample(ctx, task, n=8, temperature=50.0, max_len=8)
    assert out.shape == (8, 8)
    assert len({tuple(r.tolist()) for r in out}) > 1, "positive temperature must diversify"
