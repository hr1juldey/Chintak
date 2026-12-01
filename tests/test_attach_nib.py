"""Contract: self-confidence selection picks the candidate the model
itself assigns the highest mean log-prob (no gold)."""
import inspect

import torch


class StubModel:
    """__call__(ctx, task, ti) -> logits favoring rows that repeat the
    SHIFTED input (a self-consistent writer), like a real nn.Module."""
    def __call__(self, ctx, task, ti):
        B, n = ti.shape
        logits = torch.zeros(B, n, 4)
        for b in range(B):
            for j in range(n):
                logits[b, j, ti[b, j]] = 5.0
        return logits


def test_selfconf_pick_prefers_self_consistent_candidate():
    from scripts.attach_nib import selfconf_pick
    m = StubModel()
    ctx = torch.zeros(1, 8, dtype=torch.long)
    task = torch.zeros(1, 4, 8)
    # candidate A: constant 1s (self-consistent under the stub)
    a = torch.ones(1, 6, dtype=torch.long)
    # candidate B: alternating (stub scores it lower)
    b = torch.tensor([[1, 2, 1, 2, 1, 2]])
    cands = torch.cat([a, b])
    assert selfconf_pick(m, ctx, task, cands) == 0


def test_selfconf_pick_takes_no_gold_arguments():
    from scripts.attach_nib import selfconf_pick
    params = list(inspect.signature(selfconf_pick).parameters)
    assert params == ["model", "ctx", "task", "cands"]
