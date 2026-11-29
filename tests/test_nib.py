"""Nib v0 model laws: parameter budget, output shape, block-causality.

Causality is the load-bearing property (N4 failure class): the model must
predict target position i WITHOUT seeing target positions > i. The test
mutates the future of tgt_in and asserts the early logits are unchanged —
this catches attention-mask convention mistakes, which produce
plausible-looking training but a broken generate().
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def make():
    from src.nib import Nib
    torch.manual_seed(0)
    return Nib()


def test_param_budget():
    m = make()
    n = sum(p.numel() for p in m.parameters())
    assert 45e6 < n < 70e6, f"params {n/1e6:.1f}M outside 45-70M budget"


def test_output_shape():
    m = make().eval()
    B = 2
    ctx = torch.randint(0, 4096, (B, 1600))
    task = torch.randn(B, 16, 1536)
    tgt_in = torch.randint(0, 4096, (B, 800))
    with torch.no_grad():
        logits = m(ctx, task, tgt_in)
    assert logits.shape == (B, 800, 4096)


def test_block_causality():
    m = make().eval()
    torch.manual_seed(1)
    ctx = torch.randint(0, 4096, (1, 1600))
    task = torch.randn(1, 16, 1536)
    tgt_in = torch.randint(0, 4096, (1, 800))
    with torch.no_grad():
        a = m(ctx, task, tgt_in)
        tgt_in2 = tgt_in.clone()
        tgt_in2[:, 500:] = (tgt_in2[:, 500:] + 7) % 4096
        b = m(ctx, task, tgt_in2)
    # predicting position < 500 must not see positions >= 500
    diff = (a[:, :500] - b[:, :500]).abs().max()
    assert diff < 1e-4, f"future leaked into past: max diff {diff:.2e}"


def test_context_visible_to_first_target():
    m = make().eval()
    torch.manual_seed(2)
    task = torch.randn(1, 16, 1536)
    tgt_in = torch.randint(0, 4096, (1, 800))
    c1 = torch.randint(0, 4096, (1, 1600))
    c2 = c1.clone()
    c2[:, 900:] = (c2[:, 900:] + 11) % 4096
    with torch.no_grad():
        a = m(c1, task, tgt_in)
        b = m(c2, task, tgt_in)
    # the WHOLE context (and task) must be visible when predicting target 0
    assert (a[:, :10] - b[:, :10]).abs().max() > 1e-4, \
        "context not visible — mask blocks conditioning"


def test_generate_partial_prefix_mask():
    """generate() forwards partial tgt prefixes; the (S,S) buffer must be
    sliced to the live length (found by nib_demo 2026-11-29: merge_masks
    shape error at seq 1617)."""
    import torch
    m = make().eval()
    ctx = torch.zeros(1, 1600, dtype=torch.long)
    task = torch.zeros(1, 16, 1536)
    with torch.no_grad():
        out = m.generate(ctx, task, max_len=3)
    assert out.shape == (1, 3)
    assert out.dtype == torch.long


def test_shift_right_contract():
    """F17: input position j = code j-1; position 0 = pad."""
    from src.nib import shift_right
    t = torch.tensor([[5, 6, 7, 8]])
    s = shift_right(t)
    assert s.tolist() == [[0, 5, 6, 7]]


def test_generate_consistent_with_shifted_teacher_forcing():
    """generate step i must equal teacher-forced prediction at position i
    given the generated prefix (the contract the old wiring broke)."""
    m = make().eval()
    ctx = torch.zeros(1, 1600, dtype=torch.long)
    task = torch.zeros(1, 16, 1536)
    with torch.no_grad():
        out = m.generate(ctx, task, max_len=4)
        pad = torch.zeros(1, 1, dtype=torch.long)
        t_in = torch.cat([pad, out[:, :3]], dim=1)
        logits = m(ctx, task, t_in)
    assert torch.equal(logits[:, 3].argmax(-1), out[:, 3])
