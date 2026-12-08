"""Probe P1 (scripts/writer_exp/p1_codes.py): where a unit is read, what the body is given in the hole, that
the loss reaches the adapters, the head and the projection and nothing of the base, and the floor.

Every test can fail: the unit places are worked by hand on four level sizes; the latent is summed by a fake
codebook whose arithmetic is visible; the two ways are told apart by changing only the latent (soft) or only
the tokens (text); the gradients are read parameter by parameter.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.writer_exp import data as DT      # noqa: E402
from scripts.writer_exp import p1_codes as P1  # noqa: E402
from scripts.writer_exp import targets as TG   # noqa: E402
from src.lora import LoRALinear, inject_lora   # noqa: E402

VOCAB, WIDTH = 300, 16
N_CODES = 8


def tiny_lm() -> nn.Module:
    """The shape of a language model as the script uses it: `base_model` takes ids or input vectors and gives
    states; one Linear sits under `.layers.`, so inject_lora finds it."""
    class Base(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(VOCAB, WIDTH)
            self.layers = nn.ModuleList([nn.Module()])
            self.layers[0].q_proj = nn.Linear(WIDTH, WIDTH, bias=False)

        def get_input_embeddings(self):
            return self.emb

        def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None):
            x = self.emb(input_ids) if inputs_embeds is None else inputs_embeds
            return type("Out", (), {"last_hidden_state": self.layers[0].q_proj(x)})()

    class LM(nn.Module):
        def __init__(self):
            super().__init__()
            self.base_model = Base()
            self.lm_head = nn.Linear(WIDTH, VOCAB, bias=False)

    torch.manual_seed(0)
    return LM()


class FakeVQ:
    """Three levels of 4 units, 2-wide embeddings: level i, code c gives the vector [i + 1, c + 1]. Adding a
    level adds its vectors (no upsample: every level already has the page's length)."""
    levels = [4, 4, 4]
    embed_dim = 2

    def __init__(self):
        self.embeddings = nn.ModuleList()
        for i in range(3):
            e = nn.Embedding(N_CODES, 2)
            with torch.no_grad():
                e.weight.copy_(torch.stack([torch.arange(N_CODES) * 0 + i + 1, torch.arange(N_CODES) + 1], 1).float())
            self.embeddings.append(e)

    def get_next_autoregressive_input(self, i, z_hat, emb):
        return z_hat + emb, z_hat + emb


def test_unit_rows_are_worked_by_hand():
    span = DT.Span(3, 6)                                     # tokens 3, 4, 5 of an 8-token page
    u, p = P1.unit_rows(2, 8, span)
    assert list(u) == [0, 1] and list(p) == [0, 2]           # unit 0 ends at token 3, unit 1 at token 5
    u, p = P1.unit_rows(4, 8, span)
    assert list(u) == [1, 2] and list(p) == [0, 2]           # [2,4) ends at 3; [4,6) ends at 5
    u, p = P1.unit_rows(1, 8, span)
    assert list(u) == [0] and list(p) == [2]
    u, p = P1.unit_rows(8, 8, span)
    assert list(u) == [3, 4, 5] and list(p) == [0, 1, 2]
    u, p = P1.unit_rows(4, 8, DT.Span(0, 8))
    assert list(u) == [0, 1, 2, 3] and list(p) == [1, 3, 5, 7]


def test_hole_span_stays_inside_and_split_by_language():
    for seed in range(20):
        s = P1.hole_span(100, 30, random.Random(seed))
        assert 0 <= s.a and s.b <= 100 and s.len == 30
    teach, judge = P1.split_by_language(["py", "py", "py", "c", "c", "c"], 2)
    assert teach == [0, 1, 3, 4] and judge == [2, 5]


def test_cum_latent_sums_the_levels_before_k_and_nothing_else():
    vq = FakeVQ()
    codes = [torch.tensor([[1, 2, 3, 4]]), torch.tensor([[5, 6, 7, 0]]), torch.tensor([[2, 2, 2, 2]])]
    assert float(P1.cum_latent(vq, codes, 0).abs().sum()) == 0.0
    z1 = P1.cum_latent(vq, codes, 1)
    assert torch.equal(z1[0, 0], torch.tensor([1.0, 2.0]))            # level 0, code 1
    z2 = P1.cum_latent(vq, codes, 2)
    assert torch.equal(z2[0, 0], torch.tensor([1.0, 2.0]) + torch.tensor([2.0, 6.0]))
    assert torch.equal(P1.cum_latent(vq, codes, 3)[0, 3], torch.tensor([1.0, 5.0]) + torch.tensor([2.0, 1.0]) + torch.tensor([3.0, 3.0]))


def test_the_soft_way_reads_the_latent_and_the_text_way_the_tokens():
    model, soft = tiny_lm(), P1.SoftIn(2, WIDTH)
    ctx = torch.tensor([[3, 4, 5]])
    a = P1.body_state(model, soft, "soft", ctx, torch.zeros(1, 2, 2))
    b = P1.body_state(model, soft, "soft", ctx, torch.ones(1, 2, 2))
    assert a.shape == (1, 5, WIDTH) and not torch.allclose(a[:, 3:], b[:, 3:]) and torch.allclose(a[:, :3], b[:, :3])
    c = P1.body_state(model, soft, "text", ctx, torch.tensor([[10, 11]]))
    d = P1.body_state(model, soft, "text", ctx, torch.tensor([[12, 13]]))
    assert not torch.allclose(c[:, 3:], d[:, 3:]) and torch.allclose(c[:, :3], d[:, :3])
    want = model.base_model.layers[0].q_proj(model.base_model.get_input_embeddings()(torch.tensor([10])))[0]
    assert torch.allclose(c[0, 3], want)                            # the text way shows the body plain tokens


def test_the_soft_way_works_on_a_half_precision_body_without_autocast():
    """The latent is full precision, the body half: the projection's output must take the body's precision,
    or the first layer refuses it (found by the processor dry run on 8 December)."""
    model, soft = tiny_lm().to(torch.bfloat16), P1.SoftIn(2, WIDTH)
    state = P1.body_state(model, soft, "soft", torch.tensor([[3, 4, 5]]), torch.randn(1, 2, 2))
    assert state.shape == (1, 5, WIDTH) and state.dtype == torch.bfloat16 and torch.isfinite(state.float()).all()
    text = P1.body_state(model, soft, "text", torch.tensor([[3, 4, 5]]), torch.tensor([[10, 11]]))
    assert text.dtype == torch.bfloat16
    logits = P1.code_logits(model, P1.CodeHead(WIDTH, N_CODES, 3), soft, "soft", torch.tensor([[3, 4, 5]]),
                            torch.randn(1, 2, 2), torch.tensor([0, 1]), 1)
    assert logits.shape == (1, 2, N_CODES) and torch.isfinite(logits).all()     # the scoring path end to end


def test_the_head_reads_the_hole_not_the_context():
    """The tiny body's state at a place depends on that place's input only, so the scores of the hole's units
    must follow the hole's tokens and ignore the context's."""
    model, head, soft = tiny_lm(), P1.CodeHead(WIDTH, N_CODES, 3), P1.SoftIn(2, WIDTH)
    rows = torch.tensor([0, 1])
    a = P1.code_logits(model, head, soft, "text", torch.tensor([[3, 4, 5]]), torch.tensor([[10, 11]]), rows, 2)
    b = P1.code_logits(model, head, soft, "text", torch.tensor([[3, 4, 5]]), torch.tensor([[12, 13]]), rows, 2)
    c = P1.code_logits(model, head, soft, "text", torch.tensor([[7, 8, 9]]), torch.tensor([[10, 11]]), rows, 2)
    assert not torch.allclose(a, b) and torch.allclose(a, c)


def test_accumulate_averages_the_lessons_and_reaches_the_adapters():
    """The whole teaching path on the tiny body: two lessons, the mean of their losses, the adapters moved."""
    model = tiny_lm()
    inject_lora(model, 2, 4)
    head, soft = P1.CodeHead(WIDTH, N_CODES, 3), P1.SoftIn(2, WIDTH)
    parts = {"ctx": torch.tensor([[3, 4, 5]]), "hole": torch.ones(1, 2, 2), "rows": torch.tensor([0, 1]), "k": 1,
             "target": torch.tensor([[2, 3]])}
    alone = [float(P1.lesson_loss(P1.code_logits(model, head, soft, "soft", **{k: v for k, v in parts.items() if k != "target"}),
                                                 parts["target"]).detach())]
    run = P1.accumulate(model, head, soft, "soft", lambda rng: dict(parts), random.Random(0), 2, torch.device("cpu"), False)
    assert abs(run - alone[0]) < 1e-5                                   # two equal lessons: the mean is the one loss
    assert any(float(m.B.grad.abs().sum()) > 0 for m in model.modules() if isinstance(m, LoRALinear))
    assert float(head.bias.grad.abs().sum()) > 0 and float(soft.proj.weight.grad.abs().sum()) > 0
    zero = P1.accumulate(model, head, soft, "soft", lambda rng: {**parts, "hole": torch.zeros(1, 2, 2)}, random.Random(0), 1,
                         torch.device("cpu"), False)
    assert np.isfinite(zero)                                             # level 1's latent is all zeros: still a finite loss


def test_loss_reaches_the_adapters_the_head_and_the_projection_only():
    model = tiny_lm()
    inject_lora(model, 2, 4)
    head, soft = P1.CodeHead(WIDTH, N_CODES, 3), P1.SoftIn(2, WIDTH)
    base_w = model.base_model.layers[0].q_proj.base.weight
    logits = P1.code_logits(model, head, soft, "soft", torch.tensor([[3, 4, 5]]), torch.randn(1, 2, 2), torch.tensor([0, 1]), 1)
    assert logits.shape == (1, 2, N_CODES)
    P1.lesson_loss(logits, torch.tensor([[1, 2]])).backward()
    loras = [m for m in model.modules() if isinstance(m, LoRALinear)]
    assert loras and all(m.B.grad is not None and float(m.B.grad.abs().sum()) > 0 for m in loras)
    assert all(m.A.grad is not None for m in loras)                  # zero at the start by construction (B = 0), but reached
    assert base_w.grad is None or float(base_w.grad.abs().sum()) == 0.0
    assert float(head.w.weight.grad.abs().sum()) > 0 and float(head.bias.grad.abs().sum()) > 0
    assert float(soft.proj.weight.grad.abs().sum()) > 0


def test_head_bias_belongs_to_its_level_and_the_loss_is_the_mean():
    torch.manual_seed(1)
    head = P1.CodeHead(WIDTH, N_CODES, 3)
    h = torch.randn(2, WIDTH)
    before = [head(h, k) for k in range(3)]
    with torch.no_grad():
        head.bias[1].add_(5.0)
    assert torch.allclose(head(h, 0), before[0]) and torch.allclose(head(h, 2), before[2])
    assert torch.allclose(head(h, 1) - before[1], torch.full((2, N_CODES), 5.0))
    logits = torch.tensor([[[1.0, 0.0]], [[0.0, 3.0]]])
    want = 0.5 * (-torch.log(torch.tensor([0.7310586])) - torch.log(torch.tensor([0.0474259])))
    assert abs(float(P1.lesson_loss(logits, torch.tensor([[0], [0]]))) - float(want)) < 1e-5


def test_the_head_bias_starts_at_the_log_frequencies_of_the_teaching_pages():
    """Levels [2, 1], three pages. Level 0 holds the codes 1,1,1,2,0,2 (three ones, two twos, a zero); level 1
    holds 1,2,2. The bias must be the logarithm of those shares, each level its own, finite for a code never
    seen, argmax the most frequent."""
    head = P1.CodeHead(WIDTH, N_CODES, 2)
    bank = torch.tensor([[1, 1, 1], [1, 2, 2], [0, 2, 2]])       # levels [2, 1]: three columns a page
    P1.init_head_bias(head, bank, [2, 1])
    want0 = {1: np.log(3 / 6), 2: np.log(2 / 6), 0: np.log(1 / 6)}
    want1 = {2: np.log(2 / 3), 1: np.log(1 / 3)}
    assert all(abs(float(head.bias[0, c]) - v) < 1e-6 for c, v in want0.items())
    assert all(abs(float(head.bias[1, c]) - v) < 1e-6 for c, v in want1.items())
    assert torch.isfinite(head.bias).all() and head.bias[0].argmax().item() == 1 and head.bias[1].argmax().item() == 2
    assert float(head.bias[1, 0]) < -18.0 and float(head.bias[0, 5]) < -18.0   # codes never seen: the log of 1e-9
    source = Path(P1.__file__).read_text()
    assert "init_head_bias(head, bank[teach_idx], levels)" in source      # the wiring: never the judged pages
    assert "init_head_bias(head, bank[judge_idx]" not in source


def test_entropy_loss_and_the_hard_units_by_hand():
    """Level 0 holds the codes 1,1,1,2,0,2 and level 1 holds 1,2,2 (levels [2, 1], three pages). The entropy
    must be the hand value, finite for a code never seen; the loss of the true code the hand value; the hard
    units (true code not the most frequent) counted by hand for two choices of the most frequent code."""
    bank = torch.tensor([[1, 1, 1], [1, 2, 2], [0, 2, 2]])
    h = P1.level_entropy(bank, [2, 1], N_CODES)
    assert abs(float(h[0]) - (-(3 / 6) * np.log(3 / 6) - (2 / 6) * np.log(2 / 6) - (1 / 6) * np.log(1 / 6))) < 1e-5
    assert abs(float(h[1]) - (-(1 / 3) * np.log(1 / 3) - (2 / 3) * np.log(2 / 3))) < 1e-5 and torch.isfinite(h).all()
    ce = P1.true_code_ce(torch.tensor([[[1.0, 0.0]], [[0.0, 3.0]]]), torch.tensor([[0], [1]]))
    assert torch.allclose(ce, torch.tensor([[0.3133], [0.0486]]), atol=1e-4)   # the true codes: 0 in the first, 1 in the second
    pred, tgt = torch.tensor([[0, 1, 2, 0]]), torch.tensor([[0, 1, 1, 2]])
    assert P1.nonmajor_hits(pred, tgt, 0) == (1, 3)        # most frequent 0: units 1, 2, 3 are hard; unit 1 is right
    assert P1.nonmajor_hits(pred, tgt, 1) == (1, 2)        # most frequent 1: units 0, 3 are hard; unit 0 is right
    source = Path(P1.__file__).read_text()
    assert 'final["level_entropy"][k] - final["level_ce"][k]' in source   # the gain: entropy minus the model's loss


def test_majority_code_and_the_floor():
    levels = [2, 1]
    bank = torch.tensor([[1, 1, 0], [1, 2, 0], [3, 1, 2]])
    assert P1.majority_codes(bank, levels, N_CODES).tolist() == [1, 0]
    codes = TG.split_codes(bank, levels)
    picked = [(np.array([0, 1]), np.array([0, 0])), (np.array([0]), np.array([0]))]
    assert P1.floor_level({}, codes, picked, [1, 0]) == [round(100 * 4 / 6, 2), round(100 * 2 / 3, 2)]   # 1,1,1,2,3,1 and 0,0,2
