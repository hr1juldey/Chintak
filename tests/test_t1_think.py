"""Arm THINK-FIRST, test T1 (scripts/writer_exp/t1_think.py): the lesson's layout (the hole's true text never
stands in the context), the loss on the hole's answers only and reaching the adapters only, the draft spliced
into the page, and the per-level count of a draft's codes.

Every test can fail: the layout test compares the context with the page maker's own fill-in-the-middle layout
(a marker dropped or the hole left in shows up at once); the loss test works the same cross-entropy by hand
on the same rows (a row off, or a loss over the whole page, differs); the adapter test reads the gradients
(the base must stay untouched); the code count is worked by hand on three levels.
"""
from __future__ import annotations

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
from scripts.writer_exp import t1_think as T1  # noqa: E402
from src.lora import inject_lora               # noqa: E402

VOCAB, WIDTH = 300, 16
MARKERS = DT.Markers(prefix=253, suffix=254, middle=255, pad=256)
STOP = 257


def tiny_lm() -> nn.Module:
    """The shape of a language model as the script uses it: `base_model` turns ids into states and `lm_head`
    states into scores; one targeted Linear sits under `.layers.`, so inject_lora finds it."""
    class Base(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(VOCAB, WIDTH)
            self.layers = nn.ModuleList([nn.Module()])
            self.layers[0].q_proj = nn.Linear(WIDTH, WIDTH, bias=False)

        def forward(self, input_ids, attention_mask):
            h = self.layers[0].q_proj(self.emb(input_ids))
            return type("Out", (), {"last_hidden_state": h})()

    class LM(nn.Module):
        def __init__(self):
            super().__init__()
            self.base_model = Base()
            self.lm_head = nn.Linear(WIDTH, VOCAB, bias=False)

        def forward(self, input_ids, attention_mask):
            return self.lm_head(self.base_model(input_ids, attention_mask).last_hidden_state)

    torch.manual_seed(0)
    return LM()


def test_lesson_keeps_the_hole_out_of_the_context_and_scores_its_answers():
    page = np.arange(100, 200, dtype=np.int64)                 # no token equals a marker or the stop
    span = DT.Span(30, 40)
    ids, first, n = T1.lesson(page, span, MARKERS, STOP)
    ctx = DT.build_context(page, "span", MARKERS, span=span)[0]
    assert ids.dtype == np.int64 and list(ids[:len(ctx)]) == list(ctx)
    assert list(ids[len(ctx):]) == list(page[30:40]) + [STOP]
    assert first == len(ctx) - 1 and n == span.len + 1          # the hole's tokens and the stop
    assert int(ids[first]) == MARKERS.middle


def test_hole_loss_is_the_hole_answers_only():
    model = tiny_lm()
    page = np.arange(60, 160, dtype=np.int64)
    ids, first, n = T1.lesson(page, DT.Span(20, 26), MARKERS, STOP)
    t = torch.from_numpy(ids)
    loss = T1.hole_loss(model, t, first, n)
    state = model.base_model(t[None], torch.ones_like(t)[None]).last_hidden_state[0, first:first + n]
    want = F.cross_entropy(model.lm_head(state), t[first + 1:first + 1 + n])
    assert torch.allclose(loss, want, atol=1e-6)
    whole = F.cross_entropy(model.lm_head(model.base_model(t[None], torch.ones_like(t)[None]).last_hidden_state[0, :-1]), t[1:])
    assert not torch.allclose(loss, whole, atol=1e-3)            # a loss over the page is another number


def test_hole_loss_reaches_the_adapters_and_never_the_base():
    model = tiny_lm()
    loras = inject_lora(model, r=2, alpha=4)
    for p in model.parameters():
        p.requires_grad_(False)
    for m in loras:
        m.A.requires_grad_(True)
        m.B.requires_grad_(True)
    page = np.arange(60, 160, dtype=np.int64)
    ids, first, n = T1.lesson(page, DT.Span(20, 26), MARKERS, STOP)
    T1.hole_loss(model, torch.from_numpy(ids), first, n).backward()
    a, b = loras[0].A.grad, loras[0].B.grad
    assert a is not None and b is not None and float(b.abs().sum()) > 0     # B moves at the first step (B starts at zero)
    assert model.base_model.emb.weight.grad is None and model.lm_head.weight.grad is None
    assert loras[0].base.weight.grad is None


def test_draft_page_puts_the_draft_in_the_hole_and_refuses_a_short_draft():
    page = np.arange(20, dtype=np.int64)
    out = T1.draft_page(page, DT.Span(5, 9), [90, 91, 92, 93, 94])       # a long draft is cut to the hole
    assert list(out) == [*range(5), 90, 91, 92, 93, *range(9, 20)]
    with pytest.raises(ValueError):
        T1.draft_page(page, DT.Span(5, 9), [90, 91])


def test_level_hits_counts_the_units_that_touch_the_hole():
    levels = [1, 2, 4]                                       # the page has 8 tokens, the hole is tokens 2 and 3
    page_len, span = 8, DT.Span(2, 4)
    truth = torch.tensor([[7, 3, 5, 0, 1, 2, 0]])
    draft = truth.clone()
    draft[0, 4] = 9                                          # level 4, the hole's unit
    hits, units = T1.level_hits(draft, truth, levels, span, page_len)
    assert units == [1, 1, 1] and hits == [1, 1, 0]              # only the fine level's unit is wrong
    draft[0, 1] = 9                                          # level 2, the hole's unit
    draft[0, 6] = 9                                          # level 4, a unit outside the hole: not counted
    hits, units = T1.level_hits(draft, truth, levels, span, page_len)
    assert hits == [1, 0, 0] and units == [1, 1, 1]


def test_learning_rate_warms_up_then_falls_to_a_tenth():
    assert T1.lr_at(1, 10, 1e-3, 100) == pytest.approx(1e-4) and T1.lr_at(10, 10, 1e-3, 100) == pytest.approx(1e-3)
    assert T1.lr_at(100, 10, 1e-3, 100) == pytest.approx(1e-4)
    assert T1.lr_at(50, 10, 1e-3, 100) > T1.lr_at(90, 10, 1e-3, 100) > T1.lr_at(100, 10, 1e-3, 100)
    assert T1.STOP_TOKEN == "<|endoftext|>" and T1.BAND_SPLIT == 31
