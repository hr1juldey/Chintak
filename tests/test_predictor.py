"""The predictor (plan docs/design/PREDICTOR_LADDER_PLAN_2026-12-11.md, sections 3 to 6).

Every test names the lie it tries to catch. The fixtures are toys: a codebook of two levels, 3 and 6 units,
5 codes a level, width 4, a page of 12 tokens. The toys follow the reference's own generator loop
(quant.py:702-712): a unit of level i covers full / levels[i] positions.
"""
from __future__ import annotations

import ast
import math
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from scripts.writer_exp import data as DT
from scripts.writer_exp import predictor as PD
from scripts.writer_exp import targets as TG

ROOT = Path(__file__).resolve().parents[1]
LEVELS, V, E, PAGE = [3, 6], 5, 4, 12          # a unit of level 1 covers 4 tokens, of level 2 covers 2
REAL = [1, 1, 2, 2, 2, 3, 4, 5, 6, 7, 9, 12, 15, 18, 23, 29, 36, 45, 56, 70, 88, 109, 137, 171, 214, 268, 335, 419,
        524, 655, 819] + [1024] * 17


class ToyVQ:
    """The reference's generator loop on a toy: the upsample is a repeat; the next level's input is the area
    pool of the sum."""

    def __init__(self, levels=LEVELS, v=V, e=E, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.levels, self.embed_dim = list(levels), e
        self.embeddings = nn.ModuleList([nn.Embedding(v, e) for _ in levels])
        for emb in self.embeddings:
            with torch.no_grad():
                emb.weight.copy_(torch.randn(v, e, generator=g))

    def get_next_autoregressive_input(self, i, z_hat, z_q_level):
        out = z_hat + z_q_level.repeat_interleave(self.levels[-1] // self.levels[i], dim=1)
        return out, PD.pool(out, self.levels[i + 1]) if i + 1 < len(self.levels) else out


class RecordingVQ(ToyVQ):
    """A stand-in for the quantizer that writes down every code embedding it is handed."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.seen = []

    def get_next_autoregressive_input(self, i, z_hat, z_q_level):
        self.seen.append((i, z_q_level.clone()))
        return super().get_next_autoregressive_input(i, z_hat, z_q_level)


class ToyEncoder(nn.Module):
    """A contextual toy of the codebook's encoder: a token's latent mixes its neighbours', as a real encoder's does."""

    def __init__(self, vocab=50, e=E, seed=1):
        super().__init__()
        self.emb = nn.Embedding(vocab, e)
        with torch.no_grad():
            self.emb.weight.copy_(torch.randn(vocab, e, generator=torch.Generator().manual_seed(seed)))

    def forward(self, tokens):
        z = self.emb(tokens).transpose(1, 2)
        return nn.functional.avg_pool1d(z, kernel_size=3, stride=1, padding=1, count_include_pad=False).transpose(1, 2)


class ToyDecoderModel:
    """What targets.readout_tokens needs of a release model: a decoder with an output layer."""

    def __init__(self, vocab=50, e=E, seed=2):
        dec = SimpleNamespace(up=None, wpe=None, middle_block=nn.Identity(), extra_blocks=[], ln_f=nn.Identity(),
                              output_layer=nn.Linear(e, vocab))
        with torch.no_grad():
            dec.output_layer.weight.copy_(torch.randn(vocab, e, generator=torch.Generator().manual_seed(seed)))
        self.decoder = dec


def gen(seed):
    return torch.Generator().manual_seed(seed)


def cum(vq, codes, k):
    """The sum of the codes of levels 0..k-1 at page resolution, by hand."""
    z = torch.zeros(codes[0].shape[0], vq.levels[-1], vq.embed_dim)
    for i in range(k):
        z = z + vq.embeddings[i](codes[i]).repeat_interleave(vq.levels[-1] // vq.levels[i], dim=1)
    return z


def model_of(vq, width=16, layers=2, heads=2, ffn="swiglu", seed=0):
    torch.manual_seed(seed)
    return PD.CodePredictor(vq.levels, V, [emb.weight for emb in vq.embeddings], width=width, layers=layers,
                            heads=heads, ffn=ffn)


def inputs_of(vq, codes, z, span, levels=LEVELS, page_len=PAGE):
    return PD.page_inputs(vq, codes, z, PD.level_masks(span, levels, page_len), levels)


def batch(vq, n=4, seed=5, ctx=PAGE):
    g = gen(seed)
    return torch.randint(V, (n, sum(vq.levels)), generator=g), torch.randn(n, ctx, E, generator=g)


def test_t1_shapes_logits_are_pages_by_units_by_the_codes_of_that_level():
    vq = ToyVQ()
    model = model_of(vq)
    codes, z = batch(vq, n=2)
    inp = inputs_of(vq, codes, z, DT.Span(2, 5))
    assert [tuple(t.shape) for t in inp["x"]] == [(2, 3, E), (2, 6, E)]
    assert inp["frame"][1].shape == (2, 6, E) and inp["hole"][1].shape == (2, 6)
    h = model(inp["x"][1], inp["frame"][1], inp["hole"][1], 1)
    assert h.shape == (2, 6, 16) and model.code_logits(h, 1).shape == (2, 6, V)
    assert torch.isfinite(h).all() and torch.isfinite(model.code_logits(h, 0)).all()


def test_t2_it_learns_a_hand_made_truth():
    vq = ToyVQ()
    model = model_of(vq, width=32)
    codes, z = batch(vq)
    inp = inputs_of(vq, codes, z, DT.Span(0, PAGE))                    # the whole page is the hole
    teacher = TG.split_codes(codes, LEVELS)
    teacher[1] = inp["frame"][1].argmax(-1) % V                       # the truth is a function of what it sees
    opt = torch.optim.Adam(model.parameters(), lr=3e-2)
    for _ in range(200):
        loss, info = PD.band_loss(model, inp, teacher, which=[2])
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert float(loss.detach()) < 0.1, float(loss.detach())
    assert info["units"] == 24 and info["right"] == 24


def test_t3_no_hole_raises_never_a_silent_zero():
    vq = ToyVQ()
    model = model_of(vq)
    codes, z = batch(vq)
    inp = inputs_of(vq, codes, z, DT.Span(4, 4))                        # an empty hole
    with pytest.raises(ValueError):
        PD.band_loss(model, inp, TG.split_codes(codes, LEVELS), which=[1, 2])
    with pytest.raises(ValueError):
        PD.band_loss(model, inp, TG.split_codes(codes, LEVELS), which=[3])   # no such level
    with pytest.raises(ValueError):
        PD.band_loss(model, inp, TG.split_codes(codes, LEVELS), which=[])    # nothing asked


def test_t4a_the_frame_hole_rows_are_exactly_zero_and_the_rest_is_untouched():
    z = torch.randn(3, PAGE, E, generator=gen(9))
    frame = PD.frame_latent(z, DT.Span(2, 5))
    assert torch.equal(frame[:, 2:5], torch.zeros(3, 3, E)) and torch.equal(frame[:, :2], z[:, :2])
    assert torch.equal(frame[:, 5:], z[:, 5:]) and not torch.equal(z[:, 2:5], torch.zeros(3, 3, E))   # the input is not touched


def test_t4b_no_leak_pages_that_differ_only_inside_the_hole_give_the_same_inputs():
    enc, vq = ToyEncoder(), ToyVQ()
    model = model_of(vq)
    a = torch.randint(1, 50, (2, PAGE), generator=gen(4))
    b = a.clone()
    b[1, 2:5] = torch.tensor([7, 8, 9])                                 # the two pages differ ONLY in the hole
    span = DT.Span(2, 5)
    raw = enc(torch.stack([a[1], b[1]]))                                # without blanking the toy encoder mixes the hole in
    assert not torch.allclose(raw[0], raw[1]), "the toy encoder is not contextual: this test could not fail"
    frames = PD.frame_of(enc, torch.stack([a[1], b[1]]), span, pad_id=0)
    assert torch.equal(frames[0], frames[1]) and torch.equal(frames[:, 2:5], torch.zeros(2, 3, E))
    codes, _ = batch(vq, n=1, seed=5)
    i1 = inputs_of(vq, codes, frames[0][None], span)
    i2 = inputs_of(vq, codes, frames[1][None], span)
    assert torch.equal(i1["frame"][1], i2["frame"][1])
    assert torch.equal(model.code_logits(model(i1["x"][1], i1["frame"][1], i1["hole"][1], 1), 1),
                       model.code_logits(model(i2["x"][1], i2["frame"][1], i2["hole"][1], 1), 1))


def test_t4c_the_level_own_code_and_the_finer_ones_are_nowhere_in_its_input():
    vq = ToyVQ()
    codes, z = batch(vq, n=2)
    before = inputs_of(vq, codes, z, DT.Span(2, 5))
    changed = codes.clone()
    changed[:, LEVELS[0]:] = (changed[:, LEVELS[0]:] + 1) % V            # level 2's codes moved
    after = inputs_of(vq, changed, z, DT.Span(2, 5))
    assert torch.equal(before["x"][1], after["x"][1]) and torch.equal(before["x"][0], after["x"][0])
    earlier = codes.clone()
    earlier[:, :LEVELS[0]] = (earlier[:, :LEVELS[0]] + 1) % V            # level 1's codes moved
    moved = inputs_of(vq, earlier, z, DT.Span(2, 5))
    assert not torch.equal(before["x"][1], moved["x"][1])               # and level 1 IS in level 2's input


def test_t4d_a_truth_that_lives_only_in_the_hole_is_not_learned_on_pages_it_never_saw():
    vq = ToyVQ()
    model = model_of(vq, width=32, seed=1)
    span = DT.Span(2, 5)
    codes, z = batch(vq, n=64, seed=6)
    inp = inputs_of(vq, codes, z, span)
    teacher = TG.split_codes(codes, LEVELS)
    teacher[1] = torch.randint(V, (64, LEVELS[1]), generator=gen(77))    # independent of everything it sees
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(100):
        loss, _ = PD.band_loss(model, inp, teacher, which=[2])
        opt.zero_grad()
        loss.backward()
        opt.step()
    fresh_codes, fresh_z = batch(vq, n=64, seed=66)                      # pages it never trained on
    fresh = TG.split_codes(fresh_codes, LEVELS)
    fresh[1] = torch.randint(V, (64, LEVELS[1]), generator=gen(78))
    with torch.no_grad():
        held, _ = PD.band_loss(model, inputs_of(vq, fresh_codes, fresh_z, span), fresh, which=[2])
    assert float(held) > 0.8 * math.log(V), float(held)                 # nothing about them was in what it saw
    assert float(loss.detach()) < 0.8 * math.log(V)                     # and it did memorise the pages it saw (F29's trap)


def test_t5_the_floor_scores_a_gain_of_zero():
    vq = ToyVQ()
    model = model_of(vq)
    codes = torch.randint(V, (60, sum(LEVELS)), generator=gen(3))
    z = torch.randn(60, PAGE, E, generator=gen(3))
    PD.to_frequency_head(model, codes, LEVELS)
    inp = inputs_of(vq, codes, z, DT.Span(0, PAGE))                     # the same pages judge
    split = TG.split_codes(codes, LEVELS)
    freq = [c.reshape(-1).bincount(minlength=V).float() / c.numel() for c in split]
    ent = [float(-(f * f.log()).sum()) for f in freq]
    floor = [round(100.0 * float(c.reshape(-1).bincount(minlength=V).max()) / c.numel(), 2) for c in split]
    r = PD.forced_readings(model, inp, split, which=[1, 2],
                           top=[int(c.reshape(-1).bincount(minlength=V).argmax()) for c in split])
    row = PD.readings(which=[1, 2], r=r, baseline={"level_entropy": ent, "floor_pct": floor},
                      levels=LEVELS, taught=(1, 2), mark=2)
    assert abs(row["gain"]) < 0.01, row["gain"]
    assert row["level_gain"] == [pytest.approx(0.0, abs=0.01)] * 2
    assert row["level32_pct"] == pytest.approx(row["floor32"])          # every hole unit: the most frequent code
    assert row["gain_pages"].shape == (60,) and abs(float(row["gain_pages"].mean())) < 0.01
    assert row["hard_pct"] == [0.0, 0.0] and min(row["hard_units"]) > 0   # nothing right where the floor scores nothing


def test_t6_the_walk_feeds_the_model_own_codes_and_the_teacher_elsewhere():
    vq = RecordingVQ()
    model = model_of(vq)
    codes, z = batch(vq, n=2, seed=10)
    span = DT.Span(2, 6)
    mask = PD.level_masks(span, LEVELS, PAGE)
    m0, m1 = mask[0] > 0, mask[1] > 0
    inp = inputs_of(vq, codes, z, span)
    teacher = TG.split_codes(codes, LEVELS)
    vq.seen.clear()                                                     # only what the walk itself hands the quantizer
    out = PD.walk(model, vq, inp, teacher, which=[1, 2])
    assert len(out["codes"]) == 2 and [i for i, _ in vq.seen] == [0, 1]
    own0 = model.code_logits(model(inp["x"][0], inp["frame"][0], inp["hole"][0], 0), 0).argmax(-1)
    assert torch.equal(out["codes"][0][:, m0], own0[:, m0])
    assert torch.equal(out["codes"][0][:, ~m0], teacher[0][:, ~m0])    # outside the hole the teacher's codes stand
    assert out["right"][0] == int((own0[:, m0] == teacher[0][:, m0]).sum()) and out["units"][0] == int(m0.sum()) * own0.shape[0]
    x2 = PD.pool(cum(vq, [out["codes"][0]], 1), LEVELS[1])
    assert not torch.allclose(x2[:, m1], inp["x"][1][:, m1])           # the road has left the teacher's
    own1 = model.code_logits(model(x2, inp["frame"][1], inp["hole"][1], 1), 1).argmax(-1)
    assert torch.equal(out["codes"][1][:, m1], own1[:, m1])
    assert torch.equal(out["codes"][1][:, ~m1], teacher[1][:, ~m1])
    assert torch.equal(vq.seen[0][1], vq.embeddings[0](out["codes"][0]))   # the quantizer was handed level 1's OWN codes
    assert not torch.equal(out["z_hat"], cum(vq, teacher, 2))
    assert torch.equal(out["z_hat"], cum(vq, out["codes"], 2))
    truth = torch.randint(1, 50, (2, PAGE), generator=gen(11))
    dec = ToyDecoderModel()
    truth[:, span.a:span.b] = TG.readout_tokens(dec, cum(vq, teacher, 2)[:, span.a:span.b])   # the page IS the teacher's reading
    own_t, teach_t = PD.free_tokens(dec, out["z_hat"], cum(vq, teacher, 2), truth, span)
    assert own_t.shape == teach_t.shape == (2,)
    assert bool((teach_t == 1.0).all()) and bool(((own_t >= 0) & (own_t < 1.0)).all())   # the teacher reads its own page, the walk's codes do not


def test_t6b_the_walk_on_the_teacher_codes_alone_equals_the_teacher_road():
    vq = RecordingVQ()
    model = model_of(vq)
    codes, z = batch(vq, n=2, seed=12)
    span = DT.Span(0, 0)                                                # no hole: nothing is written
    teacher = TG.split_codes(codes, LEVELS)
    out = PD.walk(model, vq, inputs_of(vq, codes, z, span), teacher, which=[1, 2])
    assert [torch.equal(o, t) for o, t in zip(out["codes"], teacher)] == [True, True]
    assert torch.equal(out["z_hat"], cum(vq, teacher, 2))
    assert out["right"] == [0, 0] and out["units"] == [0, 0]


def test_t7_the_spread():
    one = PD.spread(torch.full((12,), 0.37))
    assert one["low"] == pytest.approx(one["high"]) == pytest.approx(one["mean"]) == pytest.approx(0.37) and one["n"] == 12
    half = PD.spread(torch.tensor([0.0] * 10 + [1.0] * 10))
    assert half["min"] == 0.0 and half["max"] == 1.0 and half["mean"] == pytest.approx(0.5)     # the range, 0 to 1
    assert 0.0 < half["low"] < 0.5 < half["high"] < 1.0 and half["high"] - half["low"] > 0.3    # the mean is not sure
    assert PD.spread(torch.tensor([0.0] * 10 + [1.0] * 10)) == half                                 # the same seed, the same spread
    with pytest.raises(ValueError):
        PD.spread(torch.tensor([1.0]))


def test_t8_same_seed_same_weights_after_three_steps():
    vq = ToyVQ()
    codes, z = batch(vq, n=2)
    inp = inputs_of(vq, codes, z, DT.Span(2, 5))
    teacher = TG.split_codes(codes, LEVELS)
    trained = []
    for _ in range(2):
        m = model_of(vq, seed=3)
        opt = torch.optim.Adam(m.parameters(), lr=1e-2)
        for _ in range(3):
            loss, _ = PD.band_loss(m, inp, teacher, which=[1, 2])
            opt.zero_grad()
            loss.backward()
            opt.step()
        trained.append(m)
    for a, b in zip(trained[0].parameters(), trained[1].parameters()):
        assert torch.equal(a, b)
    fresh = dict(model_of(vq, seed=3).named_parameters())
    assert not torch.equal(dict(trained[0].named_parameters())["recon_proj.weight"], fresh["recon_proj.weight"])


def test_t9_the_new_module_has_no_loop_inside_a_loop_and_no_branch_inside_a_branch():
    counts = {"for": 0, "if": 0}

    def walk(node, in_for=False, in_if=False):
        for child in ast.iter_child_nodes(node):
            for_now, if_now = in_for, in_if
            if isinstance(child, (ast.For, ast.AsyncFor)):
                counts["for"] += int(in_for)
                for_now = True
            if isinstance(child, ast.If):
                counts["if"] += int(in_if)
                if_now = True
            walk(child, for_now, if_now)

    walk(ast.parse((ROOT / "scripts" / "writer_exp" / "predictor.py").read_text()))
    assert counts == {"for": 0, "if": 0}


def test_t10_the_hole_masks_edges():
    got = PD.level_masks(DT.Span(2, 5), LEVELS, PAGE)
    assert got[0].tolist() == [0.5, 0.25, 0.0]                          # units of 4 tokens: 2 hidden, then 1
    assert got[1].tolist() == [0.0, 1.0, 0.5, 0.0, 0.0, 0.0]             # units of 2 tokens
    assert PD.level_masks(DT.Span(10, 12), [6], PAGE)[0].tolist() == [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    assert PD.level_masks(DT.Span(0, PAGE), [6], PAGE)[0].tolist() == [1.0] * 6
    assert PD.level_masks(DT.Span(5, 5), [6], PAGE)[0].tolist() == [0.0] * 6
    assert [len(m) for m in PD.level_masks(DT.Span(0, 4), REAL, 1024)] == REAL


def test_t4e_frames_of_gives_every_page_its_own_hole_and_matches_a_lookup_encoder():
    class Lookup(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(50, E)

        def forward(self, tokens):
            return self.emb(tokens)

    enc = Lookup()
    pages = torch.randint(1, 50, (3, PAGE), generator=gen(13))
    spans = [DT.Span(0, 4), DT.Span(2, 5), DT.Span(9, 12)]
    frames = PD.frames_of(enc, pages, spans, pad_id=0)
    assert frames.dtype == torch.float32 and frames.shape == (3, PAGE, E)
    assert torch.equal(frames[0, :4], torch.zeros(4, E)) and torch.equal(frames[1, 2:5], torch.zeros(3, E))
    assert torch.equal(frames[2, 9:], torch.zeros(3, E))
    full = enc(pages)                                                   # a lookup encoder: blanking changes no other row
    assert torch.equal(frames[0, 4:], full[0, 4:]) and torch.equal(frames[1, :2], full[1, :2])
    assert torch.equal(frames[2, :9], full[2, :9]) and not torch.equal(frames[0, :4], full[0, :4])
    assert torch.equal(PD.frame_of(enc, pages, spans[1], 0), PD.frames_of(enc, pages, [spans[1]] * 3, 0))
    assert torch.equal(pages, torch.randint(1, 50, (3, PAGE), generator=gen(13)))   # the input is not touched


def test_t10b_the_batch_masks_are_each_page_s_own():
    spans = [DT.Span(2, 5), DT.Span(0, 4)]
    got = PD.level_masks_batch(spans, LEVELS, PAGE)
    assert [tuple(m.shape) for m in got] == [(2, 3), (2, 6)]
    assert torch.equal(got[0][0], PD.level_masks(spans[0], LEVELS, PAGE)[0])
    assert torch.equal(got[1][1], PD.level_masks(spans[1], LEVELS, PAGE)[1])
    vq = ToyVQ()
    codes = torch.randint(V, (2, sum(LEVELS)), generator=gen(5))
    inp = PD.page_inputs(vq, codes, torch.zeros(2, PAGE, E), got, LEVELS)
    assert inp["hole"][1].shape == (2, 6) and torch.equal(inp["hole"][1][0], got[1][0])
    one = PD.page_inputs(vq, codes, torch.zeros(2, PAGE, E), PD.level_masks(spans[0], LEVELS, PAGE), LEVELS)
    assert torch.equal(one["hole"][1][0], one["hole"][1][1])           # a mask of one row is every page's


def test_t11_pool_blanked_and_the_feed_forward_sizes():
    z = torch.arange(6 * E, dtype=torch.float32).reshape(1, 6, E)
    pooled = PD.pool(z, 3)
    assert torch.allclose(pooled[0, 0], (z[0, 0] + z[0, 1]) / 2) and pooled.shape == (1, 3, E)
    assert torch.allclose(PD.pool(z, 6), z) and PD.pool(z, 1).shape == (1, 1, E)
    page = np.arange(PAGE)
    blanked = PD.blanked(page, DT.Span(2, 5), pad_id=99)
    assert blanked.tolist() == [0, 1, 99, 99, 99, 5, 6, 7, 8, 9, 10, 11] and page.tolist() == list(range(PAGE))
    assert PD.ffn_hidden(256, "gelu") == 1024 and PD.ffn_hidden(256, "swiglu") == 680
    assert PD.ffn_hidden(512, "gelu") == 2048 and PD.ffn_hidden(512, "swiglu") == 1368
    with pytest.raises(ValueError):
        PD.ffn_hidden(256, "reglu")


def test_t12_the_plan_numbers_and_the_architecture_it_names():
    cb = torch.randn(1, 4096, 384).expand(48, -1, -1)
    rung1 = PD.CodePredictor(REAL, 4096, cb, width=256, layers=4, heads=4, ffn="gelu")
    rung2 = PD.CodePredictor(REAL, 4096, cb, width=512, layers=8, heads=8, ffn="gelu")
    assert rung1.n_parameters() == 3_553_840 and rung2.n_parameters() == 25_789_488   # the plan's table, section 4
    swi = PD.CodePredictor(REAL, 4096, cb, width=256, layers=4, heads=4, ffn="swiglu").n_parameters()
    assert abs(swi - 3_553_840) / 3_553_840 < 0.005                          # the same budget, another feed-forward
    assert [type(b.ffn).__name__ for b in rung1.blocks] == ["FeedForward"] * 4 and len(rung2.blocks) == 8
    assert [b.attn_heads for b in rung1.blocks] == [4] * 4 and [b.rope_base for b in rung1.blocks] == [PD.ROPE_BASE] * 4
    assert all(m.bias is None for m in rung1.modules() if isinstance(m, nn.Linear))    # no learned bias but the codes'
    assert PD.ROPE_BASE == 100000.0                                      # the reference's eval configs
    with pytest.raises(ValueError):
        PD.CodePredictor(REAL, 4096, cb, width=256, layers=4, heads=3)  # a width the heads do not divide


def test_t16_the_floor_s_number_is_computed_from_the_banks_and_the_frequency_head_reproduces_it():
    levels, v, page = [3, 6], 5, 12
    ref = torch.tensor([[0, 0, 1, 2, 3, 3, 3, 4, 0]] * 6 + [[4, 4, 4, 1, 1, 2, 2, 0, 0]] * 3)   # code 2 is rare
    judged = torch.tensor([[0, 1, 0, 2, 2, 2, 2, 2, 2], [4, 4, 1, 0, 0, 3, 3, 1, 1], [1, 1, 3, 3, 3, 3, 4, 4, 4]])
    span = DT.Span(0, page)
    got = PD.floor_gain_expected(ref, judged, levels, span, page, which=[1, 2], n_codes=v)
    counts = [Counter(), Counter()]
    for row in ref.tolist():                                   # the reference by hand: a Counter a level
        counts[0].update(row[:3])
        counts[1].update(row[3:])
    by_hand = []
    for j in range(2):
        total = sum(counts[j].values())
        f = {c: (counts[j][c] + 0.0) / total + 1e-9 for c in range(v)}
        ent = -sum(x * math.log(x) for x in f.values())
        parts = [row[:3] if j == 0 else row[3:] for row in judged.tolist()]          # 3 units, then 6
        ce = [-sum(math.log(f[c]) for c in part) / len(part) for part in parts]
        by_hand.append(ent - sum(ce) / len(ce))
    assert got["gain"] == pytest.approx(sum(by_hand) / 2, abs=1e-4) and [r["level"] for r in got["levels"]] == [1, 2]
    assert got["levels"][0]["unseen"] == pytest.approx(1 / 9)        # one judged unit holds code 3, never shown
    assert got["unseen_cost"] == pytest.approx((1 / 9 + 0.0) / 2 * (-math.log(1e-9)), abs=1e-3)
    vq = ToyVQ()
    model = model_of(vq)
    PD.to_frequency_head(model, ref, levels)
    inp = inputs_of(vq, judged, torch.randn(3, page, E, generator=gen(1)), span)
    teacher = TG.split_codes(judged, levels)
    r = PD.forced_readings(model, inp, teacher, which=[1, 2], top=[int(c.reshape(-1).bincount(minlength=v).argmax()) for c in TG.split_codes(ref, levels)])
    ent = [-sum(x * math.log(x) for x in (torch.bincount(c.reshape(-1), minlength=v).float() / c.numel() + 1e-9).tolist()) for c in TG.split_codes(ref, levels)]
    row = PD.readings(which=[1, 2], r=r, baseline={"level_entropy": ent, "floor_pct": [50.0, 50.0]}, levels=levels, taught=(1, 2), mark=2)
    assert row["gain"] == pytest.approx(got["gain"], abs=1e-3)     # the head and the banks say the same thing (a row keeps 3 decimals)
    assert float(row["gain_pages"].mean()) == pytest.approx(row["gain"], abs=0.01)   # a page's gain is the MEAN over the band's levels
    assert got["gain"] < 0.0 and abs(got["gain"] + got["unseen_cost"]) < 0.1   # the new code IS the deficit, to a tenth


def test_t17_the_spy_on_what_the_forward_is_handed():
    vq = ToyVQ()
    model = model_of(vq)
    codes, z = batch(vq, n=2)
    inp = inputs_of(vq, codes, z, DT.Span(2, 5))
    assert [h.device for h in inp["hole"]] == [z.device, z.device] and inp["hole"][0].shape == (2, 3)
    seen = []
    hook = model.register_forward_pre_hook(lambda m, a: seen.append(a[2].device))
    model(inp["x"][1], inp["frame"][1], inp["hole"][1], 1)
    hook.remove()
    assert seen == [inp["frame"][1].device]                 # the card-only fault of 12 Dec: a mask built on the processor


def test_t18_backward_a_level_at_a_time_gives_the_loss_and_the_gradients_of_one_backward():
    vq = ToyVQ()
    codes, z = batch(vq, n=4, seed=21)
    inp = inputs_of(vq, codes, z, DT.Span(2, 5))
    teacher = TG.split_codes(codes, LEVELS)
    whole, each = model_of(vq, seed=9), model_of(vq, seed=9)
    a, ia = PD.band_loss(whole, inp, teacher, which=[1, 2])
    a.backward()
    b, ib = PD.band_loss(each, inp, teacher, which=[1, 2], backward_each=True)
    assert b.requires_grad is False and float(a.detach()) == pytest.approx(float(b), abs=1e-6)
    assert ia == ib == {"units": sum(int((inp["hole"][j] > 0).sum()) for j in range(2)), "right": ia["right"]}
    assert all(q.grad is not None for _, q in each.named_parameters())   # the backward really ran inside
    grads = [(n, p.grad, q.grad) for (n, p), (_, q) in zip(whole.named_parameters(), each.named_parameters())]
    assert all(torch.equal(p, q) or torch.allclose(p, q, atol=1e-6) for _, p, q in grads)
    assert float(dict(each.named_parameters())["recon_proj.weight"].grad.abs().sum()) > 0.0


def test_t19_the_head_reads_the_hole_s_units_only_and_scores_exactly_what_the_whole_page_would():
    vq = ToyVQ()
    model = model_of(vq, seed=4)
    codes, z = batch(vq, n=4, seed=31)
    inp = inputs_of(vq, codes, z, DT.Span(2, 5))
    teacher = TG.split_codes(codes, LEVELS)
    for j in range(2):
        rows = inp["hole"][j] > 0
        whole = model.code_logits(model(inp["x"][j], inp["frame"][j], inp["hole"][j], j), j)   # every unit, by hand
        want = torch.nn.functional.cross_entropy(whole.reshape(-1, V).float(), teacher[j].reshape(-1), reduction="none").view_as(teacher[j])
        per, pred = PD._unit_ce(model, inp, teacher, j)
        assert torch.equal(per[rows], want[rows]) and bool((per[~rows] == 0).all())        # bit for bit on the hole
        assert torch.equal(pred[rows], whole.argmax(-1)[rows]) and bool((pred[~rows] == 0).all())
        assert int(rows.sum()) < rows.numel()                                             # the fixture really has clear units
    per, _ = PD._unit_ce(model, inp, teacher, 1)
    per.sum().backward()
    assert float(model.recon_proj.weight.grad.abs().sum()) > 0.0 and float(model.bias.grad[0].abs().sum()) == 0.0


def test_t20_the_level_mark_and_the_hole_mark_move_the_embedding():
    vq = ToyVQ()
    model = model_of(vq)
    x, frame = torch.randn(2, 6, E, generator=gen(3)), torch.randn(2, 6, E, generator=gen(4))
    clear = model.unit_embeds(x, frame, torch.zeros(2, 6), 0)
    holed = model.unit_embeds(x, frame, torch.ones(2, 6), 0)
    other = model.unit_embeds(x, frame, torch.zeros(2, 6), 1)
    assert not torch.equal(clear, holed) and not torch.equal(clear, other)
    assert torch.allclose(holed - clear, model.hole_vec.expand(2, 6, -1))          # exactly the hole's vector
    assert torch.allclose(other - clear, (model.level_emb[1] - model.level_emb[0]).expand(2, 6, -1), atol=1e-5)
    half = model.unit_embeds(x, frame, torch.full((2, 6), 0.5), 0)
    assert torch.allclose(clear + 0.5 * (holed - clear), half)                      # a half-hidden unit: half the mark


def test_t21_the_frequency_head_is_exactly_the_code_frequencies_and_blind_to_the_page():
    vq = ToyVQ()
    model = model_of(vq, seed=8)
    bank = torch.randint(V, (30, sum(LEVELS)), generator=gen(12))
    PD.to_frequency_head(model, bank, LEVELS)
    h = torch.randn(4, 6, 16, generator=gen(2))
    for j in range(2):
        f = TG.split_codes(bank, LEVELS)[j].reshape(-1).bincount(minlength=V).float() + 1e-9
        assert torch.allclose(model.code_logits(h, j).softmax(-1), (f / f.sum()).expand(4, 6, V), atol=1e-5)
        assert torch.equal(model.code_logits(h, j), model.code_logits(torch.zeros_like(h), j))
    assert float(model.log_temp.detach().max()) == -1e9                       # and every learned part is zero
    assert all(float(p.detach().abs().sum()) == 0.0 for n, p in model.named_parameters() if n not in ("bias", "log_temp"))


def test_t21b_the_head_is_the_distance_form_by_hand():
    vq = ToyVQ()
    model = model_of(vq, seed=5)
    with torch.no_grad():
        model.log_temp.copy_(torch.tensor([0.3, -0.2]))
        model.bias.normal_(std=0.1)
    h = torch.randn(3, 6, 16, generator=gen(6))
    for j in range(2):
        tabs = vq.embeddings[j].weight
        z = h @ model.recon_proj.weight
        want = (2 * z @ tabs.T - (tabs ** 2).sum(1)) / (tabs ** 2).sum(1).mean() * math.exp(float(model.log_temp[j].detach())) + model.bias[j]
        assert torch.allclose(model.code_logits(h, j), want, atol=1e-5)


def test_t22_the_positions_are_relative_a_shift_of_every_unit_changes_nothing():
    vq = ToyVQ()
    model = model_of(vq)
    x = torch.randn(2, 3, 16, generator=gen(8))
    cos, sin = model.rope_cos, model.rope_sin
    assert cos.shape[0] == 6
    assert torch.allclose(model.blocks[0](x, cos[:3], sin[:3]), model.blocks[0](x, cos[3:6], sin[3:6]), atol=1e-4)
    assert not torch.allclose(model.blocks[0](x, cos[:3], sin[:3]), model.blocks[0](x, cos[:3], torch.zeros_like(sin[:3])), atol=1e-4)


def test_t23_a_unit_half_hidden_counts_half():
    vq = ToyVQ()
    model = model_of(vq)
    codes, z = batch(vq, n=3, seed=41)
    inp = inputs_of(vq, codes, z, DT.Span(2, 5))
    assert inp["hole"][0][0, 0].item() == 0.5 and inp["hole"][1][0, 2].item() == 0.5
    teacher = TG.split_codes(codes, LEVELS)
    loss, info = PD.band_loss(model, inp, teacher, which=[1, 2])
    parts = [PD._unit_ce(model, inp, teacher, j)[0] for j in range(2)]
    want = sum(float((per * inp["hole"][j]).sum().detach()) for per, j in zip(parts, range(2))) / info["units"]
    assert float(loss.detach()) == pytest.approx(want, rel=1e-5)
    flat = sum(float(per.sum().detach()) for per in parts) / info["units"]
    assert abs(flat - want) > 1e-6                # the half-hidden units really make the loss differ
    r = PD.forced_readings(model, inp, teacher, which=[1, 2])
    for j in range(2):
        on = inp["hole"][j] > 0
        assert torch.equal(r["hits"][:, j], ((PD._unit_ce(model, inp, teacher, j)[1] == teacher[j]) & on).sum(1))
        assert torch.allclose(r["ce"][:, j], (parts[j] * on).sum(1) / on.sum(1).clamp(min=1))   # the writer's reading: a touching unit whole


def test_t24_the_forward_is_the_sum_the_block_and_the_final_norm_by_hand():
    vq = ToyVQ()
    model = PD.CodePredictor(LEVELS, V, [e.weight for e in vq.embeddings], width=16, layers=1, heads=2).eval()
    x, frame = torch.randn(2, 6, E, generator=gen(5)), torch.randn(2, 6, E, generator=gen(6))
    out = model(x, frame, torch.zeros(2, 6), 0)
    h = model.blocks[0](model.unit_embeds(x, frame, torch.zeros(2, 6), 0), model.rope_cos[:6], model.rope_sin[:6])
    assert torch.allclose(out, model.final(h)) and not torch.allclose(out, h) and not torch.allclose(out, model.unit_embeds(x, frame, torch.zeros(2, 6), 0))


def test_t13_rope_keeps_the_norm_and_tells_positions_apart():
    cos, sin = PD.rope_tables(16, 4)
    x = torch.randn(2, 2, 16, 4, generator=gen(2))
    turned = PD.apply_rope(x, cos, sin)
    assert torch.allclose(turned.norm(dim=-1), x.norm(dim=-1), atol=1e-5)
    assert torch.allclose(turned[:, :, 0], x[:, :, 0], atol=1e-6)       # position 0 is not turned
    assert not torch.allclose(turned[:, :, 3], x[:, :, 3])
    vq = ToyVQ()
    model = model_of(vq)
    inp = inputs_of(vq, *batch(vq, n=1), DT.Span(2, 5))
    order = torch.randperm(LEVELS[1], generator=gen(1))
    h = model(inp["x"][1], inp["frame"][1], inp["hole"][1], 1)
    hs = model(inp["x"][1][:, order], inp["frame"][1][:, order], inp["hole"][1][:, order], 1)
    assert not torch.allclose(h[:, order], hs, atol=1e-4)                # where a unit sits changes what it gets


def test_t14_the_level_input_equals_the_reference_loop_on_the_toy():
    vq = ToyVQ()
    codes, z = batch(vq, n=2)
    inp = inputs_of(vq, codes, z, DT.Span(2, 5))
    split = TG.split_codes(codes, LEVELS)
    ref = TG.level_inputs_from_codes(vq, split, LEVELS)
    assert torch.equal(inp["x"][0], ref[0]) and torch.equal(inp["x"][1], ref[1])
    assert torch.allclose(inp["x"][1], PD.pool(cum(vq, split, 1), LEVELS[1]))
