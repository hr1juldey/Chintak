"""Tests for the proposal's stage 5 writer (scripts/writer_exp/body_writer.py) on a tiny Qwen2 and a fake
quantizer that mirrors the reference's generator loop (quant.py get_next_autoregressive_input, z_to_idx).

Every test must be able to fail: each one names the mistake it catches in its docstring."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn
from transformers import Qwen2Config, Qwen2ForCausalLM

from scripts.writer_exp import body_writer as BW
from scripts.writer_exp import data as DT
from scripts.writer_exp import targets as TG
from scripts.writer_exp import train_body as TB
from scripts.writer_exp.body import Body

H, E, V = 32, 8, 16
LEVELS = [8, 16, 32]
PAGE = 32
MARKERS = DT.Markers(prefix=250, suffix=251, middle=252, pad=253)


class FakeVQ(nn.Module):
    """levels, embed_dim, embeddings[i] (nn.Embedding), z_to_idx (greedy residual, area pool down, linear up),
    get_next_autoregressive_input: the reference's loop without the resi."""

    def __init__(self, levels, embed_dim, vocab, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.levels, self.embed_dim = list(levels), embed_dim
        self.embeddings = nn.ModuleList()
        for i, _ in enumerate(levels):
            e = nn.Embedding(vocab, embed_dim)
            e.weight.data = torch.randn(vocab, embed_dim, generator=g) * (0.6 + 0.3 * i)
            self.embeddings.append(e)

    def _down(self, z, L):
        return F.interpolate(z.transpose(-1, -2), size=(L,), mode="area").transpose(-1, -2)

    def _up(self, q, L):
        return F.interpolate(q.transpose(-1, -2), size=(L,), mode="linear").transpose(-1, -2)

    @torch.no_grad()
    def z_to_idx(self, z):
        z_rest = z.clone()
        z_hat = torch.zeros_like(z)
        idx = []
        for i, L in enumerate(self.levels):
            inp = self._down(z_rest, L) if i != len(self.levels) - 1 else z_rest
            e = self.embeddings[i].weight
            d = ((inp[:, :, None, :] - e[None, None]) ** 2).sum(-1)
            j = d.argmin(-1)
            idx.append(j)
            z_hat = z_hat + self._up(self.embeddings[i](j), self.levels[-1])
            z_rest = z - z_hat
        return torch.cat(idx, 1)

    def get_next_autoregressive_input(self, level_idx, z_hat, z_q_level):
        z_hat = z_hat + self._up(z_q_level, self.levels[-1])
        if level_idx != len(self.levels) - 1:
            return z_hat, self._down(z_hat, self.levels[level_idx + 1])
        return z_hat, z_hat


class FakeDecoder(nn.Module):
    """What hidden_before_head and readout_tokens touch: no up, no wpe, identity blocks, a linear output layer."""

    def __init__(self):
        super().__init__()
        self.up = None
        self.wpe = None
        self.middle_block = nn.Identity()
        self.extra_blocks = []
        self.ln_f = nn.Identity()
        self.output_layer = nn.Linear(E, 257)


class FakeCodec(nn.Module):
    """What teacher_codes and the writer need from a release: .model.vq and .model._encode_pre_quant, and the
    decoder the readout reads. A Module so that .training / .eval() / .train() exist (targets.teacher_codes
    reads model.training)."""

    def __init__(self, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("emb", torch.randn(257, E, generator=g), persistent=False)
        self.vq = FakeVQ(LEVELS, E, V, seed)
        self.decoder = FakeDecoder()

    @property
    def model(self):
        return self

    def _encode_pre_quant(self, pages):
        return self.emb[pages]


def tiny_body(seed=0, checkpoint=True):
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=257, hidden_size=H, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, intermediate_size=64, max_position_embeddings=512, rope_theta=10000.0)
    m = Qwen2ForCausalLM(cfg).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    if checkpoint:
        m.model.gradient_checkpointing_enable()
    return m.model


def page_batch(n=2, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 250, (n, PAGE), generator=g)


def context(pages, span):
    ctxs = [DT.build_context(p, "span", MARKERS, span=span)[0] for p in pages]
    ids = torch.full((len(ctxs), max(len(c) for c in ctxs)), MARKERS.pad, dtype=torch.long)
    for b, c in enumerate(ctxs):
        ids[b, :len(c)] = torch.as_tensor(c, dtype=torch.long)
    pad = ids == MARKERS.pad
    return ids, pad, (~pad).sum(1)


def test_level_pass_equals_one_full_pass():
    """Catches: a wrong 4D mask, a wrong position ids, or a cache that is not reused (each would differ
    from the single full pass over context plus units)."""
    base = tiny_body()
    T, L = 12, 5
    ctx = torch.randint(0, 250, (1, T))
    pad = torch.zeros(1, T, dtype=torch.bool)
    kv = BW.context_cache(base, ctx, pad)
    emb = base.embed_tokens(ctx)
    for L, first in ((5, [3, 3, 4, 9, 9]), (3, [0, 5, 8]), (7, [1, 1, 2, 2, 6, 6, 10])):
        units = torch.randn(1, L, H)
        pos = (T + torch.tensor(first))[None]
        h = BW.level_pass(base, kv, torch.tensor([T]), ~pad, units, torch.tensor(first))
        assert kv.get_seq_length() == T, "the cache must be cropped back after a pass"
        full_mask = torch.zeros(1, 1, T + L, T + L, dtype=torch.bool)
        full_mask[0, 0, :T, :T] = torch.tril(torch.ones(T, T, dtype=torch.bool))
        full_mask[0, 0, T:, :] = True
        href = base(inputs_embeds=torch.cat([emb, units], 1), attention_mask=full_mask,
                    position_ids=torch.cat([torch.arange(T)[None], pos], 1)).last_hidden_state
        assert torch.allclose(h, href[:, T:], atol=1e-5)


def test_level_pass_with_padded_contexts():
    """Catches: padded context columns leaking into attention (the shorter sample would see pad keys)."""
    base = tiny_body()
    ctxs = [torch.randint(0, 250, (n,)) for n in (9, 14)]
    ids = torch.full((2, 14), MARKERS.pad, dtype=torch.long)
    for b, c in enumerate(ctxs):
        ids[b, :len(c)] = c
    pad = ids == MARKERS.pad
    kv = BW.context_cache(base, ids, pad)
    units = torch.randn(2, 4, H)
    first = torch.tensor([2, 2, 7, 7])
    h = BW.level_pass(base, kv, (~pad).sum(1), ~pad, units, first)
    for b, c in enumerate(ctxs):
        n = len(c)
        kv1 = BW.context_cache(base, c[None], torch.zeros(1, n, dtype=torch.bool))
        h1 = BW.level_pass(base, kv1, torch.tensor([n]), torch.ones(1, n, dtype=torch.bool), units[b:b + 1], first)
        assert torch.allclose(h[b], h1[0], atol=1e-5)


def test_new_parameter_count():
    """Catches: a head a level (28.51M in the proposal) sneaking in instead of the tied form."""
    vq = FakeVQ(LEVELS, E, V)
    w = BW.BodyWriter(H, [e.weight for e in vq.embeddings], torch.randn(H))
    n = sum(p.numel() for p in w.new_parameters())
    assert n == H * E + len(LEVELS) * H + len(LEVELS) * V + len(LEVELS)
    assert w.recon_proj.weight.shape == (H, E)
    assert sum(p.numel() for p in w.parameters()) == n


def test_code_logits_is_the_transpose_distance_form():
    """Catches: an untied output projection or a wrong d_scale."""
    vq = FakeVQ(LEVELS, E, V)
    w = BW.BodyWriter(H, [e.weight for e in vq.embeddings], torch.randn(H))
    with torch.no_grad():
        w.log_temp.fill_(math.log(1.7))
        w.bias.normal_()
    h = torch.randn(2, 6, H)
    k = 1
    z = h @ w.recon_proj.weight
    e = vq.embeddings[k].weight
    s = (2 * z @ e.t() - (e ** 2).sum(-1)) / (e ** 2).sum(-1).mean()
    want = s * 1.7 + w.bias[k]
    assert torch.allclose(w.code_logits(h, k), want, atol=1e-5)


def test_authored_and_firsts():
    """Catches: unit token ranges off by one (data.unit_overlaps) or first-token positions rounded wrong."""
    span = DT.Span(4, 12)
    a = BW.authored_masks(span, LEVELS, PAGE)
    assert [m.tolist() for m in a] == [
        [False, True, True, False, False, False, False, False],
        [False, False, True, True, True, True, False, False, False, False, False, False, False, False, False, False],
        [False] * 4 + [True] * 8 + [False] * 20]
    f = BW.first_tokens(LEVELS, PAGE)
    assert f[1][5].item() == 10 and f[2][11].item() == 11 and f[0][7].item() == 28


def _setup(checkpoint=True):
    base = tiny_body(checkpoint=checkpoint)
    codec = FakeCodec()
    pages = page_batch(2)
    span = DT.Span(5, 13)
    ids, pad, clen = context(pages, span)
    kv = BW.context_cache(base, ids, pad)
    idx, _ = TG.teacher_codes(codec.model, pages)
    teacher = TG.split_codes(idx, LEVELS)
    inputs = TG.level_inputs_from_codes(codec.vq, teacher, LEVELS)
    authored = BW.authored_masks(span, LEVELS, PAGE)
    firsts = BW.first_tokens(LEVELS, PAGE)
    w = BW.BodyWriter(H, [e.weight for e in codec.vq.embeddings], torch.randn(H, generator=torch.Generator().manual_seed(3)))
    return base, codec, w, kv, clen, ~pad, inputs, teacher, authored, firsts


def test_loss_reaches_only_the_new_weights():
    """Catches: the body training (a frozen body that receives gradients) or a loss with no path at all."""
    base, codec, w, kv, clen, valid, inputs, teacher, authored, firsts = _setup()
    loss, stat = BW.page_loss(w, base, kv, clen, valid, inputs, teacher, authored, firsts)
    loss.backward()
    for p in base.parameters():
        assert p.grad is None
    for p in w.new_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
    n_auth = sum(int(a.sum()) for a in authored) * 2
    assert stat["units"] == n_auth


def test_loss_ignores_given_units():
    """Catches: the loss counting the units outside the span (teacher forced or not, they are not authored)."""
    base, codec, w, kv, clen, valid, inputs, teacher, authored, firsts = _setup()
    loss1, _ = BW.page_loss(w, base, kv, clen, valid, inputs, teacher, authored, firsts)
    changed = [t.clone() for t in teacher]
    for k, a in enumerate(authored):
        changed[k][:, ~a] = (changed[k][:, ~a] + 1) % V
    loss2, _ = BW.page_loss(w, base, kv, clen, valid, inputs, changed, authored, firsts)
    assert torch.allclose(loss1, loss2)


def test_per_level_backward_equals_one_backward_on_the_sum():
    """Catches: backward_each changing the gradient (a wrong normaliser, a level skipped, a double count)."""
    import copy
    base, codec, w, kv, clen, valid, inputs, teacher, authored, firsts = _setup()
    w2 = copy.deepcopy(w)
    loss, stat = BW.page_loss(w, base, kv, clen, valid, inputs, teacher, authored, firsts)
    (loss / stat["units"]).backward()
    loss2, stat2 = BW.page_loss(w2, base, kv, clen, valid, inputs, teacher, authored, firsts, backward_each=True)
    assert not loss2.requires_grad, "the caller must not backpropagate a second time"
    assert stat2 == stat and torch.allclose(loss, loss2, rtol=1e-5)
    for p, q in zip(w.new_parameters(), w2.new_parameters()):
        assert p.grad is not None and q.grad is not None and torch.allclose(p.grad, q.grad, rtol=1e-4, atol=1e-6)


def test_free_codes_feed_forward_through_the_quantizer():
    """Catches: the writer's codes not entering the next level's input, or replacing given units."""
    base, codec, w, kv, clen, valid, inputs, teacher, authored, firsts = _setup()
    with torch.no_grad():
        w.bias[:, :] = -50.0
        w.bias[:, 3] = 50.0                     # code 3 wins wherever the writer authors
    codes, z_hat = BW.free_codes(w, base, kv, clen, valid, codec.vq, teacher, authored, firsts, LEVELS)
    for k, a in enumerate(authored):
        assert (codes[k][:, a] == 3).all()
        assert (codes[k][:, ~a] == teacher[k][:, ~a]).all()
    z_teacher = TG.codes_to_z_q(codec.vq, teacher, LEVELS)
    assert torch.equal(z_hat, BW.z_q_of(codec.vq, codes, LEVELS)), "the loop must sum the writer's codes, not the teacher's"
    assert not torch.equal(z_hat, z_teacher), "the writer's codes changed the page"
    assert torch.isfinite(z_hat).all() and z_hat.abs().sum() > 0


def test_teacher_forced_inputs_match_the_quantizer_loop():
    """Catches: level inputs that are not the cumulative reconstruction of the dictionary's own codes."""
    base, codec, w, kv, clen, valid, inputs, teacher, authored, firsts = _setup()
    z_hat = torch.zeros(2, LEVELS[-1], E)
    x = [torch.zeros(2, LEVELS[0], E)]
    for k in range(len(LEVELS) - 1):
        z_hat, xk = codec.vq.get_next_autoregressive_input(k, z_hat, codec.vq.embeddings[k](teacher[k]))
        x.append(xk)
    for k in range(len(LEVELS)):
        assert torch.allclose(inputs[k], x[k], atol=1e-6)


class FakeRelease:
    """What run() reads from a release when the pool is given: the fake codec, no tokenizer (--markers), no hash."""

    def __init__(self, codec):
        self.model, self.tokenizer, self.levels = codec, None, LEVELS
        self.name, self.sha256, self.step, self.exam, self.dir = "fake", None, 0, None, None


def test_trainer_runs_end_to_end(tmp_path):
    """Catches: the command-line path breaking (pool, markers, results rows, checkpoint file, evaluation
    readout) while the unit tests stay green."""
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=257, hidden_size=H, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, intermediate_size=64, max_position_embeddings=512, rope_theta=10000.0)
    body = Body(Qwen2ForCausalLM(cfg).eval())
    codec = FakeCodec()
    pages = page_batch(6, seed=5).numpy()
    a = TB.parse_args(["--release", "fake", "--out", str(tmp_path), "--steps", "2", "--batch", "2", "--log-every", "1",
                       "--eval-every", "2", "--device", "cpu", "--no-verify", "--markers", "250,251,252,253",
                       "--dry-run-label"])
    e = TB.run(a, body=body, release=FakeRelease(codec), pool=(pages, ["stack"] * 6, np.arange(6), pages[:2]))
    rows = [json.loads(line) for line in (tmp_path / "results.jsonl").read_text().splitlines()]
    kinds = [r["kind"] for r in rows]
    assert kinds[0] == "header" and kinds.count("train") == 2 and kinds[-1] == "eval"
    assert rows[0]["stage"] == "5 body-writer, tied head" and rows[0]["writer_params"] == H * E + 3 * H + 3 * V + 3
    assert (tmp_path / "ckpt.pt").exists()
    assert 0.0 <= e["A_writer"] <= 100.0 and 0.0 < e["A1"] <= 100.0 and len(e["per_level_acc"]) == 3
    assert rows[-1]["gate"] == e["gate"] == (e["A_writer_span"] >= 0.5 * e["A1_span"])
    train = [r for r in rows if r["kind"] == "train"]
    assert all(np.isfinite(r["loss"]) and r["units"] > 0 and r["gnorm"] >= 0 for r in train)
    assert all(len(r["per_level_acc"]) == 3 and all(x is None or 0.0 <= x <= 100.0 for x in r["per_level_acc"]) for r in train)


def _pages_with_a_right_span_token(n, levels, seed=0):
    """n pages where the fake dictionary gets at least one token right INSIDE the span (evaluation seed, page
    index 0..n-1), so the span gate has something to compare against."""
    codec, found = FakeCodec(), []
    for k in range(1500):
        page = page_batch(1, seed=100 + k).numpy()[0]
        span = DT.sample_span(len(page), DT.seeded_rng(len(found), seed))
        pt = torch.as_tensor(page[None], dtype=torch.long)
        idx, _ = TG.teacher_codes(codec, pt)
        t1 = TG.readout_tokens(codec, TG.codes_to_z_q(codec.vq, TG.split_codes(idx, levels), levels))
        if bool(TG.tokens_right(t1, pt)[0][span.a:span.b].any()):
            found.append(page)
        if len(found) == n:
            return np.stack(found), codec
    raise AssertionError("no page with a right span token in 1,500 tries")


def _eval_with_z(replace, tmp_path, monkeypatch, eval_pages, codec):
    """The trainer's evaluation with the free decode REPLACED: replace(teacher, authored, vq, levels) gives the
    writer's reconstruction. The dictionary's own numbers stay the trainer's."""
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=257, hidden_size=H, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, intermediate_size=64, max_position_embeddings=512, rope_theta=10000.0)
    body = Body(Qwen2ForCausalLM(cfg).eval())
    monkeypatch.setattr(BW, "free_codes", lambda writer, base, kv, cl, cv, vq, teacher, authored, firsts, levels:
                        ([t.clone() for t in teacher], replace(teacher, authored, vq, levels)))
    pages = page_batch(6, seed=5).numpy()
    a = TB.parse_args(["--release", "fake", "--out", str(tmp_path), "--steps", "1", "--batch", "2", "--log-every", "1",
                       "--eval-every", "1", "--eval-seed", "0", "--device", "cpu", "--no-verify", "--markers", "250,251,252,253",
                       "--dry-run-label"])
    return TB.run(a, body=body, release=FakeRelease(codec), pool=(pages, ["stack"] * 6, np.arange(6), eval_pages))


def test_the_gate_reads_the_span_not_the_untouched_rest_of_the_page(tmp_path, monkeypatch):
    """Catches: the gate on whole-page numbers (the run of 8 December printed gate True for a writer that wrote
    nothing right: the 82 percent of the page outside the span carried it)."""
    eval_pages, codec = _pages_with_a_right_span_token(2, LEVELS)

    def the_dictionary(teacher, authored, vq, levels):
        return TG.codes_to_z_q(vq, teacher, levels)

    def blank_on_the_span(teacher, authored, vq, levels):       # right outside the span, a fixed token inside it
        z = TG.codes_to_z_q(vq, teacher, levels)
        z[:, authored[-1]] = 0
        return z

    good = _eval_with_z(the_dictionary, tmp_path / "good", monkeypatch, eval_pages, codec)
    assert good["A_writer_span"] == good["A1_span"] > 0 and good["gate"] is True
    bad = _eval_with_z(blank_on_the_span, tmp_path / "bad", monkeypatch, eval_pages, codec)
    assert bad["A_writer_span"] < 0.5 * bad["A1_span"] and bad["gate"] is False, "the span is wrong: the gate must fail"


def test_the_bias_starts_at_the_log_prior_and_the_untrained_writer_predicts_the_common_code():
    """Catches: a bias left at zeros (the night's writer never reached the marginal: 4.6 percent against the
    prior's 55.6 at the 16 full levels in 700 steps) and a prior counted or normalised wrongly."""
    torch.manual_seed(0)
    codec = FakeCodec()
    rel = FakeRelease(codec)
    pages = page_batch(6, seed=5).numpy()
    cfg = Qwen2Config(vocab_size=257, hidden_size=H, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, intermediate_size=64, max_position_embeddings=512, rope_theta=10000.0)
    body = Body(Qwen2ForCausalLM(cfg).eval())
    writer = BW.BodyWriter.from_release(rel, body.m.model.embed_tokens.weight[MARKERS.middle])
    prior = TB.bias_to_prior(writer, codec, pages, LEVELS, "cpu", batch=4)
    idx, _ = TG.teacher_codes(codec, torch.as_tensor(pages, dtype=torch.long))
    teacher = TG.split_codes(idx, LEVELS)
    assert prior[0] > 10.0, "the fake dictionary has a common code at the coarse level"
    with torch.no_grad():
        writer.log_temp.fill_(-30.0)            # the distance term off: the prediction is the bias's argmax
    for k, t in enumerate(teacher):
        c = torch.bincount(t.reshape(-1), minlength=writer.V).float()
        assert torch.allclose(writer.bias.data[k], torch.log((c + 0.5) / (c.sum() + 0.5 * writer.V)))
        assert prior[k] == pytest.approx(100 * c.max().item() / c.sum().item())
        assert bool((writer.code_logits(torch.randn(2, 4, H), k).argmax(-1) == c.argmax()).all())
