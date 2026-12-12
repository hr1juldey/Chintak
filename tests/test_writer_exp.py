"""Writer experiment W1 tests: processor, tiny codebook (codec_v2_train.build with TINY), tiny stand-in body.

Every test can fail: the arm tests compare the context the trainer feeds the writer with the body's features
of the context the spec names (a dropped marker or a missing suffix shows up at once); the unit-count test
fails on any level whose shape is off; the span-loss test feeds garbage into units outside the span and
demands the span loss not move; the G0 test builds a readout with known fixes and known false fixes and
demands the two rates apart; the release test tampers with the manifest and the weights.
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import codec_v2_data as D  # noqa: E402
from scripts import codec_v2_train as T  # noqa: E402
from scripts.writer_exp import data as DT  # noqa: E402
from scripts.writer_exp import g0_loop as G0  # noqa: E402
from scripts.writer_exp import g1_ceiling as G1  # noqa: E402
from scripts.writer_exp import release as R  # noqa: E402
from scripts.writer_exp import targets as TG  # noqa: E402
from scripts.writer_exp import train as TR  # noqa: E402
from scripts.writer_exp.body import FakeBody, FeatureCache, autocast_ctx  # noqa: E402
from scripts.writer_exp.writer import Optimizers, Writer, lr_at, writer_loss  # noqa: E402

CTX, VOCAB = 64, 257
MARKERS = DT.Markers(prefix=253, suffix=254, middle=255, pad=256)
LEVELS = T.geo(7, 64)
DEV = torch.device("cpu")


def tiny_pages(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(1, 200, size=(n, CTX), dtype=np.int32)


@pytest.fixture(scope="module")
def release_dir(tmp_path_factory) -> Path:
    """A tiny release: the trainer's own build with TINY, a manifest with the true sha256 and contract."""
    d = tmp_path_factory.mktemp("release") / "v0.0"
    d.mkdir()
    model = T.build(T.TINY)
    n = sum(p.numel() for p in model.parameters())
    torch.save({"model": model.state_dict(), "name": "v0.0"}, d / "weights.pt")
    (d / "config.json").write_text(json.dumps({"model": T.TINY, "levels": LEVELS, "params": n}))
    (d / "manifest.json").write_text(json.dumps({
        "name": "v0.0", "not_for_results": False, "source": {"slot_file_step": 3, "update": 1, "tokens": 192},
        "weights": {"file": "weights.pt", "bytes": (d / "weights.pt").stat().st_size, "sha256": R.sha256_of(d / "weights.pt")},
        "contract": {"tokenizer": "bytes", "vocab": VOCAB, "ctx": CTX, "K": 7, "codes": 16, "levels": LEVELS},
        "exam_at_or_before_step": {"token_acc": {"python": 50.0}}}))
    return d


@pytest.fixture(scope="module")
def rel(release_dir) -> R.Release:
    return R.load_release(release_dir, verify_sha=True)


def make_writer(rel: R.Release, ctx_dim: int = 32, seed: int = 0) -> Writer:
    torch.manual_seed(seed)
    cbs = [rel.model.vq.embeddings[i].weight.detach().clone() for i in range(len(rel.levels))]
    return Writer(ctx_dim, cbs, rel.levels, d=32, layers=2, heads=4, dropout=0.0, ckpt_from=16)


def make_trainer(rel, body, arm: str, cache=None, optimizer: str = "adamw", lr: float = 1e-3) -> TR.Trainer:
    writer = make_writer(rel, body.width if body is not None else 32)
    opts = Optimizers(writer, optimizer, lr, 0.1)
    return TR.Trainer(writer, rel.model, body, rel.levels, MARKERS, DEV, False, cache, arm, opts, 1.0)


def trainer_args(rel_dir: Path, data: Path, out: Path, arm: str, steps: int, **kw) -> list:
    base = ["--release", str(rel_dir), "--data", str(data), "--out", str(out), "--arm", arm, "--steps", str(steps),
            "--batch", "2", "--lr", "3e-3", "--warmup", "2", "--layers", "2", "--width", "32", "--heads", "4",
            "--log-every", "1", "--eval-every", str(steps), "--eval-pages", "2", "--train-pages", "6", "--device", "cpu",
            "--markers", "253,254,255,256", "--sep-id", "0", "--threads", "2"]
    for k, v in kw.items():
        base += [f"--{k.replace('_', '-')}", str(v)]
    return base


# ---- release ------------------------------------------------------------------------------------

def test_release_sha256_check_is_real(release_dir, tmp_path):
    """The manifest's sha256 is checked when asked: a tampered manifest and tampered weights both refuse; an
    untampered release loads with the hash recorded; without verify no hash is claimed."""
    good = R.load_release(release_dir, verify_sha=True)
    assert good.sha256 == R.sha256_of(release_dir / "weights.pt") and good.levels == LEVELS and good.params == sum(p.numel() for p in good.model.parameters())
    assert all(not p.requires_grad for p in good.model.parameters()) and not good.model.training
    unverified = R.load_release(release_dir, verify_sha=False)
    assert unverified.sha256 is None
    bad_manifest = tmp_path / "bad_manifest"
    bad_manifest.mkdir()
    for f in ("weights.pt", "config.json"):
        (bad_manifest / f).write_bytes((release_dir / f).read_bytes())
    m = json.loads((release_dir / "manifest.json").read_text())
    m["weights"]["sha256"] = "0" * 64
    (bad_manifest / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(R.ReleaseMismatch, match="sha256"):
        R.load_release(bad_manifest, verify_sha=True)
    R.load_release(bad_manifest, verify_sha=False)                      # not asked, not checked: and no hash claimed
    bad_weights = tmp_path / "bad_weights"
    bad_weights.mkdir()
    for f in ("config.json", "manifest.json"):
        (bad_weights / f).write_bytes((release_dir / f).read_bytes())
    sd = torch.load(release_dir / "weights.pt", weights_only=False)
    k = next(k for k, v in sd["model"].items() if v.is_floating_point())
    sd["model"][k] = sd["model"][k] + 1.0
    torch.save(sd, bad_weights / "weights.pt")
    with pytest.raises(R.ReleaseMismatch):
        R.load_release(bad_weights, verify_sha=True)
    other_levels = tmp_path / "other_levels"
    other_levels.mkdir()
    for f in ("weights.pt", "config.json"):
        (other_levels / f).write_bytes((release_dir / f).read_bytes())
    m2 = json.loads((release_dir / "manifest.json").read_text())
    m2["contract"]["levels"] = [1, 2, 3]
    (other_levels / "manifest.json").write_text(json.dumps(m2))
    with pytest.raises(R.ReleaseMismatch, match="levels"):
        R.load_release(other_levels, verify_sha=True)


# ---- teacher codes ------------------------------------------------------------------------------

def test_teacher_codes_follow_the_exam_path(rel):
    """z_to_idx / idx_to_z_q reproduce the exam's z_q exactly, and the readout of W1's codes gives the trainer's
    own token accuracy (scripts.codec_v2_train.evaluate)."""
    pages = torch.from_numpy(tiny_pages(3, 1).astype(np.int64))
    assert TG.check_path(rel.model, pages) < 1e-5          # the forward's straight-through line rounds in float32
    idx, _ = TG.teacher_codes(rel.model, pages)
    assert idx.shape == (3, sum(LEVELS)) and idx.dtype == torch.long and int(idx.max()) < 16
    z_q = rel.model.vq.idx_to_z_q(idx)
    ro = TG.readout_tokens(rel.model, z_q)
    acc_mine = float(TG.tokens_right(ro, pages).float().mean()) * 100
    acc_trainer = T.evaluate(rel.model, {"x": tiny_pages(3, 1)}, DEV, False)["eval/token_acc_x"]
    assert abs(acc_mine - acc_trainer) < 1e-9 and ro.shape == pages.shape


def test_level_inputs_match_the_reference_pooling(rel):
    """W1's per-level inputs equal the reference's: area-pool of the cumulative sum after level i-1 at L_i
    (idx_to_zhats + interpolate), and inputs[1:] concatenated equal idx_to_ncm_input."""
    pages = torch.from_numpy(tiny_pages(2, 2).astype(np.int64))
    idx, _ = TG.teacher_codes(rel.model, pages)
    codes = TG.split_codes(idx, rel.levels)
    inputs = TG.level_inputs_from_codes(rel.model.vq, codes, rel.levels)
    z_hats = rel.model.vq.idx_to_zhats(idx)[0]
    assert inputs[0].shape == (2, 1, 48) and float(inputs[0].abs().max()) == 0.0
    for i in range(1, len(rel.levels)):
        ref = F.interpolate(z_hats[i - 1].transpose(1, 2), size=(rel.levels[i],), mode="area").transpose(1, 2)
        assert torch.allclose(inputs[i], ref, atol=1e-6), i
    assert torch.allclose(torch.cat(inputs[1:], 1), rel.model.vq.idx_to_ncm_input(idx), atol=1e-6)
    assert torch.allclose(TG.codes_to_z_q(rel.model.vq, codes, rel.levels), rel.model.vq.idx_to_z_q(idx))


# ---- unit counts --------------------------------------------------------------------------------

def test_every_level_has_its_unit_count(rel):
    """Codes, inputs, logits and the span mask carry exactly L_k units at level k (schedule geo(7, 64))."""
    body = FakeBody(VOCAB, 32)
    tr = make_trainer(rel, body, "span")
    pages = tiny_pages(3, 3)
    idx = [0, 1, 2]
    ro, codes, inputs = (None, None, None)
    t = torch.from_numpy(pages.astype(np.int64))
    _, codes, inputs = tr.teacher(t)
    feats, pad, spans, mask = tr.context(pages, idx, 5, "stack")
    logits = tr.writer(feats, pad, inputs)
    assert [c.shape for c in codes] == [(3, L) for L in LEVELS]
    assert [x.shape for x in inputs] == [(3, L, 48) for L in LEVELS]
    assert [lg.shape for lg in logits] == [(3, L, 16) for L in LEVELS]
    assert mask.shape == (3, sum(LEVELS)) and LEVELS == rel.levels == [1, 2, 4, 8, 16, 32, 64]
    assert all(sp.b - sp.a == round((sp.b - sp.a)) for sp in spans)


# ---- the arms -----------------------------------------------------------------------------------

def test_span_context_is_built_as_specified(rel):
    """[fim_prefix] page[:a] [fim_suffix] page[b:] [fim_middle], span of 10 to 25 percent; the features the
    trainer feeds the writer are the body's features of exactly that; the mask marks the units whose token
    range meets the span. A context without the suffix gives different features (so the test can fail)."""
    body = FakeBody(VOCAB, 32)
    tr = make_trainer(rel, body, "span")
    pages = tiny_pages(3, 4)
    idx = [0, 1, 2]
    feats, pad, spans, mask = tr.context(pages, idx, 5, "stack")
    for b, (pi, sp) in enumerate(zip(idx, spans)):
        n = sp.b - sp.a
        assert 0.10 * CTX - 0.5 <= n <= 0.25 * CTX + 0.5 and 0 <= sp.a and sp.b <= CTX
        expect = np.concatenate([[MARKERS.prefix], pages[pi][:sp.a], [MARKERS.suffix], pages[pi][sp.b:], [MARKERS.middle]])
        ids = torch.from_numpy(expect.astype(np.int64))[None]
        ref = body.features(ids, torch.zeros_like(ids, dtype=torch.bool))[0]
        assert not pad[b, :len(expect)].any() and pad[b, len(expect):].all()
        assert torch.allclose(feats[b, :len(expect)].cpu(), ref), f"page {pi}: the writer saw another context"
        again = DT.seeded_rng(5, pi)
        assert DT.sample_span(CTX, again) == sp, "a (page, seed) pair must give the same span every time"
    for k, L in enumerate(rel.levels):
        o = sum(rel.levels[:k])
        j = torch.arange(L)
        want = (j * CTX < spans[0].b * L) & ((j + 1) * CTX > spans[0].a * L)
        assert torch.equal(mask[0, o:o + L], want), k
    wrong = np.concatenate([[MARKERS.prefix], pages[0][:spans[0].a], pages[0][spans[0].b:], [MARKERS.middle]])
    ids = torch.from_numpy(wrong.astype(np.int64))[None]
    assert not torch.allclose(feats[0, :len(wrong)].cpu(), body.features(ids, torch.zeros_like(ids, dtype=torch.bool))[0])


def test_head64_context_is_built_as_specified(rel):
    """page[:64] + [fim_middle]; the features are the body's of that sequence."""
    body = FakeBody(VOCAB, 32)
    tr = make_trainer(rel, body, "head64")
    pages = tiny_pages(2, 5)
    feats, pad, spans, mask = tr.context(pages, [0, 1], 0, "stack")
    assert spans == [None, None] and mask is None and feats.shape[:2] == (2, CTX + 1)
    for b, pi in enumerate([0, 1]):
        expect = np.concatenate([pages[pi][:64], [MARKERS.middle]])
        ids = torch.from_numpy(expect.astype(np.int64))[None]
        assert torch.allclose(feats[b].cpu(), body.features(ids, torch.zeros_like(ids, dtype=torch.bool))[0])


def test_none_arm_never_touches_the_body(rel):
    """No context: the body is never called, and two different bodies give the same loss on the same pages."""
    a = make_trainer(rel, FakeBody(VOCAB, 32, seed=0), "none")
    b = make_trainer(rel, FakeBody(VOCAB, 32, seed=1), "none")
    b.writer.load_state_dict(a.writer.state_dict())
    pages = tiny_pages(3, 6)
    assert a.context(pages, [0, 1, 2], 0, "stack") == (None, None, None, None)
    ma, mb = a.step(pages, [0, 1, 2], 0, "stack"), b.step(pages, [0, 1, 2], 0, "stack")
    assert a.body_calls == b.body_calls == 0 and ma["loss"] == mb["loss"] and ma["loss_span"] is None


# ---- the loss -----------------------------------------------------------------------------------

def test_span_loss_restricted_to_the_span():
    """With a mask, loss_span is the cross-entropy of the masked units only: garbage in the other units leaves
    it unchanged and moves loss_all. Without a mask there is no span loss."""
    torch.manual_seed(0)
    levels = [2, 4]
    logits = [torch.randn(3, 2, 16, requires_grad=True), torch.randn(3, 4, 16, requires_grad=True)]
    codes = [torch.randint(0, 16, (3, 2)), torch.randint(0, 16, (3, 4))]
    mask = torch.zeros(3, 6, dtype=torch.bool)
    mask[0, 1] = mask[1, 3] = mask[1, 5] = True
    full = writer_loss(logits, codes, mask)
    ce = [F.cross_entropy(lg.reshape(-1, 16), tg.reshape(-1), reduction="none").view(3, -1) for lg, tg in zip(logits, codes)]
    want = (ce[0][0, 1] + ce[1][1, 1] + ce[1][1, 3]) / 3
    assert abs(float(full["loss_span"]) - float(want.detach())) < 1e-6 and full["span_units"] == 3
    assert not full["loss_span"].requires_grad, "the span loss is reported, the trained loss is loss_all"
    noisy = [lg.detach().clone() for lg in logits]
    outside = ~mask
    noisy[0][outside[:, :2]] += 50.0 * torch.randn_like(noisy[0][outside[:, :2]])
    noisy[1][outside[:, 2:]] += 50.0 * torch.randn_like(noisy[1][outside[:, 2:]])
    again = writer_loss(noisy, codes, mask)
    assert abs(float(again["loss_span"]) - float(full["loss_span"])) < 1e-6
    assert abs(float(again["loss_all"]) - float(full["loss_all"].detach())) > 0.05
    assert writer_loss(logits, codes)["loss_span"] is None


# ---- training -----------------------------------------------------------------------------------

def test_a_step_reaches_every_parameter_and_the_loss_falls(rel):
    body = FakeBody(VOCAB, 32)
    tr = make_trainer(rel, body, "span", lr=3e-3)
    pages = tiny_pages(4, 7)
    losses = []
    for s in range(15):
        m = tr.step(pages, [0, 1, 2, 3], s % 3, "stack")
        if s == 0:
            missing = [n for n, p in tr.writer.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all() or float(p.grad.abs().sum()) == 0.0]
            assert not missing, f"parameters without a finite, non-zero gradient: {missing}"
        tr.apply()
        losses.append(m["loss"])
    assert losses[-1] < losses[0], (losses[0], losses[-1])
    assert all(not p.requires_grad for p in rel.model.parameters())


def test_generation_feeds_back_the_writers_own_codes(rel):
    """Heads forced to one code per level: the generated codes are those, and the reconstruction the writer
    sees at level i is the codebook's cumulative sum of ITS OWN codes, not the teacher's."""
    body = FakeBody(VOCAB, 32)
    tr = make_trainer(rel, body, "head64")
    forced = [(3 * i + 1) % 16 for i in range(len(rel.levels))]
    with torch.no_grad():
        for i, h in enumerate(tr.writer.heads):
            h.proj.weight.zero_()
            h.bias.zero_()
            h.bias[forced[i]] = 100.0
    pages = tiny_pages(2, 8)
    feats, pad, _, _ = tr.context(pages, [0, 1], 0, "stack")
    seen = []
    orig = tr.writer.level_input

    def spy(feats, pad, recon, i):
        seen.append(recon.clone())
        return orig(feats, pad, recon, i)
    tr.writer.level_input = spy
    codes = tr.writer.generate(feats, pad, rel.model.vq)
    assert [int(c[0, 0]) for c in codes] == forced and all(int(c.min()) == int(c.max()) for c in codes)
    want = TG.level_inputs_from_codes(rel.model.vq, codes, rel.levels)
    assert len(seen) == len(rel.levels)
    for i in range(len(rel.levels)):
        assert torch.allclose(seen[i], want[i], atol=1e-6), f"level {i}: the writer did not see its own reconstruction"


def test_trunk_checkpointing_changes_no_numbers(rel):
    body = FakeBody(VOCAB, 32)
    a = make_trainer(rel, body, "head64")
    a.writer.ckpt_from = 1
    b = make_trainer(rel, body, "head64")
    pages = tiny_pages(2, 9)
    ma, mb = a.step(pages, [0, 1], 0, "stack"), b.step(pages, [0, 1], 0, "stack")
    assert abs(ma["loss"] - mb["loss"]) < 1e-6


# ---- the cache ----------------------------------------------------------------------------------

def test_feature_cache_round_trip_and_refusal(tmp_path):
    body = FakeBody(VOCAB, 32)
    cache = FeatureCache(tmp_path / "c", body.tag, width=body.width)
    ids = np.array([1, 2, 3, MARKERS.middle], dtype=np.int32)
    feat = body.features(torch.from_numpy(ids.astype(np.int64))[None])[0]
    assert cache.get("ns", "head64", 4, 0, ids) is None
    cache.put("ns", "head64", 4, 0, ids, feat, None)
    cache.put("ns", "span", 4, 1, ids, feat, DT.Span(3, 9))
    d = torch.load(cache.path("ns", "span", 4, 1), weights_only=False)
    assert d["span"] == [3, 9] and d["feat"].dtype == torch.float32
    hit = cache.get("ns", "head64", 4, 0, ids)
    assert hit is not None and torch.equal(hit, feat) and cache.width == 32
    assert cache.get("ns", "head64", 4, 0, ids[:3]) is None, "other ids: a miss, never a stale hit"
    again = FeatureCache(tmp_path / "c")
    assert again.tag == body.tag and again.width == 32
    with pytest.raises(ValueError, match="written by body"):
        FeatureCache(tmp_path / "c", "another-body-h32", width=32)
    with pytest.raises(ValueError, match="no meta.json"):
        FeatureCache(tmp_path / "fresh")
    bf = FeatureCache(tmp_path / "bf", "tag", width=32)
    bf.put("ns", "none", 0, 0, ids, feat.to(torch.bfloat16), None)
    assert torch.equal(bf.get("ns", "none", 0, 0, ids), feat.to(torch.bfloat16).float())


# ---- G0 -----------------------------------------------------------------------------------------

def test_g0_rates_are_not_swapped():
    """Ten wrong positions that the body fixes, ten right positions where it proposes something else: fix rate 1,
    false-fix rate 10 / (1023 - 10). Swapped, the test fails. The selective rule applies only where p < tau."""
    truth = torch.randint(1, 200, (1, 1024))
    readout = truth.clone()
    readout[0, 1:11] = (truth[0, 1:11] + 1) % 200 + 1            # wrong at 1..10
    proposal = readout.clone()
    proposal[0, 1:11] = truth[0, 1:11]                           # fixed
    proposal[0, 11:21] = (truth[0, 11:21] + 5) % 200 + 1         # false fixes on right positions
    p = torch.ones(1, 1024)
    p[0, 1:11] = 0.05
    p[0, 11:21] = 0.2
    r = G0.g0_rates(readout, truth, proposal, p)
    assert r["fix_rate"] == 1.0 and r["n_wrong"] == 10 and r["n_fixed"] == 10
    assert abs(r["false_fix_rate"] - 10 / 1013) < 1e-12 and r["n_false"] == 10
    # the extra rule (the dictionary's doubt): the dictionary doubts exactly the wrong positions
    p_dict = torch.full((1, 1024), 0.9)
    p_dict[0, 1:11] = 0.05
    d = G0.g0_rates(readout, truth, proposal, p, tau=0.5, p_dict=p_dict, select="dict")
    assert d["fix_rate"] == 1.0 and d["false_fix_rate"] == 0.0 and d["n_selected"] == 10
    b = G0.g0_rates(readout, truth, proposal, p, tau=0.1, p_dict=p_dict, select="both")
    assert b["fix_rate"] == 1.0 and b["n_false"] == 0, "both doubts: p=0.2 positions are out"
    with pytest.raises(ValueError, match="dictionary's token probabilities"):
        G0.g0_rates(readout, truth, proposal, p, tau=0.1, select="dict")
    fixed = G0.apply_repair(readout, proposal, p, 0.5, p_dict=p_dict, select="dict")
    assert torch.equal(fixed, truth), "the dictionary's doubt rule repairs every wrong position and touches nothing else"
    assert r["fix_rate"] != r["false_fix_rate"]
    s = G0.g0_rates(readout, truth, proposal, p, tau=0.1)
    assert s["fix_rate"] == 1.0 and s["false_fix_rate"] == 0.0 and s["n_selected"] == 10
    rep = G0.apply_repair(readout, proposal, p, 0.1)             # p 0.05 < 0.1: the fixes; p 0.2: the false fixes stay out
    assert torch.equal(rep[0, 1:11], truth[0, 1:11]) and torch.equal(rep[0, 11:], readout[0, 11:]) and int(rep[0, 0]) == int(readout[0, 0])
    names = torch.zeros(1, 1024, dtype=torch.bool)
    names[0, 1:6] = True
    n = G0.g0_rates(readout, truth, proposal, p, subset=names)
    assert n["fix_rate"] == 1.0 and n["n_wrong"] == 5 and n["false_fix_rate"] == 0.0


def test_fake_body_proposal_and_features_are_causal():
    body = FakeBody(VOCAB, 32)
    ids = torch.randint(1, 200, (2, 40))
    f = body.features(ids)
    f2 = body.features(ids.clone())
    f2[0, 20:] = 999.0
    changed = ids.clone()
    changed[0, 25] = 7
    f3 = body.features(changed)
    assert torch.allclose(f3[0, :23], f[0, :23]), "a change at position 25 must not reach positions before 23 (two causal layers of kernel 3)"
    assert not torch.allclose(f3[0, 25:], f[0, 25:])
    prop, p = body.propose(ids, ids)
    lg = (body._hidden(ids, torch.zeros_like(ids, dtype=torch.bool))[:, :-1] @ body.out).float()
    assert torch.equal(prop[0, 1:], lg[0].argmax(-1)) and (prop[:, 0] == -1).all() and (p[:, 0] == 1).all()
    assert torch.allclose(p[0, 1:], torch.softmax(lg[0], -1).gather(1, ids[0, 1:, None]).squeeze(1))


def test_names_by_the_cheap_definition():
    class Tok:
        pieces = {1: "\u0120def", 2: "\u0120foo", 3: "foo", 4: "\u0120(", 5: "\u0120Bar9", 6: "\u0120 1", 7: "\u0120class", 8: "\u0120_x"}

        def convert_ids_to_tokens(self, i):
            return self.pieces[i]
    truth = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    m = G0.name_mask(Tok(), truth)
    assert m.tolist() == [[False, True, True, False, True, False, False, True]], "keywords and punctuation are not names"
    byte = T.ByteTok()
    mb = G0.name_mask(byte, torch.tensor([[ord("a") + 1, ord("(") + 1, ord("_") + 1, ord("1") + 1]]))
    assert mb.tolist() == [[True, False, True, False]]


# ---- G1 -----------------------------------------------------------------------------------------

def test_g1_ceiling_from_readouts(rel):
    body = FakeBody(VOCAB, 32)
    truth = torch.from_numpy(tiny_pages(4, 10).astype(np.int64))
    readout = truth.clone()
    readout[0, 5] = (truth[0, 5] + 1) % 200 + 1
    res = G1.ceiling_from_readouts(readout, truth, ["python", "python", "c", "c"], body, 0.3, rel.tokenizer, DEV)
    proposal, p = body.propose(readout, readout)
    rep = G0.apply_repair(readout, proposal, p, 0.3)
    assert res["overall"]["before"]["tokens_right"] == 100 * (4 * CTX - 1) / (4 * CTX)
    assert res["overall"]["after"]["pages_exact"] == int(rep.eq(truth).all(1).sum())
    assert res["threshold"] == 0.3 and set(res["per_lang"]) == {"python", "c"}


def test_corrupt_codes_breaks_only_the_band_and_only_a_share():
    """A wrong code is never its own, only the band is touched, the share holds, the same seed repeats."""
    levels = [1, 2, 4, 8]
    idx = torch.arange(15).view(1, 15) % 16
    big = idx.repeat(2000, 1)
    same, info = G1.corrupt_codes(idx, levels, 1, 4, 0.0, 16, seed=3)
    assert torch.equal(same, idx) and info["codes_changed"] == 0 and info["codes_in_band"] == 15
    all_bad, info = G1.corrupt_codes(idx, levels, 2, 3, 1.0, 16, seed=3)
    band = torch.tensor([False] + [True] * 6 + [False] * 8)
    assert torch.equal(all_bad[:, ~band], idx[:, ~band])                       # levels 1 and 4 untouched
    wrong = all_bad[:, band]
    assert bool(((wrong != idx[:, band]) & (wrong >= 0) & (wrong < 16)).all())
    assert info == {"levels": [2, 3], "rate": 1.0, "seed": 3, "codes_in_band": 6, "codes_changed": 6}
    many, info = G1.corrupt_codes(big, levels, 1, 4, 1.0, 16, seed=9)       # "never its own" on a large draw
    assert bool((many != big).all()) and info["codes_changed"] == 30_000
    half, info = G1.corrupt_codes(big, levels, 1, 4, 0.5, 16, seed=5)
    again, _ = G1.corrupt_codes(big, levels, 1, 4, 0.5, 16, seed=5)
    other, _ = G1.corrupt_codes(big, levels, 1, 4, 0.5, 16, seed=6)
    assert 0.47 < info["codes_changed"] / info["codes_in_band"] < 0.53
    assert torch.equal(half, again) and not torch.equal(half, other)
    with pytest.raises(SystemExit):
        G1.corrupt_codes(idx, levels, 3, 9, 0.5, 16)


def test_corrupt_readouts_is_the_exam_path_when_nothing_is_broken(rel):
    """Rate 0 gives the exam's own readout, word for word; every code wrong gives another; the band is checked.
    The release is read in eval mode, as load_release leaves it (an earlier test may have left this tiny one learning)."""
    rel.model.eval()
    t = torch.from_numpy(tiny_pages(2, 10).astype(np.int64))
    n_codes, dev = rel.model.vq.embeddings[0].num_embeddings, torch.device("cpu")
    clean = G0.dictionary_readouts(rel.model, t, dev, False, 2)
    same, info = G1.corrupt_readouts(rel.model, t, dev, False, 2, rel.levels, 1, len(rel.levels), 0.0, n_codes)
    assert torch.equal(same, clean) and info["codes_changed"] == 0 and info["codes_in_band"] == 2 * sum(rel.levels)
    bad, info = G1.corrupt_readouts(rel.model, t, dev, False, 2, rel.levels, 1, len(rel.levels), 1.0, n_codes, seed=1)
    assert info["codes_changed"] == info["codes_in_band"] > 0 and not torch.equal(bad, clean)
    assert G1.parse_band("all", 7) == (1, 7) and G1.parse_band("2-5", 7) == (2, 5)
    with pytest.raises(SystemExit):
        G1.parse_band("5-9", 7)


def test_g1_script_records_the_codes_it_broke(release_dir, fake_data, tmp_path):
    """The result file says what was broken, so a broken run can never be read as a clean one."""
    out = tmp_path / "g1_corrupt.json"
    rc = G1.main(["--release", str(release_dir), "--data", str(fake_data), "--pages", "2", "--device", "cpu", "--batch", "2",
                  "--corrupt", "1.0", "--corrupt-levels", "all", "--out", str(out), "--dry-run-label"])
    assert rc == 0
    d = json.loads(out.read_text())
    assert d["corrupt"]["rate"] == 1.0 and d["corrupt"]["levels"] == [1, len(LEVELS)]
    assert d["corrupt"]["codes_changed"] == d["corrupt"]["codes_in_band"] > 0


# ---- Muon ---------------------------------------------------------------------------------------

def test_muon_orthogonalizes_matrices_and_adam_takes_the_rest(rel):
    w = make_writer(rel, 32)
    opts = Optimizers(w, "muon", 1e-2, 0.1, muon_lr=0.02)
    assert opts.muon is not None and opts.n_muon == 1 + 1 + 2 * 4      # ctx_proj, recon_proj, qkv/proj/fc/fc2 per block
    muon_params = {id(p) for g in opts.muon.param_groups for p in g["params"]}
    adam_params = {id(p) for g in opts.adam.param_groups for p in g["params"]}
    assert not muon_params & adam_params and len(muon_params | adam_params) == len(list(w.parameters()))
    names = dict((id(p), n) for n, p in w.named_parameters())
    assert all(names[i].startswith(("blocks.", "ctx_proj", "recon_proj")) for i in muon_params)
    adam_named = [(names[id(p)], p) for g in opts.adam.param_groups for p in g["params"]]
    assert all(p.ndim == 1 or n.startswith(("heads.", "pos", "lvl", "ln_f")) for n, p in adam_named), adam_named
    feats = torch.randn(2, 10, 32)
    logits = w(feats, torch.zeros(2, 10, dtype=torch.bool), [torch.randn(2, L, 48) for L in rel.levels])
    loss = writer_loss(logits, [torch.randint(0, 16, (2, L)) for L in rel.levels])["loss_all"]
    loss.backward()
    before = {n: p.detach().clone() for n, p in w.named_parameters()}
    opts.step()
    upd = (w.blocks[0].qkv.weight.detach() - before["blocks.0.qkv.weight"]) / 0.02
    raw = w.blocks[0].qkv.weight.grad.clone()
    sv, sv_raw = torch.linalg.svdvals(upd), torch.linalg.svdvals(raw)
    assert float(sv_raw.max() / sv_raw.min()) > 100 * float(sv.max() / sv.min()), "Muon did not concentrate the spectrum"
    assert abs(float(sv.max()) - math.sqrt(3)) < 0.5, float(sv.max())      # tall 96 x 32: scaled by sqrt(96 / 32)
    q1, _ = torch.linalg.qr(torch.randn(64, 64))
    q2, _ = torch.linalg.qr(torch.randn(64, 64))
    well = q1 @ torch.diag(0.5 + torch.rand(64)) @ q2.T     # singular values in [0.5, 1.5]: go to about all ones
    sv_well, sv_well_raw = torch.linalg.svdvals(opts.muon.orthogonalize(well, 5)), torch.linalg.svdvals(well)
    assert sv_well.min() > 0.6 and sv_well.max() < 1.2 and float(sv_well.max() / sv_well.min()) < 2.0 < float(sv_well_raw.max() / sv_well_raw.min())
    assert opts.adam.state and all(s["exp_avg"].abs().sum() > 0 for s in opts.adam.state.values())
    assert opts.muon.state[next(iter(opts.muon.param_groups[0]["params"]))]["mom"].abs().sum() > 0
    from scripts.writer_exp.writer import Muon
    one_d = Muon([w.heads[0].bias], lr=0.01)
    w.heads[0].bias.grad = torch.ones_like(w.heads[0].bias)
    with pytest.raises(TypeError, match="2-D"):
        one_d.step()
    assert abs(lr_at(0, 10, 1.0, 0.1, 100) - 0.1) < 1e-9 and abs(lr_at(10, 10, 1.0, 0.1, 100) - 1.0) < 1e-9
    assert abs(lr_at(100, 10, 1.0, 0.1, 100) - 0.1) < 1e-9


# ---- pages from parquet and the held-out split -------------------------------------------------

@pytest.fixture(scope="module")
def fake_data(tmp_path_factory) -> Path:
    """A data folder in the shape of data/stack_v2: dedup/data/<lang>/*.parquet and eval_v2.npz."""
    d = tmp_path_factory.mktemp("data")
    rnd = random.Random(1)
    for lang in DT.LANGS:
        docs = []
        for k in range(24):
            if k % 2 == 0:
                docs.append(f"int f{lang}_{k}(void) {{\n" + "  return 1;\n" * rnd.randint(60, 160) + "}\n")
            else:
                docs.append(f"int s{lang}_{k} = {k};\n" * 3)
        p = d / "dedup" / "data" / lang / "data-00000-of-00001.parquet"
        p.parent.mkdir(parents=True)
        pq.write_table(pa.table({"content": docs}), p)
    np.savez(d / "eval_v2.npz", **{l: tiny_pages(3, 20 + i) for i, l in enumerate(DT.LANGS)})
    return d


def test_stack_pages_and_the_heldout_split(fake_data):
    pages = DT.stack_pages(fake_data, T.ByteTok(), CTX, 0, 40)
    assert pages.shape == (40, CTX) and pages.dtype == np.int32 and pages.min() >= 0 and pages.max() <= 256
    tr, held = DT.split_by_index(40, 10)
    assert len(tr) == 36 and len(held) == 4 and not set(tr) & set(held) and held.tolist() == [0, 10, 20, 30]
    held_docs = [d for lang in DT.LANGS for d in pq.read_table(fake_data / "dedup" / "data" / lang / "data-00000-of-00001.parquet").column("content").to_pylist()
                 if D.heldout(d)]
    if held_docs:
        ids = T.ByteTok()(held_docs, add_special_tokens=False)["input_ids"]
        assert not any(np.array_equal(p, np.array(x[:CTX], dtype=np.int32)) for p in pages for x in ids), "a held-out file's window trained"
    ev = DT.load_eval_pages(fake_data)
    assert set(ev) == set(DT.LANGS) and all(ev[l].shape == (3, CTX) for l in DT.LANGS)
    arr, langs = DT.eval_pages_array(ev, 2)
    assert arr.shape == (6, CTX) and langs == ["python", "python", "c", "c", "rust", "rust"]


def test_stack_pages_tells_each_page_its_language(fake_data):
    """Catches: pages kept without the language of the file each was cut from. The write feed's rules read a
    language (F2's function heads): called by the store's name, a page gives no function and no lesson says why."""
    langs: list = []
    pages = DT.stack_pages(fake_data, T.ByteTok(), CTX, 0, 40, langs_out=langs)
    assert len(langs) == len(pages) and set(langs) <= set(DT.LANGS)
    own = {ln: {pg.tobytes() for pg in DT.stack_pages(fake_data, T.ByteTok(), CTX, 0, 10_000, langs=[ln])} for ln in DT.LANGS}
    assert all(pg.tobytes() in own[lang] for pg, lang in zip(pages, langs, strict=True)), "a page is not a window of a file of its language"
    whole: list = []
    DT.stack_pages(fake_data, T.ByteTok(), CTX, 0, 10_000, langs_out=whole)
    assert langs == whole[:len(pages)] and set(whole) == set(DT.LANGS), "the names are the whole cut's first names, in order"
    assert np.array_equal(DT.stack_pages(fake_data, T.ByteTok(), CTX, 0, 40), pages), "telling the languages changes no page"
    cut = DT.stack_pages(fake_data, T.ByteTok(), CTX, 0, 1_000, langs_out=langs)
    assert len(langs) == len(cut) and len(langs) > len(pages), "the list ends with the pages returned, and no more"


def test_stack_pages_opens_with_one_page_of_each_language_in_turn(fake_data):
    """Catches: the budget filled by the first language's first file. Measured 12 Dec (13:34 and 15:28): the
    shared cutter's 6,240 pages were all Python (52 of 60 sampled read as Python), so the predictor ladder's pool
    taught one language while its plan said a third each. A small budget must still be mixed: the front alternates."""
    whole: list = []
    DT.stack_pages(fake_data, T.ByteTok(), CTX, 0, 10_000, langs_out=whole)
    assert whole[:len(DT.LANGS)] == list(DT.LANGS), "the first pages are one of each language, in turn"
    small: list = []
    DT.stack_pages(fake_data, T.ByteTok(), CTX, 0, 6, langs_out=small)
    assert set(small) == set(DT.LANGS) and small == whole[:6], "a budget of six pages still holds every language"


def test_stack_pages_mixed_cuts_a_third_from_each_language(fake_data):
    """Catches: a page budget filled by the first language's file before any other is read. Measured 12 Dec 13:34 on
    the real stack: the 6,240 pages of the ladder's cache are all Python, cut from one shard."""
    langs: list = []
    pages = DT.stack_pages_mixed(fake_data, T.ByteTok(), CTX, 0, 40, langs_out=langs)
    assert pages.shape == (40, CTX) and langs == ["python", "c", "rust"] * 13 + ["python"]
    own = {ln: {pg.tobytes() for pg in DT.stack_pages(fake_data, T.ByteTok(), CTX, 0, 10_000, langs=[ln])} for ln in DT.LANGS}
    assert all(pg.tobytes() in own[lang] for pg, lang in zip(pages, langs, strict=True)), "a page is not a window of a file of its language"
    short = DT.stack_pages_mixed(fake_data, T.ByteTok(), CTX, 0, 40, langs=["python", "rust"])
    assert short.shape == (40, CTX) and set(np.asarray(short[0]).tolist()) != set(), "two languages asked, two cut"


# ---- the trainer end to end ----------------------------------------------------------------------

def _repair_fn(body):
    return lambda ro, t, th: G0.repair(body, ro, t, th)


def test_trainer_runs_end_to_end_tiny(release_dir, fake_data, tmp_path):
    rel = R.load_release(release_dir, verify_sha=True)
    body = FakeBody(VOCAB, 32)
    a = TR.parse_args(trainer_args(release_dir, fake_data, tmp_path / "span", "span", 4, span_seeds=2))
    e = TR.run(a, body=body, release=rel, repair_fn=_repair_fn(body))
    rows = [json.loads(l) for l in (tmp_path / "span" / "results.jsonl").read_text().splitlines()]
    kinds = [r["kind"] for r in rows]
    assert kinds[0] == "header" and kinds.count("train") == 4 and kinds.count("eval") == 1
    h, ev = rows[0], rows[-1]
    assert h["arm"] == "span" and h["sha256"] == rel.sha256 and h["units_per_page"] == 127 and h["train_pages"] < h["pool_pages"]
    assert any("loss_span" in r for r in rows if r["kind"] == "train")
    assert 0 <= ev["A_writer"] <= 100 and 0 <= ev["A1"] <= 100 and 0 <= ev["A2"] <= 100 and ev["pages"] == 6
    assert len(ev["per_level_acc"]) == 7 and ev["per_lang"]["python"]["A1"] >= 0 and "g0_writer" in ev
    assert e["readouts"]["writer"].shape == (6, CTX) and (tmp_path / "span" / "ckpt.pt").exists()
    ck = torch.load(tmp_path / "span" / "ckpt.pt", weights_only=False)
    back = make_writer(rel).load_state_dict(ck["writer"], strict=True)
    assert ck["step"] == 4 and ck["release"] == "v0.0" and not back.missing_keys and not back.unexpected_keys
    assert e["readouts"]["truth"].shape == (6, CTX)


def test_trainer_head64_none_muon_and_cache(release_dir, fake_data, tmp_path):
    rel = R.load_release(release_dir, verify_sha=True)
    body = FakeBody(VOCAB, 32)
    for arm, opt in (("head64", "adamw"), ("none", "muon")):
        a = TR.parse_args(trainer_args(release_dir, fake_data, tmp_path / arm, arm, 3, optimizer=opt, muon_lr=0.02,
                                       **{"cache_dir": str(tmp_path / "cache")}))
        TR.run(a, body=body, release=rel)
        rows = [json.loads(l) for l in (tmp_path / arm / "results.jsonl").read_text().splitlines()]
        ev = [r for r in rows if r["kind"] == "eval"][0]
        assert rows[0]["arm"] == arm and ev["A2"] == ev["A_writer"] and rows[0]["muon_params"] == (10 if opt == "muon" else 0)
        assert all("loss_span" not in r for r in rows if r["kind"] == "train")
    files = sorted(p.name for p in (tmp_path / "cache").glob("*.pt"))
    ev_files = [f for f in files if f.startswith("eval-")]
    stack_files = sorted(f for f in files if f.startswith("stack_"))
    assert len(files) == 6 + len(stack_files) and 1 <= len(stack_files) <= 5, files
    assert all(f in {f"stack_head64_p{i:06d}_s0.pt" for i in range(1, 6)} for f in stack_files), "page 0 is held out by index: never trained or cached"
    a = TR.parse_args(trainer_args(release_dir, fake_data, tmp_path / "cached", "head64", 2, **{"cache_dir": str(tmp_path / "cache")}))
    e = TR.run(a, body=None, release=rel)                        # no body at all: every context from the cache
    assert e["readouts"]["writer"].shape == (6, CTX)
    a2 = TR.parse_args(trainer_args(release_dir, fake_data, tmp_path / "miss", "head64", 2, train_pages=8, **{"cache_dir": str(tmp_path / "cache")}))
    with pytest.raises(RuntimeError, match="no body loaded"):
        TR.run(a2, body=None, release=rel)


def test_g0_and_g1_scripts_run_tiny(release_dir, fake_data, tmp_path, capsys):
    for mod in (G0, G1):
        rc = mod.main(["--release", str(release_dir), "--data", str(fake_data), "--pages", "2", "--device", "cpu", "--batch", "2",
                       "--out", str(tmp_path / f"{mod.__name__}.json"), "--dry-run-label"])
        assert rc == 0
        out = json.loads((tmp_path / f"{mod.__name__}.json").read_text())
        assert out["dry_run"] is True and out["sha256"] and "per_lang" in out
    lines = capsys.readouterr().out.splitlines()
    assert lines and all(l.startswith("DRY RUN, not a result: ") for l in lines if l.strip())
