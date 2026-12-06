"""Tests for scripts/codec_v2_ab.py, the A/B test on a copy. Tiny model on the processor, tiny fake pools.
Every test must be able to fail."""
import copy

import numpy as np
import pytest
import torch

from scripts import codec_v2_ab as AB
from scripts import codec_v2_train as T


def _tiny():
    return dict(T.TINY)


def _model(c):
    torch.manual_seed(0)
    return T.build(c, 0)


def _pages(c, n, seed=1):
    rng = np.random.default_rng(seed)
    return rng.integers(1, c["vocab"], size=(n, c["ctx"])).astype(np.int32)


def _pools(tmp_path, c, n=300):
    for i, lang in enumerate(AB.LANGS):
        np.save(tmp_path / f"pool_{lang}.npy", _pages(c, n, seed=10 + i))
    return tmp_path


def test_page_order_holds_the_mixture_and_the_seed(tmp_path):
    c = _pools(tmp_path, _tiny())
    cfg = _tiny()
    a, labels = AB.page_order(tmp_path, 120, cfg["ctx"], seed=0)
    b, labels_b = AB.page_order(tmp_path, 120, cfg["ctx"], seed=0)
    d, _ = AB.page_order(tmp_path, 120, cfg["ctx"], seed=1)
    assert a.shape == (120, cfg["ctx"]) and a.dtype == np.int32
    assert np.array_equal(a, b), "the same seed must give the same pages in the same order"
    assert not np.array_equal(a, d), "another seed must give another order"
    for start in (0, 40, 80):
        blk = labels[start:start + 40]
        assert (blk.count("python"), blk.count("c"), blk.count("rust")) == AB.MIX, "every block of 40 is 50 / 35 / 15"
    py = np.load(tmp_path / "pool_python.npy")
    rows = [a[i] for i, lab in enumerate(labels) if lab == "python"]
    assert all(np.array_equal(r, py[k]) for k, r in enumerate(rows)), "python rows come from the python pool in order"


def test_page_order_refuses_a_pool_that_is_too_small(tmp_path):
    c = _tiny()
    for i, lang in enumerate(AB.LANGS):
        np.save(tmp_path / f"pool_{lang}.npy", _pages(c, 10, seed=i))
    with pytest.raises(SystemExit):
        AB.page_order(tmp_path, 120, c["ctx"], seed=0)


def _flags(m):
    return {n: p.requires_grad for n, p in m.named_parameters()}


def test_apply_arm_changes_exactly_one_thing():
    c = _tiny()
    m = _model(c)
    base = float(m.vq.commitment_cost)
    f0 = _flags(m)
    info = AB.apply_arm(m, "control", 8.0)
    assert info["commitment_after"] == base and _flags(m) == f0, "the control changes nothing"
    m = _model(c)
    f0 = _flags(m)
    info = AB.apply_arm(m, "commit", 8.0)
    assert info["commitment_before"] == base and float(m.vq.commitment_cost) == 8.0
    assert _flags(m) == f0, "the commit arm freezes nothing"
    m = _model(c)
    f0 = _flags(m)
    info = AB.apply_arm(m, "freeze", 8.0)
    f1 = _flags(m)
    names = dict(m.named_parameters())
    newly = [n for n in f1 if f1[n] is False and f0[n] is True]
    kept = [n for n in f1 if f1[n]]
    assert newly and kept, "the freeze arm must freeze some parameters and keep some trainable"
    assert all(n.startswith("decoder") for n in kept), "only the decoder may stay trainable"
    assert not any(n.startswith("decoder") for n in newly), "the decoder must not be frozen"
    assert float(m.vq.commitment_cost) == base, "the freeze arm does not touch the commitment cost"
    assert info["frozen_values"] == sum(names[n].numel() for n in newly)
    with pytest.raises(SystemExit):
        AB.apply_arm(_model(c), "nothing", 8.0)


def _train(c, arm, pool, lr=1e-2):
    m = _model(c)
    before = {n: p.detach().clone() for n, p in m.named_parameters()}
    trainable = _flags(m)
    AB.apply_arm(m, arm, 8.0)
    opt = AB.make_opt(m, 0.1, lr)
    torch.manual_seed(123)
    rows, _ = AB.train_updates(m, opt, pool, 0, len(pool), c["bs"], c["accum"], 100, lr, 5, c["vocab"],
                               torch.device("cpu"), False, T.LossGuard())
    after = dict(m.named_parameters())
    changed = {n: not torch.equal(before[n], after[n].detach()) for n in before}
    return m, rows, changed, trainable


def test_training_follows_the_arm_and_the_trainer_s_schedule():
    c = _tiny()
    pool = _pages(c, 4 * c["bs"] * c["accum"], seed=5)
    m, rows, changed, trainable = _train(c, "control", pool)
    assert len(rows) == 4 and all(np.isfinite(r["ce"]) and np.isfinite(r["vq"]) for r in rows)
    assert any(changed[n] for n in changed if n.startswith("decoder")), "the control trains the decoder"
    assert any(changed[n] for n in changed if not n.startswith("decoder") and trainable[n]), "the control trains the encoder side"
    assert rows[0]["update"] == 101 and abs(rows[0]["lr"] - T.lr_at(101, 5, 1e-2)) < 1e-12, "the trainer's schedule"
    assert rows[-1]["row"] == len(pool)
    _, rows_f, changed_f, trainable_f = _train(c, "freeze", pool)
    assert len(rows_f) == 4
    # The codebooks (never trainable: they follow the encoder by a moving average) may move. Nothing else may.
    frozen = [n for n in changed_f if not n.startswith("decoder") and trainable_f[n]]
    assert frozen, "the freeze arm must have frozen parameters to check"
    assert not any(changed_f[n] for n in frozen), "frozen parameters must stay bit-identical"
    assert any(changed_f[n] for n in changed_f if n.startswith("decoder")), "the decoder still learns in the freeze arm"
    _, rows_c, _, _ = _train(c, "commit", pool)
    assert all(np.isfinite(r["ce"]) for r in rows_c)


def test_probe_reports_finite_numbers_for_both_paths():
    c = _tiny()
    m = _model(c)
    pages = {l: _pages(c, 6, seed=i + 3) for i, l in enumerate(AB.LANGS)}
    out = AB.probe(m, pages, torch.device("cpu"), False, n_pages=4, bs=2)
    for l in AB.LANGS:
        d = out[l]
        assert d["pages"] == 4
        for k in ("energy", "vq_like", "final_residual_share", "level0_share", "cosine", "real_tokens_right", "phantom_tokens_right"):
            assert np.isfinite(d[k]), k
        assert 0.0 <= d["real_tokens_right"] <= 100.0 and 0.0 <= d["phantom_tokens_right"] <= 100.0
        assert -1.0 <= d["cosine"] <= 1.0
        assert abs(d["phantom_gap"] - (d["phantom_tokens_right"] - d["real_tokens_right"])) < 1e-9
    assert m.training, "the probe must put the model back as it found it"


def _summary(arm, d_exam, d_vq, updates=130):
    exam_b = {"eval/token_acc_python": 86.0, "eval/token_acc_c": 84.0, "eval/token_acc_rust": 89.0}
    exam_a = {k: v + d_exam for k, v in exam_b.items()}
    pb = {l: {"vq_like": 0.82, "cosine": 0.87, "phantom_gap": 4.0} for l in AB.LANGS}
    pa = {l: {"vq_like": 0.82 + d_vq, "cosine": 0.87, "phantom_gap": 4.0} for l in AB.LANGS}
    return {"arm": arm, "updates": updates, "exam_before": exam_b, "exam_after": exam_a, "probe_before": pb, "probe_after": pa}


def test_decision_rule_picks_a_fix_only_when_it_cuts_the_drift_and_keeps_the_exam():
    d = AB.decide({"control": _summary("control", 0.10, 0.008), "freeze": _summary("freeze", 0.05, -0.002),
                   "commit": _summary("commit", -0.50, -0.005)})
    assert d["winner"] == "freeze", d["reason"]
    assert d["arms"]["freeze"]["dV"] == pytest.approx(-0.002) and d["arms"]["control"]["dV"] == pytest.approx(0.008)
    assert "LOST" in d["arms"]["commit"]["compared"]
    d = AB.decide({"control": _summary("control", 0.10, 0.001), "freeze": _summary("freeze", 0.05, -0.002)})
    assert d["winner"] == "none" and "did not reproduce" in d["reason"]
    d = AB.decide({"control": _summary("control", 0.10, 0.008), "freeze": _summary("freeze", 0.05, 0.004)})
    assert d["winner"] == "none", "a drift cut of only half is not a win"
    d = AB.decide({"control": _summary("control", 0.10, 0.008), "freeze": _summary("freeze", 0.05, -0.002),
                   "commit": _summary("commit", 0.30, -0.002)})
    assert d["winner"] == "commit", "both win: the larger exam gain"
    d = AB.decide({"control": _summary("control", 0.10, 0.008), "freeze": _summary("freeze", 0.05, -0.002),
                   "commit": _summary("commit", 0.05, -0.002)})
    assert d["winner"] == "commit", "a tie goes to the arm that keeps the encoder trainable"
    d = AB.decide({"control": _summary("control", 0.10, 0.008), "freeze": _summary("freeze", 0.05, -0.002, updates=60)})
    assert d["winner"] == "none" and "no:" in d["arms"]["freeze"]["compared"], "a short arm is not compared"
    d = AB.decide({"freeze": _summary("freeze", 0.05, -0.002)})
    assert d["winner"] == "none" and "no complete control" in d["reason"]
    d = AB.decide({"control": {"arm": "control"}})
    assert d["winner"] == "none" and d["arms"]["control"]["complete"] is False


def test_prop_arm_shares_the_same_total_pull_and_the_uniform_formula_is_unchanged():
    """prop: commitment 8 and per-level shares; nothing else. Without shares the loss is the run's own number."""
    c = _tiny()
    k = len(_model(c).vq.levels)
    w = [0.0] * k
    w[0], w[-1] = 0.6, 0.4
    m = _model(c)
    f0 = _flags(m)
    info = AB.apply_arm(m, "prop", 8.0, w)
    assert float(m.vq.commitment_cost) == 8.0 and m.vq.commit_weights == [0.6] + [0.0] * (k - 2) + [0.4]
    assert _flags(m) == f0, "the prop arm freezes nothing"
    with pytest.raises(SystemExit):
        AB.apply_arm(_model(c), "prop", 8.0, None)
    with pytest.raises(SystemExit):
        AB.apply_arm(_model(c), "prop", 8.0, [0.5, 0.2])
    # the formula: no shares = each level counted once then divided by the count (evaluation mode: no codebook update)
    m = _model(c).eval()
    z = torch.randn(2, c["ctx"], c["E"])
    torch.manual_seed(0)
    loss_none = float(m.vq(z)[1])
    m.vq.commit_weights = [1.0 / k] * k
    loss_even = float(m.vq(z)[1])
    m.vq.commit_weights = None
    total = 0.0
    for i in range(k):
        e = [0.0] * k
        e[i] = 1.0
        m.vq.commit_weights = e
        total += float(m.vq(z)[1])
    assert abs(total - loss_none * k) < 1e-4 * max(1.0, loss_none), "the per-level terms must add up to the run's own sum"
    m.vq.commit_weights = None


def test_probe_reports_how_many_codes_each_level_uses():
    """6 December 2026: the rule for the appended levels needs 'codes in use' a level, before and after updates."""
    c = _tiny()
    m = _model(c)
    out = AB.probe(m, {"python": _pages(c, 300)}, torch.device("cpu"), False, n_pages=8, bs=4)
    used = out["python"]["codes_in_use"]
    assert len(used) == len(m.vq.levels) == 7 and all(isinstance(u, int) for u in used)
    assert all(0 < u <= c["codes"] for u in used), used
