"""Tests for the ladder of levels in the trainer and for scripts/codec_v2_append.py: full-resolution levels appended
on a trained checkpoint (owner's order of 6 December 2026: 32 to 48 levels, nothing of the trained weights lost).
Tiny model on the processor. Every test must be able to fail."""
import copy

import numpy as np
import pytest
import torch

from scripts import codec_v2_ab as AB
from scripts import codec_v2_append as AP
from scripts import codec_v2_train as T

EXT = dict(T.TINY, extra_full_levels=3)                 # 7 levels, then 3 more at full resolution
N_OLD = len(T.geo(T.TINY["K"], T.TINY["ctx"]))


def _pages(n: int = 6, seed: int = 0) -> dict:
    g = np.random.default_rng(seed)
    return {"py": g.integers(0, T.TINY["vocab"], (n, T.TINY["ctx"])).astype(np.int64)}


def _plain_tick_index(k: int) -> list[int]:
    """The mixer a plain model serves to each level: the nearest tick of the codebook's own table."""
    ticks = np.linspace(1 / 2 / k, 1 - 1 / 2 / k, k)
    return [int(np.argmin(np.abs(ticks - i / (k - 1)))) for i in range(k)]


# ---------------------------------------------------------------- the ladder


def test_levels_of_is_the_old_ladder_and_extra_levels_are_full_resolution():
    assert T.levels_of(T.TINY) == T.geo(7, 64) == [1, 2, 4, 8, 16, 32, 64]
    assert T.levels_of(EXT) == T.geo(7, 64) + [64, 64, 64]
    assert "extra_full_levels" not in T.TINY
    for bad in (-1, 2.5, True, "3", None):
        with pytest.raises(SystemExit):
            T.levels_of(dict(T.TINY, extra_full_levels=bad))


def test_extended_model_builds_runs_forward_and_backward():
    m = T.build(EXT, 0)
    assert len(m.vq.levels) == 10 and m.vq.levels[-4:] == [64, 64, 64, 64]
    assert len(m.vq.embeddings) == 10 and len(m.vq.vqvae_vocab_sizes) == 10
    z = torch.randn(2, 64, T.TINY["E"])
    out = m.vq(z)
    assert out[0].shape == z.shape and torch.isfinite(out[0]).all() and torch.isfinite(out[1])
    out[1].backward()
    grads = [p.grad for p in m.parameters() if p.requires_grad and p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_a_plain_model_serves_mixer_i_to_level_i_for_32_levels_as_well_as_7():
    assert _plain_tick_index(7) == list(range(7))
    assert _plain_tick_index(32) == list(range(32)), "the premise of the copy: trained level i uses trained mixer i"


def test_extended_model_keeps_every_trainable_parameter_by_name_and_order():
    plain, ext = T.build(T.TINY, 0), T.build(EXT, 0)
    a = [n for n, p in plain.named_parameters() if p.requires_grad]
    b = [n for n, p in ext.named_parameters() if p.requires_grad]
    assert a == b and len(a) > 20
    extra_keys = set(ext.state_dict()) - set(plain.state_dict())
    gone_keys = set(plain.state_dict()) - set(ext.state_dict())
    assert not gone_keys, sorted(gone_keys)
    assert extra_keys == {f"vq.{p}{j}{s}" for j in range(N_OLD, N_OLD + 3)
                          for p, s in (("embeddings.", ".weight"), ("ema_cluster_size_", ""), ("ema_w_", ""), ("codebook_hit_", ""))}


def test_trained_mixers_keep_their_levels_and_new_levels_get_none():
    q = T.build(EXT, 0).vq
    for i in range(10):
        served = q.quant_resi[i / 9]
        if i < N_OLD:
            assert served is torch.nn.ModuleList.__getitem__(q.quant_resi, i), f"level {i} is served another mixer"
        else:
            assert isinstance(served, torch.nn.Identity), f"level {i} must get no mixer"
    h = torch.randn(2, 64, T.TINY["E"])
    assert torch.equal(q._apply_quant_resi(h, N_OLD + 2), h)
    changed = q._apply_quant_resi(h, 3)
    assert changed.shape == h.shape and not torch.equal(changed, h)


# ---------------------------------------------------------------- the copy


def test_old_levels_of_the_extended_model_reproduce_the_plain_model():
    plain, ext = T.build(T.TINY, 1), T.build(EXT, 1)
    assert AP.extend_model(plain, ext) == len(plain.state_dict())
    plain.eval()
    z = plain._encode_pre_quant(torch.from_numpy(_pages(6)["py"]))
    ext.eval()                                     # read, not trained: no fine-level drop, no average update
    with torch.no_grad():
        full = plain.vq(z)[0]
        rest = AP.partial_residual(ext.vq, z, N_OLD)
        assert torch.allclose(z - rest, full, atol=1e-5), "the old ladder of the extended model changed"
        assert torch.allclose(z - AP.partial_residual(ext.vq, z, 10), ext.vq(z)[0], atol=1e-5), "partial walk is not the walk"
        assert (rest ** 2).sum() > 0, "the residual after the old levels is what the new levels are fitted on"


def _fake_ckpt(c: dict, seed: int = 0) -> dict:
    m = T.build(c, seed)
    sd = copy.deepcopy(m.state_dict())
    for k, v in list(sd.items()):                   # trained levels carry a moving average: counter and sum of vectors
        if k.startswith("vq.ema_cluster_size_"):
            v.fill_(1.0)
        if k.startswith("vq.ema_w_"):
            v.copy_(sd[k.replace("vq.ema_w_", "vq.embeddings.") + ".weight"])
    return {"step": 10, "update": 1, "tokens": 640, "t_train": 1.0, "best": 0.1, "time": 0.0,
            "model": sd, "opt": {"state": {}, "param_groups": [{"params": []}]},
            "feeder": {"road": None}, "rng": {}, "mlflow_run_id": "run-x", "cfg_hash": T.config_hash(c, 0), "guard": {}}


def test_append_copies_the_old_tensors_and_starts_the_new_levels_the_codebooks_way():
    ck = _fake_ckpt(T.TINY)
    new, rep = AP.append_checkpoint(ck, T.TINY, EXT, _pages(8), seed=0)
    ext = T.build(EXT, 0)
    ext.load_state_dict(new["model"])                          # strict: nothing missing, nothing extra
    for k, v in ck["model"].items():
        assert torch.equal(new["model"][k], v), k
    for j in range(N_OLD, N_OLD + 3):
        assert torch.equal(new["model"][f"vq.ema_cluster_size_{j}"], torch.ones(T.TINY["codes"]))
        assert torch.equal(new["model"][f"vq.ema_w_{j}"], new["model"][f"vq.embeddings.{j}.weight"])
        assert int(new["model"][f"vq.codebook_hit_{j}"].sum()) == 0
    assert new["cfg_hash"] == T.config_hash(EXT, 0) != ck["cfg_hash"]
    assert (new["step"], new["update"], new["mlflow_run_id"], new["feeder"], new["opt"]) == \
        (10, 1, "run-x", ck["feeder"], ck["opt"])
    assert new["model"] is not ck["model"] and new["appended"]["levels"] == 3
    assert rep["levels"][0]["codes_in_use"] >= 0.9 * T.TINY["codes"], "the fit leaves no code unused on its own pages"


def test_append_refuses_what_it_must():
    ck = _fake_ckpt(T.TINY)
    with pytest.raises(SystemExit, match="nothing to append"):
        AP.append_checkpoint(ck, T.TINY, T.TINY, _pages(8))
    with pytest.raises(SystemExit, match="old config"):
        AP.append_checkpoint(ck, dict(T.TINY, extra_full_levels=1), EXT, _pages(8))
    broken = copy.deepcopy(ck)
    broken["model"]["vq.embeddings.0.weight"] = torch.zeros(1)
    with pytest.raises(RuntimeError):
        AP.append_checkpoint(broken, T.TINY, EXT, _pages(8))


def test_new_dictionaries_survive_a_first_training_step():
    ck = _fake_ckpt(T.TINY, seed=3)
    new, _ = AP.append_checkpoint(ck, T.TINY, EXT, _pages(8), seed=0)
    m = T.build(EXT, 0)
    m.load_state_dict(new["model"])
    before = [m.vq.embeddings[j].weight.detach().clone() for j in range(N_OLD, N_OLD + 3)]
    m.eval()
    m.vq.train()                                    # the dictionaries learn; the encoder gives the very pages of the fit
    x = torch.from_numpy(_pages(8)["py"])           # with a counter that starts at 0 the codebook's formula multiplies
    loss = m.vq(m._encode_pre_quant(x))[1]          # a centre by (1 + 99 / vectors a code): a fourfold jump at 32 each
    assert torch.isfinite(loss)
    for j, b in zip(range(N_OLD, N_OLD + 3), before):
        q = m.vq
        w = q.embeddings[j].weight.detach()
        assert torch.isfinite(w).all(), f"level {j + 1} went non-finite"
        n_k = ((getattr(q, f"ema_cluster_size_{j}") - 0.99) / 0.01).clamp(min=0)   # vectors the batch gave each code
        alpha = 0.01 * n_k / (0.99 + 0.01 * n_k)                           # its weight after one step from counter 1
        used = n_k > 1e-3
        xbar = b.clone()
        xbar[used] = (getattr(q, f"ema_w_{j}")[used] - 0.99 * b[used]) / (0.01 * n_k[used])[:, None]
        assert torch.allclose(w, (1 - alpha[:, None]) * b + alpha[:, None] * xbar, rtol=1e-4, atol=1e-5), \
            f"level {j + 1}: a code is not a blend of its centre and its batch mean (a counter that starts at 0 would be)"
        assert int(getattr(q, f"codebook_hit_{j}").sum()) >= 8, f"level {j + 1} lost its codes"
    m.eval()
    with torch.no_grad():
        assert torch.isfinite(m.vq(m._encode_pre_quant(x))[1])


# ---------------------------------------------------------------- identity and shares


def test_config_hash_is_the_one_the_live_checkpoint_carries():
    old = {k: v for k, v in T.FULL.items() if k != "extra_full_levels"}
    assert T.config_hash(old, 0) == "c396b12ded84", "the hash of the 32 level model changed"
    assert T.config_hash(T.FULL, 0) != "c396b12ded84"
    assert T.config_hash(old, 1) != "c396b12ded84"
    assert T.levels_of(T.FULL)[-17:] == [1024] * 17 and len(T.levels_of(T.FULL)) == 48


def test_the_harness_reads_a_named_config_and_otherwise_the_live_one(tmp_path):
    p = tmp_path / "config.json"
    p.write_text('{"model": {"K": 5}, "args": {"lr": 1.0}}')
    assert AB.load_config(str(p)) == {"model": {"K": 5}, "args": {"lr": 1.0}}
    live = AB.load_config("")
    assert live["model"]["K"] == 32 and set(live) >= {"model", "args"}


def test_fit_survives_a_last_short_chunk_and_the_chunk_size_changes_nothing():
    """200 pages a language in chunks of 32 leave a last chunk of 8 (the first real run died on it)."""
    plain = T.build(T.TINY, 2)
    pages = _pages(40, seed=1)                                  # 32 + 8 pages
    books = []
    for chunk in (32, 7):
        ext = T.build(EXT, 2)
        AP.extend_model(plain, ext)
        info = AP.fit_new_levels(ext, pages, seed=0, n_old=N_OLD, chunk=chunk)
        assert [d["level"] for d in info] == [8, 9, 10]
        books.append([ext.vq.embeddings[j].weight.detach().clone() for j in range(N_OLD, N_OLD + 3)])
    for a, b in zip(*books):
        assert torch.allclose(a, b, atol=1e-6), "the chunk the pages were walked in changed a dictionary"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no card on this machine")
def test_a_conversion_on_the_card_writes_processor_tensors():
    """The first real run (6 December, 15:11) stopped in its own proof line: new tensors on the card, old on the processor."""
    new, _ = AP.append_checkpoint(_fake_ckpt(T.TINY), T.TINY, EXT, _pages(8), seed=0, device="cuda")
    assert all(v.device.type == "cpu" for v in new["model"].values())
    assert all(torch.equal(new["model"][k], v) for k, v in _fake_ckpt(T.TINY)["model"].items())
