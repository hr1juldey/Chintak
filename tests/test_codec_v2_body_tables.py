"""The body's token table through one key (owner's choice C, 6 December 2026).

Every test must be able to fail. Three mutations were run on 6 December 2026, each caught: the key adding 0.01
to every row (first test); the body's rows shuffled before use (second and seventh tests); the plain embedding left
in place, only the output table started from the body (six tests)."""
import math

import pytest
import torch
from safetensors.torch import save_file

from scripts import codec_v2_body_tables as BT
from scripts import codec_v2_train as T


def fake_body(path, vocab=257, width=64, seed=0):
    """A body table for the tiny arm: rows 0 to 9 near vector a, rows 10 to 19 near vector b (a and b orthogonal),
    every other row scattered. Returns the table as saved."""
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(vocab, width, generator=g)
    a, b = torch.zeros(width), torch.zeros(width)
    a[0], b[1] = 10.0, 10.0
    q[0:10] = a + 0.01 * torch.randn(10, width, generator=g)
    q[10:20] = b + 0.01 * torch.randn(10, width, generator=g)
    q = q * 0.02
    save_file({"model.embed_tokens.weight": q}, str(path))
    return q


def arm(tmp_path):
    f = tmp_path / "body.safetensors"
    q = fake_body(f)
    return T.build(dict(T.TINY), 0, body_tables=str(f)), q


def nearest(rows, i):
    """The token whose row is closest to row i by cosine, over the whole vocabulary, i itself excluded."""
    sim = (torch.nn.functional.normalize(rows, dim=1) @ torch.nn.functional.normalize(rows[i:i + 1], dim=1).T)[:, 0]
    sim[i] = -2
    return int(sim.argmax())


def test_rows_are_the_body_rows_times_the_key(tmp_path):
    m, _ = arm(tmp_path)
    tab = m.encoder.wte.weight
    assert tuple(tab.shape) == (257, T.TINY["E"])
    assert torch.allclose(tab, m.encoder.wte.body_rows() @ m.encoder.wte.W.detach(), atol=1e-4)
    assert math.isclose(tab.norm(dim=1).mean().item(), math.sqrt(T.TINY["E"]), rel_tol=1e-3)   # the control's starting size


def test_neighbours_survive_the_key(tmp_path):
    m, _ = arm(tmp_path)
    rows = m.encoder.wte.weight.detach()
    assert all(nearest(rows, i) < 10 for i in range(10))                      # a's family stays together
    assert all(10 <= nearest(rows, i) < 20 for i in range(10, 20))            # b's family stays together


def test_the_key_learns_and_the_body_stays(tmp_path):
    m, _ = arm(tmp_path)
    x = torch.randint(0, 257, (2, T.TINY["ctx"]))
    z_q = m.vq(m._encode_pre_quant(x))[0]
    logits = m.decoder.output_layer(T.hidden_before_head(m, z_q))
    torch.nn.functional.cross_entropy(logits.reshape(-1, 257).float(), x.reshape(-1)).backward()
    key, body = m.encoder.wte.W, m.encoder.wte.Q
    assert key.grad is not None and torch.isfinite(key.grad).all() and key.grad.abs().sum() > 0
    assert body.requires_grad is False and body.grad is None
    before, key_before = body.clone(), key.detach().clone()
    torch.optim.SGD([key], lr=1e-3).step()
    assert torch.equal(body, before) and not torch.equal(key.detach(), key_before)      # the body stays, the key moves


def test_without_the_flag_nothing_changes():
    m0, m1 = T.build(dict(T.TINY), 0), T.build(dict(T.TINY), 0)
    s0, s1 = m0.state_dict(), m1.state_dict()
    assert s0.keys() == s1.keys() and all(torch.equal(s0[k], s1[k]) for k in s0)
    assert not any(k.endswith(".W") or k.endswith(".Q") for k in s0)
    assert isinstance(m0.encoder.wte, torch.nn.Embedding)


def test_a_body_of_another_vocabulary_is_refused(tmp_path):
    f = tmp_path / "small.safetensors"
    save_file({"model.embed_tokens.weight": torch.randn(256, 64)}, str(f))
    with pytest.raises(SystemExit):
        T.build(dict(T.TINY), 0, body_tables=str(f))


def test_checkpoint_round_trip(tmp_path):
    m, _ = arm(tmp_path)
    sd = m.state_dict()
    assert "encoder.wte.W" in sd and not any(k.endswith(".Q") for k in sd)          # the body itself is not saved
    again, _ = arm(tmp_path)
    again.load_state_dict(sd, strict=True)
    assert torch.equal(again.encoder.wte.weight, m.encoder.wte.weight)
    with pytest.raises(RuntimeError):
        T.build(dict(T.TINY), 0).load_state_dict(sd, strict=True)                   # a control model refuses the arm's file


def test_output_table_starts_from_the_body(tmp_path):
    m, _ = arm(tmp_path)
    control = T.build(dict(T.TINY), 0).decoder.output_layer.weight.detach()
    out = m.decoder.output_layer.weight.detach()
    assert math.isclose(out.norm(dim=1).mean().item(), control.norm(dim=1).mean().item(), rel_tol=1e-2)
    assert all(nearest(out, i) < 10 for i in range(10))
    assert all(10 <= nearest(out, i) < 20 for i in range(10, 20))


def test_the_whole_model_runs_a_step_with_the_key(tmp_path):
    m, _ = arm(tmp_path)
    x = torch.randint(0, 257, (2, T.TINY["ctx"]))
    m.train()
    z_q = m.vq(m._encode_pre_quant(x))[0]
    logits = m.decoder.output_layer(T.hidden_before_head(m, z_q))
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 257).float(), x.reshape(-1))
    loss.backward()
    grads = [p.grad for p in m.parameters() if p.grad is not None]
    assert math.isfinite(loss.item()) and grads and all(torch.isfinite(g).all() for g in grads)


def test_the_flag_is_in_the_config_hash():
    assert T.config_hash(dict(T.TINY, body_tables=True), 0) != T.config_hash(dict(T.TINY), 0)
