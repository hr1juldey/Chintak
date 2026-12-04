import torch

from src.nib_model import NibConfig, Nib, tied_distance_logits


def test_shapes_and_causality():
    torch.manual_seed(0)
    E = torch.randn(100, 32)                      # tiny fake embedding table (vocab 100, dim 32)
    cfg = NibConfig(d_trunk=32, d=16, n_layers=2, n_heads=2, ffn=32, n_levels=4, dropout=0.0)
    nib = Nib(cfg, E).eval()
    B, T, S = 2, 7, 5
    ids = torch.randint(0, 100, (B, T)); lv = torch.randint(1, 5, (B, T))
    states = torch.randn(B, S, 32)
    out = nib(ids, lv, states)
    assert out.shape == (B, T, 100) and torch.isfinite(out).all()
    # causality: changing a FUTURE input token cannot change an earlier position's logits
    ids2 = ids.clone(); ids2[:, -1] = (ids2[:, -1] + 1) % 100
    assert torch.allclose(nib(ids, lv, states)[:, :-1], nib(ids2, lv, states)[:, :-1], atol=1e-4)
    # padding of the trunk states must not leak: padded key -> same output as without it
    pad = torch.zeros(B, S, dtype=torch.bool); pad[:, -2:] = True
    states_p = states.clone(); states_p[:, -2:] = 777.0
    assert torch.allclose(nib(ids, lv, states_p, pad), nib(ids, lv, states[:, :-2]), atol=1e-4)


def test_tied_distance_equals_scaled_dot_form():
    h = torch.randn(3, 8); E = torch.randn(50, 8)
    a = tied_distance_logits(h, E, scale=1.0)
    b = 2 * h @ E.T - (E ** 2).sum(-1)[None]
    assert torch.allclose(a, b, atol=1e-5)
    # at scale 1 the softmax over the distance form is the softmax over -||h-e||^2 / 1 (up to a constant)
    assert torch.allclose(torch.log_softmax(a, -1), torch.log_softmax(-(h[:, None] - E[None]).pow(2).sum(-1), -1), atol=1e-4)


def test_param_count_nib_s():
    E = torch.randn(151936, 1536)
    cfg = NibConfig(n_layers=4)
    nib = Nib(cfg, E)
    n = sum(p.numel() for p in nib.parameters())
    assert 35e6 < n < 45e6, n       # nib-S ~ 40M trainable (table is a buffer, not a parameter)
