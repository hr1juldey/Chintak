"""KV-cached step decoding (Nib.new_cache / Nib.step) must equal encode() on the whole prefix."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.nib_action import END_ID  # noqa: E402
from src.nib_model import Nib, NibConfig  # noqa: E402

CFG = dict(d_trunk=32, d=32, n_layers=3, n_heads=4, ffn=48, n_pos=200, dropout=0.0)


def _run(n_code: int, T: int = 37, pad: bool = False):
    torch.manual_seed(1)
    nib = Nib(NibConfig(n_code=n_code, **CFG), torch.randn(500, 32)).eval()
    lvl = torch.tensor([[1] * 3 + [2] * 5 + [3] * 12 + [4] * (T - 20)])
    ids = torch.randint(0, n_code if n_code else 500, (1, T))
    ids[0, 0] = 3 if n_code == 0 else 36928
    states = torch.randn(1, 11, 32)
    sp = torch.zeros(1, 11, dtype=torch.bool)
    if pad:
        sp[0, 7:] = True
    with torch.no_grad():
        full = nib.encode(ids, lvl, states, sp if pad else None)[0, -1]
        cache = nib.new_cache(states, sp if pad else None)
        for t in range(T):
            last = nib.step(ids[:, t:t + 1], lvl[:, t:t + 1], cache)[0, 0]
        assert cache["slot"].item() == T - 20 - 1                       # raw slot in the current level run
    return float((full - last).abs().max()), float(full.abs().max())


def test_step_matches_encode_token_model():
    err, mag = _run(n_code=0)
    assert err < 1e-4 * max(1.0, mag), (err, mag)


def test_step_matches_encode_codes_model():
    err, mag = _run(n_code=36929)
    assert err < 1e-4 * max(1.0, mag), (err, mag)


def test_step_matches_encode_with_padded_states():
    err, mag = _run(n_code=36929, pad=True)
    assert err < 1e-4 * max(1.0, mag), (err, mag)
