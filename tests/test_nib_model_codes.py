"""The codebook-enabled nib (src/nib_model.py with n_code > 0): grammar mask, routing, compatibility."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.nib_model import Nib, NibConfig  # noqa: E402


def _nib(n_code: int = 36929) -> Nib:
    torch.manual_seed(0)
    return Nib(NibConfig(d_trunk=16, d=16, n_layers=1, n_heads=2, ffn=16, n_code=n_code, n_pos=200, dropout=0.0),
               torch.randn(100, 16)).eval()


def test_grammar_mask_by_raw_slot():
    nib = _nib()
    lg = nib.code_head(torch.randn(3, nib.c.d_trunk), torch.tensor([0, 1, 7]))
    ok0 = lg[0].isfinite()
    assert ok0[36864:36929].all() and not ok0[:36864].any()          # slot 0: window count or END_C
    ok1 = lg[1].isfinite()
    assert ok1[36880:36928].all() and int(ok1.sum()) == 48           # slot 1: tail length
    ok7 = lg[2].isfinite()
    assert ok7[:36864].all() and ok7[36928] and not ok7[36864:36928].any()   # later: a code or END_C


def test_window_boundary_slot_is_a_code_slot():
    nib = _nib()
    ok = nib.code_head(torch.randn(1, nib.c.d_trunk), torch.tensor([200]))[0].isfinite()
    assert ok[:36864].all() and not ok[36864:36928].any()


def test_position_embedding_is_periodic_on_code_levels_and_clamped_on_tokens():
    nib = _nib()
    lvl = torch.tensor([[1] * 40 + [3] * 405])
    p = nib.position_ids(lvl)[0].tolist()
    assert p[39] == 39                                                  # token level: slot in level (clamped only at n_pos)
    assert p[40:43] == [0, 1, 2] and p[40 + 200] == 0 and p[40 + 201] == 1   # code level restarts every window
    assert p[40 + 404] == 4


def test_code_and_token_branches_route_by_level():
    nib = _nib()
    ids = torch.tensor([[7, 151660, 36900, 5]])                        # a token id that exceeds the code space
    lvl = torch.tensor([[1, 1, 3, 3]])
    x = nib.input_embeds(ids, lvl)
    assert x.shape == (1, 4, nib.c.d)
    only_tok = nib.input_embeds(torch.tensor([[7]]), torch.tensor([[1]]))
    assert torch.allclose(x[0, 0], only_tok[0, 0])


def test_without_codes_the_model_has_no_code_modules():
    nib = _nib(n_code=0)
    assert not any(k.startswith("code_") for k in nib.state_dict())
    assert "code_allowed" not in dict(nib.named_buffers())
