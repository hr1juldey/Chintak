"""CodeDecoder (src/nib_model.py): cached step == encode, and the closing state the decoder sees at serving
time is the same one training uses (scripts/nib_train_cd.closing_state vs decode_action)."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from src.nib_action import END_ID  # noqa: E402
from src.nib_model import CodeDecoder, Nib, NibConfig  # noqa: E402

CFG = dict(d_trunk=32, d=32, n_heads=4, ffn=48, n_pos=200, dropout=0.0)


def _tiny():
    torch.manual_seed(2)
    nib = Nib(NibConfig(n_layers=2, **CFG), torch.randn(151936, 32)).eval()      # END_ID (151660) must be a valid row
    cd = CodeDecoder(NibConfig(n_layers=2, code_layers=3, n_code=36929, **CFG), emb_ref=0.7).eval()
    return nib, cd


def test_decoder_step_matches_encode():
    _, cd = _tiny()
    T = 23
    ids = torch.randint(0, 36929, (1, T))
    lvl = torch.tensor([[3] * 7 + [4] * (T - 7)])
    states = torch.randn(1, 9, 32)
    with torch.no_grad():
        full = cd.encode(ids, lvl, states)[0, -1]
        cache = cd.new_cache(states)
        for t in range(T):
            last = cd.step(ids[:, t:t + 1], lvl[:, t:t + 1], cache)[0, 0]
    assert float((full - last).abs().max()) < 1e-4 * max(1.0, float(full.abs().max()))
    assert cache["slot"].item() == T - 7 - 1
    lg = cd.code_head(torch.randn(1, 32, dtype=last.dtype), torch.tensor([0]))
    ok = lg[0].isfinite()
    assert ok[36864:36929].all() and not ok[:36864].any()


def test_serving_closing_state_equals_training_closing_state():
    from nib_train_cd import closing_state, decode_action
    nib, cd = _tiny()
    fixed = torch.zeros(1, 151936)
    fixed[0, END_ID] = 1.0                                   # the tiny nib says END at once: empty tool, empty path
    nib.head = lambda h: fixed.expand(h.shape[0], -1)
    states = torch.randn(1, 9, 32)
    sp = torch.zeros(1, 9, dtype=torch.bool)
    out_tok, parts, complete, h_end = decode_action(nib, cd, states, max_tokens=12, max_symbols=5)
    # rebuild the teacher-forced token batch from what the nib itself produced
    ts = torch.tensor([out_tok[1] + [END_ID] + out_tok[2] + [END_ID]])
    tl = torch.tensor([[1] * (len(out_tok[1]) + 1) + [2] * (len(out_tok[2]) + 1)])
    t_inp = torch.full_like(ts, END_ID)
    t_inp[0, 1:] = ts[0, :-1]
    h_train = closing_state(nib, t_inp, tl, states, sp)[0]
    assert float((h_train - h_end).abs().max()) < 1e-4 * max(1.0, float(h_end.abs().max()))
