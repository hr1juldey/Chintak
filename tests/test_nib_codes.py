"""Codebook action format (src/nib_codes.py): symbols <-> codes, the windowing law, codec round trip."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.nib_codes import (CODEBOOK, CTX, END_C, EOS_GPT2, N_PER_WIN, NW0, TAIL0, V_CODE, Codec, codes_to_symbols,  # noqa: E402
                           encode_action_codes, level_of_pos, make_inputs, normalize, symbols_to_codes, windows)


def test_windows_follow_the_codec_law():
    assert windows([]) == ([], 0)
    w, t = windows(list(range(10)))
    assert len(w) == 1 and t == 10 and w[0][10:] == [EOS_GPT2] * 38
    w, t = windows(list(range(96)))
    assert [len(x) for x in w] == [48, 48] and t == 48 and w[1] == list(range(48, 96))
    w, t = windows(list(range(100)))                 # leftover backs the last window up to the final 48 tokens
    assert [len(x) for x in w] == [48, 48, 48] and t == 4 and w[2] == list(range(52, 100))
    w, t = windows(list(range(48 * 40)))             # clipped to 16 windows
    assert len(w) == 16 and t == 48


def test_symbols_round_trip_and_layout():
    codes = torch.randint(0, CODEBOOK, (3, N_PER_WIN))
    sym = codes_to_symbols(codes, 17)
    assert sym[0] == NW0 + 2 and sym[1] == TAIL0 + 16 and sym[-1] == END_C and len(sym) == 2 + 600 + 1
    back, tail = symbols_to_codes(sym)
    assert tail == 17 and torch.equal(back, codes)
    assert [level_of_pos(j) for j in (0, 3, 4, 9, 10, 199)] == [0, 0, 1, 1, 2, 8]
    assert sym[2] // CODEBOOK == 0 and sym[2 + 4] // CODEBOOK == 1 and sym[2 + 199] // CODEBOOK == 8
    assert V_CODE == 36929


def test_normalize_and_expand():
    s = "/home/riju279/Documents/code/Chintak/runs/overnight/venvs/django_3.8/bin/python -m pytest tests -q"
    assert normalize(s) == "PYTHON -m pytest tests -q"
    assert normalize("cd /home/riju279/Documents/code/Chintak/runs/overnight && ls") == "ls"
    assert normalize("/home/riju279/Documents/code/Chintak/runs/func/work/django__1/x.py") == "./x.py"


def test_inputs_map_token_end_into_the_code_space():
    from src.nib_action import END_ID
    seq = torch.tensor([100, END_ID, 200, END_ID, NW0, TAIL0 + 3, 7, END_C])
    lvls = torch.tensor([1, 1, 2, 2, 3, 3, 3, 3])
    inp = make_inputs(seq, lvls, END_ID)
    assert inp.tolist() == [END_ID, 100, END_ID, 200, END_C, NW0, TAIL0 + 3, 7]


def test_codec_round_trips_real_text_through_the_symbols():
    codec = Codec("cpu")
    text = normalize("PYTHON -m pytest tests/utils_tests/test_safestring.py -q 2>&1 | tail -5")
    codes, tail = codec.encode_text(text)
    sym = codes_to_symbols(codes, tail)
    back, tail2 = symbols_to_codes(sym)
    out = codec.decode_codes(back, tail2)
    assert tail2 == tail and 0.5 < _ratio(out, text) <= 1.0


def _ratio(a: str, b: str) -> float:
    import difflib
    return difflib.SequenceMatcher(None, a, b).ratio()
