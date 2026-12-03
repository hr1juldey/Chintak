"""Decoder reassembly under the 48-token windowing law (F16).

Targets are built by `codec_retention._windows`: non-overlapping 48-token
windows; a final leftover r>0 BACKS the last window up to the final 48
tokens, so its first 48-r tokens duplicate the previous window's tail.
Decoding all windows whole duplicates that chunk in every candidate
(10:20 Dec 3: gold-decode similarity 0.40-0.64 on that alone). The
reassembly law: windows after the first contribute only their non-
overlapping tail; a window containing EOS ends the text.

Fake codec: code value == token id, so tests build codes as token lists.
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class FakeCodec:
    """decode(idx) -> logits over idx[:, :48] (code == token id).
    ids >= 50000 are 'hallucinated pad' positions: uniform logits (the
    decoder inventing a continuation where the target had EOS padding)."""
    def parameters(self):
        return iter([torch.zeros(1)])

    def decode(self, idx):
        n_win = idx.shape[0]
        toks = idx[:, :48].reshape(1, n_win * 48)
        logits = torch.zeros(1, n_win * 48, 50257)
        conf = toks < 50000
        logits.scatter_(-1, toks.unsqueeze(-1), 20.0 * conf.float().unsqueeze(-1))
        logits = logits + (~conf).float().unsqueeze(-1)   # flat on pad positions
        return logits


def codes_from_windows(windows):
    codes = []
    for w in windows:
        assert len(w) == 48
        codes.extend(list(w) + [0] * 152)
    return codes


def test_exact_multiple_no_overlap_appends_everything():
    from scripts.rollout_gens import codes_to_text
    w0 = list(range(1000, 1048)); w1 = list(range(2000, 2048))
    out = codes_to_text(FakeCodec(), None, codes_from_windows([w0, w1]))
    assert out == [1000 + i for i in range(48)] + [2000 + i for i in range(48)]


def test_backed_up_final_window_contributes_only_its_new_tail():
    # L = 48 + 10: w1 = last 48 tokens = ids[10:58] -> first 38 duplicate w0's tail
    from scripts.rollout_gens import codes_to_text
    ids = list(range(3000, 3058))
    w0, w1 = ids[:48], ids[10:58]
    out = codes_to_text(FakeCodec(), None, codes_from_windows([w0, w1]))
    assert out == ids


def test_eos_filler_window_stops_the_text():
    from scripts.rollout_gens import codes_to_text, EOS
    w0 = list(range(1000, 1048)); filler = [EOS] * 48; junk = list(range(7000, 7048))
    out = codes_to_text(FakeCodec(), None, codes_from_windows([w0, filler, junk]))
    assert out == w0


def test_short_middle_single_eos_padded_window():
    from scripts.rollout_gens import codes_to_text, EOS
    w = list(range(1000, 1012)) + [EOS] * 36
    assert codes_to_text(FakeCodec(), None, codes_from_windows([w])) == list(range(1000, 1012))


def test_lossy_backup_prefix_tolerates_a_few_wrong_tokens():
    # the codec's decode is lossy: the duplicated prefix may decode with a
    # few token ids changed (<=10%); the law must still be recognised
    from scripts.rollout_gens import codes_to_text
    w0 = list(range(3000, 3048))
    w1 = list(range(3030, 3078))          # backup, r=30, overlap 18 (3030..3047)
    w1[3] = 49001                           # 1 wrong id inside the overlap (5%)
    out = codes_to_text(FakeCodec(), None, codes_from_windows([w0, w1]))
    assert out == list(range(3000, 3078))


def test_tiny_coincidental_overlap_is_not_treated_as_backup():
    # one shared token at the boundary is not a backed-up window
    from scripts.rollout_gens import codes_to_text
    w0 = list(range(1000, 1048)); w1 = [1047] + list(range(2000, 2047))
    out = codes_to_text(FakeCodec(), None, codes_from_windows([w0, w1]))
    assert out == w0 + w1


def test_short_middle_ends_where_the_decoder_starts_guessing():
    # target = 10 real tokens + 38 EOS-pad; the codec decodes the pad as
    # invented code with low confidence -> cut at the first unsure position
    # with no confident continuation (rule D; 52/58 real golds exact, never early)
    from scripts.rollout_gens import codes_to_text
    w = list(range(1000, 1010)) + [50000 + i for i in range(38)]
    assert codes_to_text(FakeCodec(), None, codes_from_windows([w])) == list(range(1000, 1010))


def test_one_unsure_position_inside_real_code_does_not_cut():
    from scripts.rollout_gens import codes_to_text
    w = list(range(1000, 1020)) + [50000] + list(range(1021, 1048))
    out = codes_to_text(FakeCodec(), None, codes_from_windows([w]))
    assert len(out) == 48 and out[:20] == list(range(1000, 1020)) and out[21:] == list(range(1021, 1048))


def test_filler_window_after_content_ends_the_text():
    from scripts.rollout_gens import codes_to_text
    w0 = list(range(1000, 1048)); filler = [50000 + i for i in range(48)]
    assert codes_to_text(FakeCodec(), None, codes_from_windows([w0, filler])) == w0


def test_backed_up_window_with_a_cut_tail():
    # L = 48 + 30 but the final window decodes its last 4 positions unsure
    from scripts.rollout_gens import codes_to_text
    w0 = list(range(3000, 3048))
    w1 = list(range(3030, 3074)) + [50000] * 4
    assert codes_to_text(FakeCodec(), None, codes_from_windows([w0, w1])) == list(range(3000, 3074))


def test_no_overlap_when_window_is_a_genuine_continuation():
    # a final window whose start does NOT duplicate the previous tail is a
    # real continuation (L multiple of 48): keep it whole
    from scripts.rollout_gens import codes_to_text
    w0 = list(range(1000, 1048)); w1 = list(range(2000, 2048))
    assert codes_to_text(FakeCodec(), None, codes_from_windows([w0, w1]))[-48:] == w1


def test_empty_codes_and_hostile_shapes():
    from scripts.rollout_gens import codes_to_text
    assert codes_to_text(FakeCodec(), None, []) == []
    assert codes_to_text(FakeCodec(), None, [1] * 199) == []      # < 1 window
    assert codes_to_text(FakeCodec(), None, [1] * 200 + [2] * 100) == [1] * 48  # partial window dropped
