"""codec_roundtrip reassembly law: the last backed-up window must emit its
LAST r tokens (the true tail), not its FIRST r (duplicated earlier text).

Found 2026-11-28 by the 3-episode full-mode smoke: click#1455 decoded 330
chars vs 332 gold with window_exact/token_exact = 1.0 — the final 2 real
tokens were replaced by a re-decode of tokens 50-51. D8's -0.9% char delta
and part of its "one window off" tail class are this bug (D8's 53.2% intact
was therefore a LOWER BOUND).

Identity-codec fakes: encode = passthrough, decode = one-hot argmax identity,
tokenizer = per-character ids. A correct reassembly must return the input
text exactly for any length, incl. len % 48 != 0.
"""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.codec_retention import codec_roundtrip  # noqa: E402

V = 50304


class FakeTok:
    """char <-> ord id, one token per character."""
    def encode(self, text: str) -> list[int]:
        return [ord(c) for c in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(i) for i in ids)


class FakeModel:
    """identity codec: codes are the tokens themselves."""
    @torch.no_grad()
    def encode(self, x):
        return x.clone()

    @torch.no_grad()
    def decode(self, idx):
        oh = F.one_hot(idx.long(), V).float()
        assert oh.argmax(dim=-1).equal(idx.long())
        return oh


CASES = [1, 10, 47, 48, 49, 50, 95, 96, 97, 100, 101, 143, 144, 145, 200]


@pytest.mark.parametrize("n", CASES)
def test_roundtrip_exact_all_lengths(n):
    gold = "".join(chr(65 + (i % 58)) for i in range(n))
    out, stats = codec_roundtrip(FakeModel(), FakeTok(), gold,
                                 keep_failing=False, device="cpu")
    assert out == gold, f"n={n}: reassembly corrupted the tail: {out[-8:]!r}"
    assert stats["window_exact"] == 1.0 and stats["token_exact"] == 1.0


def test_roundtrip_keep_bypass_only_failed(n=100):
    gold = "".join(chr(65 + (i % 58)) for i in range(n))
    out, stats = codec_roundtrip(FakeModel(), FakeTok(), gold,
                                 keep_failing=True, device="cpu")
    assert out == gold  # identity codec: nothing to bypass
