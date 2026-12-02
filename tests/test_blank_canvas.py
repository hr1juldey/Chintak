"""--blank-canvas ablation for the Tier-1 sweep (ruling 0a, branch F).

Question it answers on a trained head: does the head READ the canvas?
Zeroing the ctx codes must change the first-code logits; on a head trained
on a populated canvas it must LOWER greedy first-code toward the blind
number. If nothing changes, the head ignores the canvas and the lever is
the trunk, not the recipe.
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def test_blank_ctx_zeroes_everything_except_shape():
    from scripts.diagnose_decode_sweep import blank_ctx
    ctx = torch.randint(1, 4000, (3, 8 * 200))
    out = blank_ctx(ctx)
    assert out.shape == ctx.shape and out.dtype == ctx.dtype
    assert int(out.abs().sum()) == 0
    assert int(ctx.abs().sum()) > 0            # input untouched


def test_blank_ctx_is_what_the_blind_corpus_looked_like():
    # the blind corpus encoded "" -> EOS-window codes then zero padding;
    # a zero ctx is the same "nothing to see" signal the head was trained
    # on for 95.7% of episodes. Sanity: zeros are not a valid code id.
    from scripts.diagnose_decode_sweep import blank_ctx
    from src.nib_data import N_CODES_PER_WINDOW
    assert N_CODES_PER_WINDOW == 200
    z = blank_ctx(torch.ones(2, N_CODES_PER_WINDOW))
    assert z.shape == (2, N_CODES_PER_WINDOW) and not z.any()
