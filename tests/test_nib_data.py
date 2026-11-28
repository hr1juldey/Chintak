"""Nib dataset: episodes -> (ctx_codes, tgt_codes, task, mask).

Laws tested (ONE dataset build per process — two 60M codecs + tokenizers
in one pytest run can exhaust CPU memory):
- fixed shapes: ctx (8*200,), tgt (4*200,), task (16, 1536), mask bool
- padded target positions are code 0
- the gold text carried per item IS hunk_split's gold (single source of truth)
- train/eval disjointness guard (leak law: the locked 160 never in a train corpus)
"""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="module")
def ds():
    from src.nib_data import NibDataset
    return NibDataset(
        episodes_glob=ROOT / "data" / "episodes" / "*.jsonl",
        codec_ckpt=ROOT / "models" / "codec_v1.pt",
        n_ctx_windows=8, n_tgt_windows=4, device="cpu", max_episodes=3)


def test_shapes_and_masks(ds):
    assert len(ds) >= 1
    ctx, tgt, task, mask, meta = ds[0]
    assert ctx.shape == (8 * 200,)
    assert tgt.shape == (4 * 200,)
    assert task.shape == (16, 1536)
    assert mask.dtype == torch.bool
    assert 0 < int(mask.sum()) <= 4 * 200
    assert bool((tgt[~mask] == 0).all())
    assert meta["gold_text"] and isinstance(meta["gold_text"], str)
    assert meta["repo"] and isinstance(meta["pr"], int)


def test_gold_matches_hunk_split(ds):
    from scripts.bench_base import hunk_split
    from src.episodes import load_episodes
    _, _, _, _, meta = ds[0]
    for f in sorted((ROOT / "data" / "episodes").glob("*.jsonl")):
        for e in load_episodes(f):
            if e.repo == meta["repo"] and e.pr_number == meta["pr"]:
                split = hunk_split(e)
                assert split is not None
                assert meta["gold_text"] == split[2]
                return
    raise AssertionError("episode not found")


def test_disjointness_guard():
    from src.nib_data import assert_disjoint
    assert assert_disjoint([("click", 1402)], [("pytest", 9651)]) is None
    with pytest.raises(AssertionError):
        assert_disjoint([("click", 1402)], [("click", 1402)])
