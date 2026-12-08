"""Tests for scripts/writer_exp/g2_direct_head.py: the head learns what is a function of its input, and the
whole measurement (collect, fit, score) runs on the fake codec."""
import argparse

import numpy as np
import torch

from scripts.writer_exp import g2_direct_head as G
from test_body_writer import LEVELS, FakeCodec, FakeRelease, page_batch


def test_a_head_learns_what_is_a_function_of_its_input():
    """Catches: a head that is never trained, or scored on something other than its own predictions."""
    g = torch.Generator().manual_seed(0)
    W = torch.randn(8, 10, generator=g)

    def data(n, seed):
        x = torch.randn(n, 8, generator=torch.Generator().manual_seed(seed))
        return x, (x @ W).argmax(-1)

    X, Y = data(6000, 1)
    Xt, Yt = data(2000, 2)
    head, tr, te = G.fit_head(X, Y, Xt, Yt, 10, 64, 3e-3, 256, 100, "cpu")
    assert tr > 99.0 and te > 95.0, (tr, te)        # chance is 10 percent here
    assert G.accuracy(G.Head(8, 10, 64), Xt, Yt, "cpu") < 30.0, "an untrained head reads near chance, so the score can be low"


def test_collect_and_run_on_the_fake_codec():
    torch.manual_seed(0)
    rel = FakeRelease(FakeCodec())
    train, test = page_batch(6, seed=5).numpy(), page_batch(4, seed=6).numpy()
    X, Y = G.collect(rel, train, batch=2)
    assert [len(x) for x in X] == [6 * L for L in LEVELS] and X[0].dtype == torch.float16 and Y[0].dtype == torch.int64
    a = argparse.Namespace(hidden=32, lr=1e-3, batch=64, min_steps=3, collect_batch=2)
    out = G.run(rel, train, test, a)
    assert [r["epochs"] for r in out["levels"]] == [4, 2, 1], "at least three steps a level: four epochs of one step at the coarse level, one of three at the fine"
    assert [r["L"] for r in out["levels"]] == LEVELS and all(0.0 <= r["train_acc"] <= 100.0 and 0.0 <= r["test_acc"] <= 100.0 for r in out["levels"])
    assert out["levels"][-1]["train_units"] == 6 * LEVELS[-1] and out["levels"][-1]["test_units"] == 4 * LEVELS[-1]
