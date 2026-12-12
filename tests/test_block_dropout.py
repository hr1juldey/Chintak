"""Dropout in the predictor's block: none by default, and then the block is the one we had."""
import torch

from scripts.writer_exp import predictor as PD


def _run(b, x):
    cos, sin = PD.rope_tables(x.shape[1], x.shape[-1] // 2)
    return b(x, cos, sin)


def test_a_block_without_dropout_answers_the_same_twice_in_training():
    torch.manual_seed(0)
    b = PD.Block(8, 2, "gelu")
    x = torch.randn(2, 6, 8)
    b.train()
    assert torch.equal(_run(b, x), _run(b, x))


def test_dropout_acts_in_training_and_not_in_reading():
    torch.manual_seed(0)
    b = PD.Block(8, 2, "gelu", dropout=0.5)
    x = torch.randn(64, 6, 8)
    b.train()
    assert not torch.equal(_run(b, x), _run(b, x))
    b.eval()
    assert torch.equal(_run(b, x), _run(b, x))


def test_reading_is_the_same_with_or_without_dropout():
    torch.manual_seed(0)
    a = PD.Block(8, 2, "gelu")
    torch.manual_seed(0)
    b = PD.Block(8, 2, "gelu", dropout=0.5)
    x = torch.randn(2, 6, 8)
    a.eval()
    b.eval()
    assert torch.equal(_run(a, x), _run(b, x))       # the same seed, the same weights: reading ignores dropout
