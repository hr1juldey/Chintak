"""The printer's pure parts: the paper's corruption, its weights, its head, its loss, its soft walk."""
import pytest
import torch

from scripts.writer_exp import printer as PR


def test_the_corruption_line_has_the_papers_shape_and_mean():
    r = PR.corrupt_rates(48, 0.9, 0.1)
    assert float(r[0]) == pytest.approx(0.9) and float(r[-1]) == pytest.approx(0.1)
    assert abs(float(r.mean()) - 0.5) < 1e-6
    assert bool((r[:-1] > r[1:]).all())                       # it falls at every level


def test_a_replaced_code_is_never_the_true_one_and_the_label_is_kept():
    g = torch.Generator().manual_seed(0)
    codes = torch.zeros(3, 6, dtype=torch.long)
    out = PR.corrupt_codes(codes, [2, 4], 1.0, 1.0, 4, g)
    assert (out != codes).all() and (codes == 0).all() and ((0 <= out) & (out < 4)).all()


def test_zero_corruption_changes_nothing_and_a_seed_repeats():
    g = torch.Generator().manual_seed(1)
    codes = torch.randint(0, 4096, (2, 8), generator=g)
    assert torch.equal(PR.corrupt_codes(codes, [4, 4], 0.0, 0.0, 4096, g), codes)
    a = PR.corrupt_codes(codes, [4, 4], 0.5, 0.5, 4096, torch.Generator().manual_seed(7))
    b = PR.corrupt_codes(codes, [4, 4], 0.5, 0.5, 4096, torch.Generator().manual_seed(7))
    assert torch.equal(a, b)


def test_a_corruption_that_rises_or_leaves_the_unit_is_refused():
    codes = torch.zeros(1, 4, dtype=torch.long)
    with pytest.raises(ValueError, match="corruption"):
        PR.corrupt_codes(codes, [4], 0.2, 0.8, 16, torch.Generator().manual_seed(0))


def test_alpha_zero_gives_every_position_the_same_weight():
    w = PR.unit_weights([2, 4, 4], 0.0)
    assert w == pytest.approx([0.1, 0.1, 0.1])                # ten positions in the page: a tenth each
    assert sum(n * x for n, x in zip([2, 4, 4], w)) == pytest.approx(1.0)


def test_alpha_one_gives_every_level_the_same_weight():
    w = PR.unit_weights([4, 4, 4], 1.0)
    assert [n * x for n, x in zip([4, 4, 4], w)] == pytest.approx([1 / 3, 1 / 3, 1 / 3])


def test_the_weight_rule_is_the_papers_equation_ten():
    lengths, alpha = [3, 5, 8], 0.3
    den = sum(float(n) ** (1 - alpha) for n in lengths)       # the paper, line 611: w_k = l_k^-a / sum l_j^(1-a)
    assert PR.unit_weights(lengths, alpha) == pytest.approx([float(n) ** (-alpha) / den for n in lengths])
    with pytest.raises(ValueError, match="alpha"):
        PR.unit_weights(lengths, 1.5)
