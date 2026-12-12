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
