"""first_error_pos contracts: the divergence ledger's core measurement.

The survival fraction of a rollout is (first_error if any else n) / n - the
pure function must return None on a perfect rollout and the exact index of
the first mismatch otherwise, or every downstream statistic lies."""
from scripts.diagnose_rollout import first_error_pos, survival_frac


def test_all_correct_returns_none():
    assert first_error_pos([5, 6, 7], [5, 6, 7]) is None


def test_immediate_error_is_zero():
    assert first_error_pos([9, 6, 7], [5, 6, 7]) == 0


def test_mid_error():
    assert first_error_pos([5, 9, 7], [5, 6, 7]) == 1


def test_survival_frac_perfect():
    assert survival_frac([5, 6, 7], [5, 6, 7]) == 1.0


def test_survival_frac_first_quarter():
    assert survival_frac([5, 9, 9, 9], [5, 6, 7, 8]) == 0.25


def test_survival_frac_immediate():
    assert survival_frac([9, 6, 7], [5, 6, 7]) == 0.0
