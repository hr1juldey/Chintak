"""Contracts for the decode sweep: first-code any-hit sampling, best
first-error over candidates, per-code accuracy on content."""
import torch

from scripts.diagnose_decode_sweep import (best_first_error,
                                           first_code_hits,
                                           per_code_acc)


def test_first_code_hits_when_gold_dominates():
    row = [0.0] * 4096
    row[7] = 12.0
    hits = first_code_hits(row, 7, [0.2, 0.6], 16, seed=1)
    assert all(v == 1.0 for v in hits.values())


def test_first_code_hits_absent_when_gold_never_drawn():
    row = [0.0] * 4096
    row[7] = 12.0
    hits = first_code_hits(row, 123, [0.2], 16, seed=1)
    assert hits[0.2] == 0.0


def test_first_code_hits_is_deterministic():
    row = [0.0] * 4096
    row[3] = 6.0
    row[9] = 6.0
    assert first_code_hits(row, 3, [0.4], 16, seed=2) == \
        first_code_hits(row, 3, [0.4], 16, seed=2)


def test_best_first_error_takes_the_longest_survival():
    cands = [[5, 2], [1, 9], [1, 2]]
    assert best_first_error(cands, [1, 2, 9]) == 2   # [1,2] survives 2
    assert best_first_error([[0, 0]], [1, 2]) == 0


def test_best_first_error_perfect_candidate():
    assert best_first_error([[1, 2, 3]], [1, 2, 3]) == 3


def test_per_code_acc_content_only():
    pred = [1, 2, 3, 4]
    gold = [1, 2, 9, 9]
    assert per_code_acc(pred, gold, 4) == 0.5
    assert per_code_acc(pred, gold, 2) == 1.0
    assert per_code_acc(pred, gold, 0) == 0.0
