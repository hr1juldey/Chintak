from scripts.diagnose_pos0 import rank_of

def test_rank_of_found():
    assert rank_of(7, [3, 7, 9]) == 1

def test_rank_of_absent():
    assert rank_of(7, [1, 2]) == -1

def test_rank_of_first():
    assert rank_of(3, [3, 7]) == 0
