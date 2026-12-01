"""Contracts for the AR control arm: text normalization and the
import of the shared per-code referee."""
from scripts.diagnose_ar_control import norm_text
from scripts.diagnose_decode_sweep import per_code_acc


def test_norm_text_collapses_whitespace():
    assert norm_text("  import   os\n\nimport  sys ") == \
        "import os import sys"


def test_norm_text_strips_to_empty():
    assert norm_text("   \n\t  ") == ""


def test_per_code_acc_shared_referee():
    assert per_code_acc([1, 2, 3], [1, 2, 9], 3) == 2 / 3
