"""Normalizing splice for LM candidates (functional judge, 09:55 Dec 3).

A language model asked to "replace the marked block" naturally re-emits
the last line of the prefix (the `def` it is completing) or the first line
of the suffix (the line it is flowing into). Dory's 7 held-out candidates:
6 failed ast.parse on exactly that. Dropping boundary-duplicate lines
changes shape, never semantics — a wrong fix still fails the tests.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def test_drops_leading_duplicate_of_prefix_tail():
    from scripts.bench_one import normalize_middle
    prefix = "x = 1\ndef f():"
    assert normalize_middle("def f():\n    return 2", prefix, "") == "    return 2"


def test_drops_trailing_duplicate_of_suffix_head():
    from scripts.bench_one import normalize_middle
    suffix = "        formatter.write_text(text)\n    return"
    cand = "if text:\n        formatter.write_text(text)"
    assert normalize_middle(cand, "", suffix) == "if text:"


def test_duplicates_compared_on_stripped_text_not_indentation():
    from scripts.bench_one import normalize_middle
    # Dory indented the suffix line differently; still the same line
    assert normalize_middle("foo()\n                    bar()", "", "            bar()\nbaz()") == "foo()"


def test_no_duplicates_untouched():
    from scripts.bench_one import normalize_middle
    c = "    a = 1\n    b = 2"
    assert normalize_middle(c, "def f():", "    return a") == c


def test_candidate_equal_to_suffix_head_collapses_to_empty():
    from scripts.bench_one import normalize_middle
    assert normalize_middle("bar()", "", "bar()\nbaz()") == ""


def test_empty_and_whitespace_only_candidate():
    from scripts.bench_one import normalize_middle
    assert normalize_middle("", "p", "s") == ""
    assert normalize_middle("   \n\n  ", "p", "s") == ""


def test_repeated_boundary_line_eats_only_the_overlap():
    # prefix ends with 'pass', candidate legitimately starts with a new
    # 'pass' statement for a different block: one dup removed, second kept
    from scripts.bench_one import normalize_middle
    assert normalize_middle("pass\npass\nx = 1", "if a:\n    pass", "") == "pass\nx = 1"


def test_multiline_overlap_removed():
    from scripts.bench_one import normalize_middle
    suffix = "c()\nd()\ne()"
    assert normalize_middle("a()\nc()\nd()", "", suffix) == "a()"
