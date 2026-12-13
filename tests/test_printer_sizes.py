"""THE SCALE QUESTION's hands (the owner, 13 Dec): the judge's exam at several hole sizes, on a saved
checkpoint, on the processor. Each hand on its own, with no model."""
import pytest

from scripts.writer_exp import data as DT
from scripts.writer_exp import printer_sizes as SZ
from scripts.writer_exp import printer_train as PT


def test_a_hole_is_centered_by_the_judge_s_own_rule():
    assert SZ.centered(PT.FRAME, 256) == PT.JUDGE_HOLE and PT.JUDGE_HOLE.len == 256 and PT.JUDGE_HOLE.a == 384
    assert SZ.centered(1024, 64) == DT.Span(480, 544) and SZ.centered(1024, 99) == DT.Span(462, 561)
    assert SZ.centered(1024, 1024) == DT.Span(0, 1024)
    with pytest.raises(ValueError, match="a hole of 2000 tokens"):
        SZ.centered(1024, 2000)
    with pytest.raises(ValueError, match="a hole of 0 tokens"):
        SZ.centered(1024, 0)


def test_the_sweep_reads_each_size_once_and_puts_the_judge_s_hole_back():
    seen = []

    class Judge:
        def exam(self, model, read):
            seen.append(PT.JUDGE_HOLE.len)
            if PT.JUDGE_HOLE.len == 128:
                raise RuntimeError("a device fault")
            return {"sketch_codes_right_percent": 3.0, "hole_tokens_right_percent": 2.0, "level_32_codes_right_percent": 2.25}

    assert PT.JUDGE_HOLE.len == 256                                  # the judge's own hole before anything
    with pytest.raises(RuntimeError, match="device fault"):
        SZ.sweep(Judge(), None, PT.Readings(), [64, 128, 256])
    assert seen == [64, 128] and PT.JUDGE_HOLE.len == 256             # put back, however the sweep ends
    seen.clear()
    rows = SZ.sweep(Judge(), None, PT.Readings(), [512, 64])
    assert seen == [512, 64] and [r["hole"] for r in rows] == [512, 64]
    assert rows[0]["sketch_codes_right_percent"] == 3.0 and rows[1]["level_32_codes_right_percent"] == 2.25


def test_the_table_names_each_hole_its_needle_and_the_levels_of_the_ladder():
    rows = [{"hole": 64, "sketch_codes_right_percent": 5.5, "hole_tokens_right_percent": 4.0, "level_32_codes_right_percent": 3.25},
            {"hole": 128, "sketch_codes_right_percent": 4.0, "hole_tokens_right_percent": 3.0}]
    assert SZ.table(rows) == [
        "hole 64: needle 5.5 of 100, tokens 4; level 2 none, level 18 none, level 21 none, level 24 none, level 27 none, level 32 3.25",
        "hole 128: needle 4 of 100, tokens 3; level 2 none, level 18 none, level 21 none, level 24 none, level 27 none, level 32 none"]
