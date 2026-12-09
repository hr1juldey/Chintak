"""Check 0, the control, by hand: the verdict, the page, the reading of a run's judge rows."""
from __future__ import annotations

import json

from scripts.writer_exp import control_test as C


def row(step: int, free: float, kind: str = "judge", gain: float = 0.745, l32: float = 49.4) -> dict:
    return {"kind": kind, "step": step, "free": {"own_tokens_right": free, "teacher_tokens_right": 99.2},
            "gain": gain, "above": 11, "level32_pct": l32}


def test_flat_needs_every_deciding_judge_inside_the_band():
    assert C.verdict({0: 21.29, 250: 21.5, 1000: 22.0, 2000: 23.99, 3000: 18.0})["verdict"] == "FLAT"
    assert C.verdict({1000: 24.0, 2000: 22.0, 3000: 21.0})["verdict"] == "FLAT"                 # the edge is inside
    outside = C.verdict({1000: 24.01, 2000: 22.0, 3000: 21.0})
    assert outside["verdict"] == "MOVED" and outside["moved"] == [1000] and outside["missing"] == []
    assert C.verdict({1000: 22.0, 2000: 22.0, 3000: 17.99})["verdict"] == "MOVED"
    unfinished = C.verdict({250: 21.3, 1000: 40.0, 2000: 22.0})
    assert unfinished["verdict"] == "NOT READ" and unfinished["missing"] == [3000] and unfinished["moved"] == [1000]
    assert C.verdict({})["verdict"] == "NOT READ" and C.verdict({})["low"] == 18.0 and C.verdict({})["high"] == 24.0


def test_a_reading_before_the_first_deciding_judge_does_not_decide():
    assert C.verdict({0: 21.29, 250: 30.0, 500: 31.0, 1000: 21.5, 2000: 21.6, 3000: 21.7})["verdict"] == "FLAT"


def test_the_judge_rows_are_read_by_step_since_the_run_s_start():
    rows = [row(10000, 21.29, "judge_only"), row(10100, 9.0, "lesson"), row(10250, 22.0), row(11000, 23.0)]
    assert C.frees(rows) == {0: 21.29, 250: 22.0, 1000: 23.0} and C.frees([]) == {}
    assert C.verdict(C.frees(rows))["missing"] == [2000, 3000]


def test_the_page_shows_the_band_the_readings_and_the_verdict(tmp_path, capsys):
    judge = tmp_path / "judge.jsonl"
    judge.write_text("\n".join(json.dumps(r) for r in [row(10000, 21.29, "judge_only"), row(10250, 21.4), row(11000, 30.0),
                                                        row(12000, 30.5), row(13000, 30.2)]) + "\n")
    out = tmp_path / "control.txt"
    assert C.main([str(judge), str(out)]) == 0
    text = out.read_text()
    assert "VERDICT: MOVED at steps 1000, 2000, 3000" in text and "18.00 to 24.00" in text
    assert "step 1000: 30.00 of 100 tokens free" in text and "step 3000: 30.20 of 100 tokens free" in text
    assert "step 0: 21.29 of 100 tokens free" in text and "step 250: 21.40" in text and "step 9" not in text
    assert "VERDICT: MOVED" in capsys.readouterr().out
