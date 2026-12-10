"""Check 5, THE PLAN: the switch --teach-levels (the levels a lesson may teach), and the page that reads the sketch levels."""
from __future__ import annotations

import inspect
import json
import random

from scripts.writer_exp import early_test as E
from scripts.writer_exp import feed_mixer as MX
from scripts.writer_exp import writer_train as W

SKETCH = (24, 25, 26, 27)


def test_the_range_reads_its_two_ends_and_refuses_what_is_not_a_range():
    assert W.level_range("24-27") == SKETCH and W.level_range("40-40") == (40,) and W.level_range(" 28-40 ") == W.TAUGHT
    for bad in ("27-24", "0-4", "46-50", "24", ""):
        try:
            W.level_range(bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad!r} was taken")


def test_with_the_switch_a_lesson_s_level_comes_from_the_four_levels_only_each_once_in_four():
    run = W.Run.__new__(W.Run)
    run.mixer = MX.Mixer(seed=0, levels=W.TAUGHT)
    rng = random.Random(0)
    before = [run.mixer.level(rng) for _ in range(27)]                  # the bag of 13, one drawn of its third round, as a resume leaves it
    run.set_lesson_levels(W.level_range("24-27"))
    drawn = [run.mixer.level(rng) for _ in range(12)]
    assert sorted(drawn[:4]) == list(SKETCH) and sorted(drawn[4:8]) == list(SKETCH)   # the bag starts afresh
    assert run.lesson_levels == SKETCH and run.mixer.levels == SKETCH and max(drawn) <= 27 and min(before) >= 28


def test_the_judge_scores_the_lesson_levels_beside_the_sentinels_and_the_taught_band():
    run = W.Run.__new__(W.Run)
    assert run.judged == sorted(set(W.JUDGE_SENTINELS) | set(W.TAUGHT))            # off: tonight's levels
    run.lesson_levels = SKETCH
    assert run.judged == [1, 7, 14, 21, 24, 25, 26, 27, *range(28, 41)]            # on: the sketch levels are scored too


def test_the_switch_is_off_unless_asked_and_replaces_the_bag_after_the_resume():
    init, main = inspect.getsource(W.Run.__init__), inspect.getsource(W.main)
    ask = 'if str(getattr(a, "teach_levels", "") or "").strip():'
    assert ask in init and "self.set_lesson_levels(level_range(a.teach_levels))" in init
    assert init.index("self.mixer.load(self.prev[\"mixer\"])") < init.index("self.set_lesson_levels(")   # after the resume, or the resume undoes it
    assert '"--teach-levels"' in main


def test_the_reading_needs_half_a_nat_at_three_of_the_four_levels_at_the_last_judge():
    def gains(a, b, c, d):
        return {24: {1000: a}, 25: {1000: b}, 26: {1000: c}, 27: {1000: d}}

    ok = E.verdict(gains(0.9, 0.6, -0.2, 0.5))
    assert ok["verdict"] == "PASS" and ok["reaching"] == [24, 25, 27]                # 0.5 itself reaches ("0.5 or more")
    short = E.verdict(gains(0.9, 0.49, -0.2, 0.7))
    assert short["verdict"] == "FAIL" and short["reaching"] == [24, 27]
    assert E.verdict(gains(-1.5, -1.4, -1.2, -1.52))["reaching"] == []                # where the control starts
    lost = E.verdict({24: {1000: 0.9}, 25: {1000: 0.9}, 26: {1000: 0.9}, 27: {250: 0.1}})
    assert lost["verdict"] == "NOT READ" and lost["missing"] == [27]


def test_the_page_shows_each_level_s_gain_at_every_judge_and_the_control_beside(tmp_path, capsys):
    def row(step, gains, free, kind="judge"):
        lg, lp, hp = [None] * 48, [None] * 48, [None] * 48
        for lv, g in gains.items():
            lg[lv - 1], lp[lv - 1], hp[lv - 1] = g, 50.0, 48.0
        return {"kind": kind, "step": step, "level_gain": lg, "level_pct": lp, "hard_pct": hp, "gain": 0.745,
                "above": 11, "level32_pct": 49.4, "floor32": 1.28, "free": {"own_tokens_right": free}}

    start = {24: -1.6, 25: -1.5, 26: -1.4, 27: -1.52}
    end = {24: 0.9, 25: 0.6, 26: -0.2, 27: 0.5}
    judge, control, out = tmp_path / "judge.jsonl", tmp_path / "control.jsonl", tmp_path / "early.txt"
    judge.write_text("\n".join(json.dumps(r) for r in [row(10000, start, 21.3, "judge_only"), row(10250, start, 21.5),
                                                       row(10500, start, 21.4), row(11000, end, 21.6)]) + "\n")
    control.write_text(json.dumps(row(10000, {}, 21.29, "judge_only")) + "\n" + json.dumps(row(13000, {}, 21.5)) + "\n")
    assert E.main([str(judge), str(out), str(control)]) == 0
    text = out.read_text()
    assert "CHECK 5, THE SKETCH LEVELS." in text and "VERDICT: PASS" in text
    assert "level 24: gain -1.60 at step 0; -1.60 at 250; -1.60 at 500; 0.90 at 1000; hard units right 48.00 of 100" in text
    assert "level 26: gain -1.40 at step 0; -1.40 at 250; -1.40 at 500; -0.20 at 1000; hard units right 48.00 of 100" in text
    assert "3 of the 4 levels reach 0.5 nats or more: 24, 25, 27" in text
    assert "Free writing (levels 28 to 40, information here): step 0: 21.30; step 250: 21.50; step 500: 21.40; step 1000: 21.60" in text
    assert "The control read: step 0: 21.29; step 3000: 21.50 of 100 tokens free." in text
    assert "CHECK 5, the sketch levels: VERDICT: PASS" in capsys.readouterr().out
    failing = tmp_path / "failing.jsonl"
    failing.write_text(json.dumps(row(10000, start, 21.3, "judge_only")) + "\n" + json.dumps(row(11000, start, 21.6)) + "\n")
    assert E.main([str(failing), str(out)]) == 0 and "VERDICT: FAIL (0 of the 4 levels reach 0.5 nats or more)" in out.read_text()
