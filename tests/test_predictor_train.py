"""The card script of the predictor ladder (plan section 6, stage B): its pure parts, tested before it was written.

`predictor_train.py` imports the writer's trainer, which needs no card to import. Nothing here loads a model:
every function under test is a function of its arguments.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.writer_exp import data as DT
from scripts.writer_exp import predictor_train as PT

ROOT = Path(__file__).resolve().parents[1]


def exam(l32, free, gain=(0.8, 0.75, 0.85)):
    """An exam as the card script writes one: every mark with its spread (low, mean, high)."""
    def mk(lo, mean, hi):
        return {"low": lo, "mean": mean, "high": hi, "min": lo, "max": hi, "n": 48}
    return {"gain": mk(*gain), "l32": mk(*l32), "free": mk(*free)}


SITS = exam((49.9, 50.9, 51.9), (20.2, 21.2, 22.2))            # the writer's own marks, with tonight's noise
CLEAN = exam((67.0, 69.0, 71.0), (44.0, 46.0, 48.0))           # +16 on level 32 by its low bound, free past 40
WEAK_WALK = exam((67.0, 69.0, 71.0), (33.0, 35.0, 37.0))       # the codes beat, free writing stays under 40


def test_s1_the_parser_and_the_rungs_table():
    p = PT.build_parser()
    a = p.parse_args(["--rung", "1", "--out", "runs/predictor/r1"])
    assert PT.rung_of(a) == {"width": 256, "layers": 4, "heads": 4, "ffn": "swiglu", "steps": 2000}
    g = p.parse_args(["--rung", "1g", "--out", "x"])
    assert PT.rung_of(g)["ffn"] == "gelu" and PT.rung_of(g)["width"] == 256
    b = p.parse_args(["--rung", "1b", "--out", "x"])
    assert PT.rung_of(b)["steps"] == 4000 and PT.rung_of(b)["ffn"] == "swiglu"
    two = p.parse_args(["--rung", "2", "--out", "x"])
    assert PT.rung_of(two) == {"width": 512, "layers": 8, "heads": 8, "ffn": "swiglu", "steps": 2000}
    cut = p.parse_args(["--rung", "1", "--out", "x", "--steps", "300", "--ffn", "gelu"])
    assert PT.rung_of(cut)["steps"] == 300 and PT.rung_of(cut)["ffn"] == "gelu"   # an explicit word wins
    assert a.pages == 8 and a.judge_every == 500 and a.row_every == 100 and a.mlflow is False and a.seed == 0
    assert a.budget_minutes == 0 and a.smoke is False and a.lr == pytest.approx(3e-4)
    with pytest.raises(SystemExit):
        p.parse_args(["--rung", "9", "--out", "x"])
    with pytest.raises(SystemExit):
        p.parse_args(["--out", "x"])                                   # no default rung: nothing runs unasked


def test_s2_every_flag_name_is_new_to_this_script():
    text = (ROOT / "scripts" / "writer_exp" / "predictor_train.py").read_text()
    for flag in ("--rung", "--out", "--release", "--data", "--cache", "--steps", "--pages", "--lr", "--warmup",
                 "--seed", "--judge-every", "--row-every", "--budget-minutes", "--mlflow", "--smoke", "--device",
                 "--ffn", "--n-pages"):
        assert text.count(f'"{flag}"') == 1, flag                      # defined once, never twice


def test_s3_the_split_every_26th_page_is_held_out_and_never_trains():
    train, held = PT.split_pool(6240)
    assert len(train) == 6000 and len(held) == 240
    assert not set(train.tolist()) & set(held.tolist())
    assert all(i % 26 == 0 for i in held.tolist()) and train.min() == 1 and train.max() == 6239
    assert len(np.unique(np.concatenate([train, held]))) == 6240


def test_s4_a_judge_page_in_the_training_pool_stops_the_run_never_a_warning():
    ev = np.arange(3 * 6, dtype=np.int32).reshape(3, 6)
    ok = ev + 1000
    assert PT.guard_never(ok, ev) is None
    bad = ok.copy()
    bad[2] = ev[1]
    with pytest.raises(ValueError) as e:
        PT.guard_never(bad, ev)
    assert "page 2" in str(e.value)
    same_other_dtype = ev.astype(np.int64)                              # the key is on the content, not the array
    with pytest.raises(ValueError):
        PT.guard_never(same_other_dtype, ev)


def test_s5_the_lesson_plan_one_in_four_at_the_judge_hole_the_rest_any_size_anywhere():
    PT.lesson_plan(0, 7, 6000)                                          # exists before anything is asked of it
    a = PT.lesson_plan(0, 7, 6000)
    assert a == PT.lesson_plan(0, 7, 6000) and a != PT.lesson_plan(1, 7, 6000)
    idx = [i for i, _ in a]
    assert len(idx) == 8 and len(set(idx)) == 8 and min(idx) >= 0 and max(idx) < 6000
    assert a[0][1] == PT.JUDGE_HOLE and a[4][1] == PT.JUDGE_HOLE         # (7 x 8 + i) % 4 == 0: lessons 0 and 4
    assert all(s != PT.JUDGE_HOLE for i, s in a if i in (idx[1], idx[2]))
    sizes, seen_judge = [], 0
    for step in range(12):
        for i, (_, s) in enumerate(PT.lesson_plan(0, step, 6000)):
            assert 0 <= s.a < s.b <= 1024
            if (step * 8 + i) % 4 == 0:
                assert s == PT.JUDGE_HOLE
                seen_judge += 1
            else:
                sizes.append(s.len)
    assert seen_judge == 24 and set(sizes) == set(PT.SIZES) == {64, 128, 256, 512}
    assert len(set(sizes[:12])) >= 2                                       # mixed inside one stretch, not sorted by size
    far = [s.a for _, s in PT.lesson_plan(0, 3, 6000) if s != PT.JUDGE_HOLE]
    assert max(far) - min(far) > 300                                     # holes sit anywhere in the page


def test_s6_the_learning_rate_warms_up_then_falls():
    assert PT.lr_at(0, 100, 3e-4, 2000) == 0.0
    assert PT.lr_at(100, 100, 3e-4, 2000) == pytest.approx(3e-4)
    assert PT.lr_at(1999, 100, 3e-4, 2000) < 0.11 * 3e-4
    mid = PT.lr_at(1050, 100, 3e-4, 2000)
    assert 0.11 * 3e-4 < mid < 0.6 * 3e-4
    assert all(0.0 <= PT.lr_at(s, 100, 3e-4, 2000) <= 3e-4 for s in range(2000))


def test_s7_steps_are_cut_to_the_budget_never_raised_above_the_plan():
    assert PT.fit_steps(0.5, 1500, 2000) == 2000                        # 2,000 steps x 0.5 s = 1,000 s: fits
    assert PT.fit_steps(0.5, 600, 2000) == 1200
    assert PT.fit_steps(0.5, 20, 2000) == 40
    assert PT.fit_steps(0.0, 600, 2000) == 2000                         # a zero pace is a clock fault: the plan stands
    assert PT.fit_steps(3.0, 600, 2000) == 200                           # 200 x 3 s = 600 s
    with pytest.raises(ValueError):
        PT.fit_steps(0.5, 0, 2000)                                      # no budget given is not a cut to zero


def test_s8_the_reading_fires_only_outside_the_spread():
    assert PT.exam_verdict(SITS) == []
    assert PT.exam_verdict(exam((49.0, 64.0, 79.0), (20.0, 30.0, 40.0))) == []     # a mean 13 up: its low bound is not
    assert PT.exam_verdict(CLEAN) == ["a"]
    assert PT.exam_verdict(WEAK_WALK) == ["a", "d"]                     # the codes written, the walk under 40: both
    assert PT.exam_verdict(exam((67.0, 69.0, 71.0), (15.0, 20.0, 25.0))) == ["d"]   # level 32 beats, free does not
    assert PT.exam_verdict(exam((49.0, 52.0, 55.0), (30.0, 45.0, 50.0))) == []   # free alone is not a reading
    edge = exam((66.0, 67.0, 68.0), (31.5, 33.0, 34.0))                 # just over both bars: 50.89 + 15, 21.19 + 10
    assert PT.exam_verdict(edge) == ["a", "d"]


def test_s9_the_ladder_reading_needs_both_rungs():
    assert PT.ladder_verdict({"1": SITS, "2": CLEAN}) == ["b"]
    assert PT.ladder_verdict({"1": SITS, "2": WEAK_WALK}) == ["b"]      # the codes beat at rung 2: size moved them
    assert PT.ladder_verdict({"1": SITS, "2": SITS}) == ["c"]
    assert PT.ladder_verdict({"1": CLEAN, "2": CLEAN}) == []
    with pytest.raises(KeyError):                                      # one rung says nothing about size
        PT.ladder_verdict({"1": SITS})
    with pytest.raises(KeyError):
        PT.ladder_verdict({"2": CLEAN})


def test_s10_everything_written_is_plain_json():
    thing = {"a": torch.tensor([1.5, 2.5]), "b": torch.tensor(3), "c": np.float32(0.5), "d": np.arange(3),
             "e": (1, 2), "f": None, "g": float("nan"), "h": [np.int64(7)], "i": {"j": torch.tensor([True])}}
    out = PT.plain(thing)
    text = json.dumps(out)
    assert json.loads(text) == {"a": [1.5, 2.5], "b": 3, "c": 0.5, "d": [0, 1, 2], "e": [1, 2], "f": None, "g": None,
                                "h": [7], "i": {"j": [True]}}
    assert isinstance(out["b"], int) and isinstance(out["a"][0], float)


def test_s11_the_baseline_must_be_the_writer_s_own():
    mine = {"level_entropy": [1.2345, 6.5], "floor_pct": [1.28, 40.0]}
    assert PT.check_baseline(mine, {"level_entropy": [1.2346, 6.5004], "floor_pct": [1.28, 40.0]}) is None
    with pytest.raises(ValueError) as e:
        PT.check_baseline(mine, {"level_entropy": [1.2345, 7.5], "floor_pct": [1.28, 40.0]})
    assert "level 2" in str(e.value)
    with pytest.raises(ValueError):
        PT.check_baseline(mine, {"level_entropy": [1.2345], "floor_pct": [1.28, 40.0]})   # a short table
    with pytest.raises(ValueError):
        PT.check_baseline(mine, {"level_entropy": [1.2345, 6.5], "floor_pct": [1.28, 41.0]})   # another floor


def test_s12_the_gateway_line_carries_the_run_and_the_clock():
    line = PT.gateway("rung 1 started", run="r1", at=0)                # the epoch is 05:30 in Kolkata
    assert line == "=== [1970-01-01 05:30:00 IST] GATEWAY run=r1: rung 1 started"
    assert PT.gateway("done", run="r2", at=0).endswith("GATEWAY run=r2: done")


def test_s16_the_marks_are_in_the_writer_s_units_percent_not_a_fraction():
    row = {"gain_pages": torch.tensor([0.5, 1.5, 1.0, 2.0])}
    r = {"which": [28, 32], "hits": torch.tensor([[1, 10], [0, 0], [2, 5], [0, 4]]), "units": torch.tensor([[2, 20], [2, 10], [4, 10], [2, 5]])}
    marks = PT.exam_marks(row, r)
    assert marks["gain"]["mean"] == 1.25 and marks["l32"]["mean"] == 45.0 and marks["l32"]["min"] == 0.0 and marks["l32"]["max"] == 80.0
    assert "free" not in marks                                           # no free writing: no mark to read
    fw = {"own": [0.1, 0.2], "teacher": [0.9, 1.0], "right": [3], "units": [4]}
    full = PT.exam_marks(row, r, fw)
    assert full["free"]["mean"] == 15.0 and full["free"]["teacher"]["mean"] == 95.0 and full["free"]["pages"] == 2
    assert full["free"]["codes_right_pct"] == 75.0 and full["free"]["level_codes_right_pct"] == [75.0]
    assert PT.exam_verdict(full) == []                                   # 45 is short of 50.89 + 15 by its low bound
    high = PT.exam_marks({"gain_pages": torch.ones(4)}, {"which": [28, 32], "hits": torch.tensor([[2, 14], [2, 14], [4, 7], [2, 7]]),
                                                       "units": torch.tensor([[2, 20], [2, 20], [4, 10], [2, 10]])}, fw)
    assert PT.exam_verdict(high) == ["d"]                                # level 32 at 70 on every page, free writing 15
    strong = PT.exam_marks({"gain_pages": torch.ones(4)}, {"which": [28, 32], "hits": torch.tensor([[2, 14], [2, 14], [4, 7], [2, 7]]),
                                                          "units": torch.tensor([[2, 20], [2, 20], [4, 10], [2, 10]])},
                            {**fw, "own": [0.5, 0.6]})
    assert PT.exam_verdict(strong) == ["a"]                              # and with the walk carrying it: (a) alone
    wide = PT.exam_marks({"gain_pages": torch.ones(4)}, {"which": [28, 32], "hits": torch.tensor([[2, 14], [2, 14], [4, 7], [2, 7]]),
                                                        "units": torch.tensor([[2, 20], [2, 20], [4, 10], [2, 10]])},
                          {**fw, "own": [0.2, 0.7]})
    assert PT.exam_verdict(wide) == []                                  # free's mean 45, its low 20: inside the spread, no reading


def test_s17_beating_is_judged_by_the_low_bound_even_when_the_mean_is_past_the_bar():
    r = {"which": [28, 32], "hits": torch.tensor([[2, 12], [2, 14], [4, 15], [2, 13]]), "units": torch.tensor([[2, 20], [2, 20], [4, 20], [2, 20]])}
    exam = PT.exam_marks({"gain_pages": torch.ones(4)}, r, {"own": [0.5, 0.6], "teacher": [0.9, 1.0], "right": [3], "units": [4]})
    assert exam["l32"]["mean"] >= PT.WRITER["level32"] + PT.L_ADD and exam["l32"]["low"] < PT.WRITER["level32"] + PT.L_ADD
    assert PT.codes_beat(exam) is False and PT.exam_verdict(exam) == []     # the mean is past the bar, the spread is not


def test_s18_no_free_writing_means_no_mark_and_no_reading_a():
    marks = PT.final_marks({"gain": {"mean": 0.5}, "l32": {"low": 70.0, "mean": 75.0}})
    assert marks["free"] == {"low": -1.0, "mean": -1.0, "high": -1.0, "n": 0}
    assert "a" not in PT.exam_verdict(marks)            # a rung that never wrote freely cannot read (a)


def test_s19_the_memorise_gap_is_how_much_more_a_held_out_page_costs():
    base = {"level_entropy": [6.0] * 48}
    seen, held = {"level_gain": [1.0] * 48}, {"level_gain": [0.5] * 48}
    assert PT.band_ce(base, seen) == 5.0 and PT.band_ce(base, held) == 5.5      # the entropy less the gain
    assert PT.memorise_gap(base, seen, held) == 0.5 and PT.memorise_gap(base, seen, seen) == 0.0


def test_s13_the_scripts_have_no_loop_inside_a_loop_and_no_branch_inside_a_branch():
    counts = {}
    for name in ("predictor.py", "predictor_train.py"):
        c = {"for": 0, "if": 0}

        def walk(node, in_for=False, in_if=False, c=c):
            for child in ast.iter_child_nodes(node):
                for_now, if_now = in_for, in_if
                if isinstance(child, (ast.For, ast.AsyncFor)):
                    c["for"] += int(in_for)
                    for_now = True
                if isinstance(child, ast.If):
                    c["if"] += int(in_if)
                    if_now = True
                walk(child, for_now, if_now)

        walk(ast.parse((ROOT / "scripts" / "writer_exp" / name).read_text()))
        counts[name] = c
    assert counts == {"predictor.py": {"for": 0, "if": 0}, "predictor_train.py": {"for": 0, "if": 0}}


def test_s14_the_merits_the_owner_ruled():
    assert PT.WRITER == {"gain": 0.774, "level32": 50.89, "free": 21.19, "teacher_free": 99.22}
    assert PT.JUDGE_HOLE == DT.Span(384, 640) and PT.TAUGHT == tuple(range(28, 41))
    assert PT.L_ADD == 15.0 and PT.F_ADD == 10.0 and PT.F_WEAK == 40.0     # plan section 5, the numbers as written
    assert PT.EVAL_PER_LANG == 208 and PT.HELDOUT_EVERY == 26 and PT.N_PAGES == 6240
