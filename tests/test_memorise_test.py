"""Check 2, MEMORISE (the flag --memorise N): the tests. Every test is named for the fault it forbids.

Plan: docs/design/WRITER_RECIPE_PLAN_2026-12-09.md, section 10.4. The pass numbers were written at 18:00, the open
choices at 22:05, both before any number of this check existed.
"""
from __future__ import annotations

import inspect
import json
import re
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_show_sample import fake_trainer

from scripts.writer_exp import memorise_test as MEM
from scripts.writer_exp import writer_train as W
from scripts.writer_exp.t1_think import lr_at

LEVELS = list(range(28, 41))
PASS_WORDS = ("95 of 100", "90 of 100")


# ---- the order of the lessons ---------------------------------------------------------------------------------------


def test_the_plan_teaches_every_page_at_every_level_once_a_pass():
    order = MEM.plan(8, LEVELS, passes=2, seed=3)
    assert len(order) == 2 * 8 * 13 == 208
    wanted = sorted((i, k) for i in range(8) for k in LEVELS)
    assert [sorted((i, k) for i, k, p in order if p == 0), sorted((i, k) for i, k, p in order if p == 1)] == [wanted, wanted]
    assert [p for _, _, p in order] == sorted(p for _, _, p in order)        # pass after pass, never mixed
    spread = MEM.plan(8, LEVELS, passes=1)
    assert [sorted(i for i, _, _ in spread[j:j + 8]) for j in (0, 8)] == [list(range(8))] * 2   # the fullest pages first: every page once in every eight


def test_the_plan_never_gives_one_page_twice_in_a_row_and_the_seed_decides_the_order():
    order = MEM.plan(8, LEVELS, passes=3, seed=3)
    assert all(a[0] != b[0] for a, b in pairwise(order))                     # across the passes too
    assert MEM.plan(8, LEVELS, passes=3, seed=3) == order
    assert MEM.plan(8, LEVELS, passes=3, seed=4) != order
    one = MEM.plan(1, LEVELS, passes=1)                                      # one page cannot help but repeat: every level once
    assert sorted(k for _, k, _ in one) == LEVELS and len(one) == 13
    assert MEM.PASSES == 15 and MEM.SEED == 20261209 and (MEM.HARD_NEED, MEM.TOKENS_NEED) == (95.0, 90.0)


# ---- the verdict, by the numbers written first ------------------------------------------------------------------------


def hard_of(pct: float, units: int = 200) -> dict:
    return {k: [round(units * pct / 100.0), units] for k in LEVELS}


def test_pass_needs_every_taught_level_at_ninety_five_and_ninety_tokens_free():
    v = MEM.verdict(hard_of(100.0), [900, 1000], LEVELS)
    assert v["pass"] and v["levels_short"] == [] and v["levels_unread"] == [] and v["free_pct"] == 90.0
    hard = hard_of(100.0)
    hard[32] = [189, 200]                                                    # 94.5 at one level: not every level
    v = MEM.verdict(hard, [900, 1000], LEVELS)
    assert not v["pass"] and v["levels_short"] == [32] and v["hard_pct"][32] == 94.5
    hard[32] = [190, 200]                                                    # exactly 95.0: the written number, passed
    assert MEM.verdict(hard, [900, 1000], LEVELS)["pass"]
    assert not MEM.verdict(hard_of(100.0), [899, 1000], LEVELS)["pass"]      # 89.9 of 100 tokens free: not enough
    hard = hard_of(100.0)
    hard[28] = [100, 200]                                                    # the first taught level short: seen, like any other
    assert MEM.verdict(hard, [900, 1000], LEVELS)["levels_short"] == [28]


def test_a_level_without_a_hard_unit_is_named_and_neither_passed_nor_failed():
    hard = hard_of(100.0)
    hard[40] = [0, 0]
    v = MEM.verdict(hard, [950, 1000], LEVELS)
    assert v["pass"] and v["levels_unread"] == [40] and v["hard_pct"][40] is None
    v = MEM.verdict({k: [0, 0] for k in LEVELS}, [950, 1000], LEVELS)
    assert not v["pass"] and sorted(v["levels_unread"]) == LEVELS            # nothing read is never a pass


def test_the_machine_guards_are_the_trainer_s_own_words():
    assert MEM.machine_stop(2, 5.0, 1.0) is None and MEM.machine_stop(0, 10.99, 1.0) is None
    assert MEM.machine_stop(3, 5.0, 1.0) == "RL-6: 83 C or more three readings in a row"
    assert MEM.machine_stop(0, 11.0, 1.0) == "RL-6: 11.00 GB allocated"
    assert MEM.machine_stop(0, 5.0, float("nan")) == "RL-6: a loss that is not a number"
    source = inspect.getsource(W.red_lines)                                 # the trainer's own words and thresholds, pinned
    assert "RL-6: 83 C or more three readings in a row" in source and "RL-6: a loss that is not a number" in source
    assert 'f"RL-6: {gb:.2f} GB allocated"' in source and "temp_run >= 3" in source and "gb >= 11.0" in source


def test_the_flat_flags_hold_the_recipe_s_peak_and_the_tail_is_a_fifth_of_it():
    assert lr_at(10001, MEM.FLAT[0], 1e-4, MEM.FLAT[1]) == pytest.approx(1e-4, rel=1e-6)
    assert lr_at(10390, MEM.FLAT[0], 1e-3, MEM.FLAT[1]) == pytest.approx(1e-3, rel=1e-6)
    assert 1.5e-5 < lr_at(10000, 375, 1e-4, 12500) < 2.5e-5                   # the checkpoint's own place on the tail


# ---- the one page ----------------------------------------------------------------------------------------------------


def result_of(before, after, passes=(3.2, 1.1), **more):
    res = {"step": 10390, "step0": 10000, "steps": 390, "taught": 1560, "seconds": 1500.0, "n_pages": 8,
           "pages": [{"i": 0, "lang": "python", "source": "fresh", "form": "plain", "hole": 120,
                      "before": before["per_page"][0]["tokens_right"],
                      "after": after["per_page"][0]["tokens_right"] if after else None}],
           "groups": {k: k for k in LEVELS}, "before": before, "after": after, "loss_by_pass": list(passes),
           "lr": {"adapters": [1e-4, 1e-4], "head": [1e-3, 1e-3]}, "stopped": None, "verdict": None}
    if after is not None:
        res["verdict"] = MEM.verdict(after["hard"], after["free"], LEVELS)
    return dict(res, **more)


def readings(hard_pct, tokens_right):
    return {"hard": hard_of(hard_pct), "free": [tokens_right, 1000],
            "per_page": [{"lang": "python", "source": "fresh", "form": "plain", "hole": 120, "tokens_right": float(tokens_right / 10)}]}


def test_the_page_shows_the_verdict_both_readings_the_loss_by_pass_and_no_clock():
    res = result_of(readings(10.0, 200), readings(97.0, 930))
    page = MEM.text_page(res)
    assert page == MEM.text_page(result_of(readings(10.0, 200), readings(97.0, 930)))
    for word in ("CHECK 2, MEMORISE", "VERDICT: PASS", *PASS_WORDS, "step 10390", "390 steps", "1560 lessons", "8 pages",
                 "97.0", "10.0", "93.0", "20.0", "3.2", "1.1", "level 28", "level 40", "no swapped level", "seed 20261209",
                 "1e-04", "1e-03", "BEFORE", "AFTER"):
        assert word in page, word
    assert re.search(r"\d\d:\d\d", page) is None                            # the page carries no clock of its own
    bad = result_of(readings(10.0, 200), readings(10.0, 200))
    assert "VERDICT: FAIL" in MEM.text_page(bad) and "level 28" in MEM.text_page(bad)


def test_a_stopped_check_says_so_and_gives_no_verdict():
    res = result_of(readings(10.0, 200), None, stopped="RL-6: 83 C or more three readings in a row")
    page = MEM.text_page(res)
    assert "VERDICT" not in page and "AFTER" not in page and "STOPPED: RL-6: 83 C" in page and "BEFORE" in page


# ---- the walk itself, on the fakes -----------------------------------------------------------------------------------


def memorised_run(monkeypatch, n=3, passes=2, right=False, temp=40, loss_value=1.5, learn=False):
    """The REAL `memorise` on fakes. `n` lessons come through a fake `take_lesson` (a page of 16 tokens, the hole the middle
    8, every hole token 30: what the fake readout gives when the body's codes are the teacher's). A fake `teach_one` writes
    down what it was asked and gives a loss that flows into one parameter. The readings are the REAL `memorise_read`
    on the fakes of `fake_trainer`. `right`: the body's own codes are the teacher's from the start. `learn`: they are wrong
    until the first lesson is taught."""
    run = fake_trainer(monkeypatch, own_wrong=not right)
    run.top, run.n_codes, run.mem, run.step = list(range(48)), 50, n, 10000
    run.stop, run.reason, run.temp_run, run.gb, run.last_loss = False, "", 0, 0.0, None
    state = {"wrong": not right}

    def logits(model, head, soft, way, ctx, hole, rows, j):
        events.append("probe")                    # one call of the readout during a reading: where in the walk a reading happens
        own = (j + 8) % 50 if state["wrong"] else j + 1
        out = torch.zeros(hole.shape[0], len(rows), 50)
        out[:, :, own] = 1.0
        return out

    monkeypatch.setattr(W.P1, "code_logits", logits)
    events, calls = [], {"steps": 0}
    page = np.arange(16) + 100
    page[4:12] = 30
    lessons = [SimpleNamespace(page=page.copy(), ctx=np.zeros(8, dtype=np.int64), span=(4, 12), from_buffer=False) for _ in range(n)]
    queue = [(ls, "python", "fresh", "plain", 28, (), 0.0, False, False, False, False) for ls in lessons]
    run.take_lesson = lambda: (events.append("take"), queue.pop(0))[1] if queue else None
    param = torch.nn.Parameter(torch.zeros(1))
    run.trainables = [param]

    def teach(lesson, k, swaps):
        events.append(("teach", id(lesson), k, tuple(swaps), torch.is_grad_enabled()))
        state["wrong"] = False if learn else state["wrong"]
        return param.sum() * 0.0 + loss_value

    run.teach_one = teach
    run.opt = SimpleNamespace(param_groups=[{"lr": 0.0}, {"lr": 0.0}],
                              step=lambda: calls.__setitem__("steps", calls["steps"] + 1), zero_grad=lambda set_to_none=True: None)
    run.a = SimpleNamespace(accum=4, warmup=1, lr=1e-4, new_lr=1e-3, horizon=10 ** 9)
    run.rec = SimpleNamespace(lesson=lambda *x, **kw: events.append("record"), taught=0)
    monkeypatch.setattr(W, "gpu_reading", lambda dev: (temp, 5.0))
    monkeypatch.setattr(W.TG, "teacher_codes", lambda model, frame: (None, None))
    monkeypatch.setattr(MEM, "PASSES", passes)
    run.mem_passes, run.mem_every = passes, 0          # the walk's own two switches, as `Run.__init__` reads them
    real_read, seen = run.memorise_read, []

    def read(pages):
        seen.append(len([e for e in events if e != "read" and not isinstance(e, str) and e[0] == "teach"]))
        events.append("read")
        return real_read(pages)

    run.memorise_read = read
    run.seen = seen
    return run, lessons, events, calls


def test_the_check_teaches_every_page_at_every_level_clean_and_reads_before_and_after(monkeypatch, tmp_path):
    run, lessons, events, calls = memorised_run(monkeypatch, n=3, passes=2)
    run.out = tmp_path
    run.top[39] = 40                                                       # at level 40 the true code IS the most common one: nothing hard there
    res = run.memorise()
    taught = [e for e in events if not isinstance(e, str) and e[0] == "teach"]
    assert len(taught) == 78 == res["taught"] and all(e[3] == () for e in taught)        # 3 pages x 13 levels x 2 passes, no swapped level
    assert [(e[1], e[2]) for e in taught] == [(id(lessons[i]), k) for i, k, _ in MEM.plan(3, LEVELS, passes=2, seed=MEM.SEED)]
    assert all(e[4] for e in taught)                                                     # a lesson keeps its gradient
    assert calls["steps"] == 19 == res["steps"] == run.step - 10000                      # 78 lessons, 4 a step
    assert res["lr"] == {"adapters": [pytest.approx(1e-4, rel=1e-6)] * 2, "head": [pytest.approx(1e-3, rel=1e-3)] * 2}
    assert run.opt.param_groups == [{"lr": pytest.approx(1e-4, rel=1e-6)}, {"lr": pytest.approx(1e-3, rel=1e-3)}]
    assert run.seen == [0, 78]                                                           # read before the first lesson and after the last
    assert [e for e in events if e == "read"] == ["read", "read"] and events.index("read") < next(
        i for i, e in enumerate(events) if not isinstance(e, str))
    assert res["before"]["hard"][28] == [0, 576] and res["after"]["hard"][39] == [0, 576]   # a wrong body: nothing right, before or after
    assert res["before"]["hard"][40] == [0, 0] and res["after"]["hard"][40] == [0, 0]     # easy units are left out of the hard count
    assert res["before"]["free"] == [0, 24] and res["after"]["free"] == [0, 24]
    assert res["loss_by_pass"] == [1.5, 1.5] and res["steps"] == 19 and res["n_pages"] == 3
    assert res["verdict"]["pass"] is False and res["verdict"]["levels_short"] == LEVELS[:-1], res["verdict"]
    assert res["verdict"]["levels_unread"] == [40] and res["stopped"] is None
    row = json.loads((tmp_path / "judge.jsonl").read_text().strip().splitlines()[-1])
    assert row["kind"] == "memorise" and row["verdict"]["pass"] is False and row["taught"] == 78
    text = Path(res["path"]).read_text()
    assert text.startswith("CHECK 2, MEMORISE") and "VERDICT: FAIL" in text
    assert torch.is_grad_enabled() and run.modes[-1] == "train"                          # the caller's setting is given back


def test_a_body_that_holds_the_pages_passes_on_the_written_numbers(monkeypatch, tmp_path):
    run, *_ = memorised_run(monkeypatch, n=3, passes=2, right=True)
    run.out = tmp_path
    res = run.memorise()
    assert res["after"]["hard"][28] == [576, 576] and res["after"]["free"] == [24, 24]
    assert res["verdict"]["pass"] and res["verdict"]["free_pct"] == 100.0
    assert "VERDICT: PASS" in Path(res["path"]).read_text()


def test_the_check_sees_learning_and_judges_the_after_numbers(monkeypatch, tmp_path):
    run, *_ = memorised_run(monkeypatch, n=3, passes=2, learn=True)
    run.out = tmp_path
    res = run.memorise()
    assert res["before"]["hard"][28] == [0, 576] and res["before"]["free"] == [0, 24]        # wrong at the checkpoint
    assert res["after"]["hard"][28] == [576, 576] and res["after"]["free"] == [24, 24]       # right after the lessons
    assert res["verdict"]["pass"] and res["pages"][0]["before"] == 0.0 and res["pages"][0]["after"] == 100.0


def test_a_hot_gpu_stops_the_check_and_no_verdict_is_given(monkeypatch, tmp_path):
    monkeypatch.setattr(W, "LOG_EVERY", 1)
    run, _, _, calls = memorised_run(monkeypatch, n=3, passes=2, temp=84)
    run.out = tmp_path
    res = run.memorise()
    assert res["stopped"] == "RL-6: 83 C or more three readings in a row" and res["verdict"] is None and res["after"] is None
    assert res["proof"] is None and res["first_pass"] is None                 # a stopped check proves nothing
    assert 0 < res["taught"] < 78 and calls["steps"] == 3 and run.stop
    assert "STOPPED: RL-6: 83 C" in Path(res["path"]).read_text()


def test_a_loss_that_is_not_a_number_stops_the_check_at_once(monkeypatch, tmp_path):
    run, _, _, calls = memorised_run(monkeypatch, n=3, passes=2, loss_value=float("nan"))
    run.out = tmp_path
    res = run.memorise()
    assert res["stopped"] == "RL-6: a loss that is not a number" and res["taught"] == 0 and calls["steps"] == 0


def test_a_feed_that_gives_no_lesson_stops_the_check_instead_of_waiting_for_ever(monkeypatch, tmp_path):
    run, *_ = memorised_run(monkeypatch, n=3, passes=2)
    run.out, run.mem = tmp_path, 3
    monkeypatch.setattr(MEM, "EMPTY_TRIES", 5)
    run.take_lesson = lambda: None
    res = run.memorise()
    assert res["stopped"] == "memorise: the feed gave no lesson" and res["taught"] == 0 and run.stop


def test_the_flag_memorise_reaches_the_run_and_a_missing_flag_means_off():
    assert 'self.mem = int(getattr(a, "memorise", 0))' in inspect.getsource(W.Run.__init__)
    source = inspect.getsource(W.Run.go)
    assert "elif self.mem:" in source and "self.memorise()" in source and "self.loop()" in source
    for bad in ("two", "-1"):
        with pytest.raises(SystemExit):
            W.main(["--out", "unused", "--memorise", bad])


# ---- the picture (the owner reads bars, not a table of numbers) --------------------------------------------------------

MEASURED_LOSS = [4.2249, 2.9648, 2.1652, 1.6156, 1.2596, 0.9423, 0.6827, 0.5329, 0.4172, 0.3462, 0.29, 0.2463, 0.2038, 0.1872, 0.1708]


def picture_row(short: bool = False) -> dict:
    """A row of kind memorise in the shape the walk saves. `short`: one level and the free writing under their bars."""
    levels = [str(k) for k in LEVELS]
    hard = lambda pct: {k: [round(2 * pct), 200] for k in levels}                  # two units a point
    row = {"kind": "memorise", "n_pages": 3, "step0": 10000, "step": 10039, "steps": 39, "taught": 156, "seconds": 12.5,
           "groups": {k: 1024 for k in levels}, "before": {"hard": hard(10.0), "free": [60, 600], "per_page": []},
           "after": {"hard": hard(98.0), "free": [540, 600], "per_page": []}, "stopped": None,
           "pages": [{"i": i, "lang": "python", "source": "synthetic", "form": "F3", "hole": 200, "before": 10.0, "after": 90.0}
                     for i in range(3)],
           "loss_by_pass": list(MEASURED_LOSS), "lr": {"adapters": [1e-4, 1e-4], "head": [1e-3, 1e-3]}}
    if short:
        row["after"]["hard"]["40"], row["after"]["free"], row["pages"][0]["after"] = [186, 200], [510, 600], 76.59
    row["verdict"] = MEM.verdict({int(k): v for k, v in row["after"]["hard"].items()}, row["after"]["free"], LEVELS)
    return row


def the_rule_says(series) -> str:
    """The plan's word for one loss series."""
    read = MEM.loss_reading(series)
    assert read is not None
    return read["reading"]


def test_the_loss_of_the_last_passes_is_read_by_the_plan_s_rule():
    falling = MEM.loss_reading(MEASURED_LOSS)
    assert falling["under"] == 36.3 and falling["reading"] == "still falling"   # the run of 9 December
    assert the_rule_says([1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.25, 0.22, 0.21, 0.200, 0.199, 0.198, 0.197, 0.196, 0.195]) == "floored"
    assert the_rule_says([1.0] * 9 + [0.30, 0.30, 0.30, 0.29, 0.2885, 0.287]) == "unclear"   # under 4 percent
    assert the_rule_says([1.0] * 9 + [0.2, 0.2, 0.2, 0.2, 0.21, 0.22]) == "rising"
    assert MEM.loss_reading([1.0, 0.5, 0.3]) is None and MEM.loss_reading([]) is None             # fewer than six passes: not read
    assert MEM.loss_reading([1.0, 0.5, 0.3, 0.2]) is None                                       # four are not six either
    assert the_rule_says([1.0] * 9 + [0.2, 0.2, 0.2, 0.19, 0.19, 0.19]) == "still falling"      # exactly 5 percent
    assert the_rule_says([1.0] * 9 + [0.2, 0.2, 0.2, 0.196, 0.196, 0.196]) == "floored"          # exactly 2 percent
    assert MEM.loss_reading([1.0, 0.5, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]) is None  # nothing to compare with


def test_the_picture_shows_every_level_and_every_page_before_and_after():
    row = picture_row()
    html = MEM.html_page(row)
    assert html.count('class="bar"') == 2 * (13 + 3) + 2                         # a level, a page, and the pages pooled
    assert html.count("<svg") == 1 and html.count("<polyline") == 1 and "VERDICT: PASS" in html
    assert "still falling" in html and "36.3 percent under" in html and "<script" not in html
    assert not re.search(r"\d\d:\d\d", html)                                      # no clock: two runs compare line by line
    assert html.count('class="mark"') == 2 * (13 + 3 + 1) and "left:95%" in html and "left:90%" in html   # the bar to reach, on every track
    assert 'style="width:10.00%' in html and 'style="width:98.00%' in html and 'style="width:90.00%' in html  # a bar is its number
    assert MEM.html_page(row) == html and MEM.html_page(json.loads(json.dumps(row))) == html      # the same row, the same page


def test_a_level_or_a_page_short_of_its_bar_is_drawn_red_and_a_full_one_is_not():
    assert MEM.html_page(picture_row()).count("#ef6a6a") == 1                   # the legend's swatch alone
    short = MEM.html_page(picture_row(short=True))
    assert "VERDICT: FAIL" in short and "93.0" in short and "76.59" in short and "85.0" in short
    assert 'style="width:93.00%' in short and 'style="width:76.59%' in short       # the bar is the number, not rounded up to the bar
    assert short.count("#ef6a6a") == 5                                             # the legend, the verdict's edge, the level's bar, the page's bar, the pooled bar


def test_the_text_page_and_the_picture_agree_on_the_verdict_and_the_loss_reading():
    row = picture_row(short=True)
    text, html = MEM.text_page(row), MEM.html_page(row)
    assert "VERDICT: FAIL" in text and "VERDICT: FAIL" in html
    assert "still falling" in text and "still falling" in html and "36.3 percent under" in text


def test_the_walk_writes_the_picture_beside_its_text_page(monkeypatch, tmp_path):
    run, *_ = memorised_run(monkeypatch, n=3, passes=2)
    run.out = tmp_path
    res = run.memorise()
    html = Path(str(res["path"])[:-4] + "_readable.html")
    assert html.exists() and "Check 2, memorise" in html.read_text() and res["html"] == str(html)


def test_the_picture_can_be_drawn_again_from_a_saved_row_without_the_gpu(tmp_path, capsys):
    judge = tmp_path / "judge.jsonl"
    judge.write_text(json.dumps({**picture_row(), "step": 10020}) + "\n" + json.dumps({"kind": "judge", "step": 1}) + "\n"
                     + json.dumps(picture_row()) + "\n")                                     # an older memorise row comes first
    out = tmp_path / "again.html"
    assert MEM.main([str(judge), str(out)]) == 0 and MEM.html_page(picture_row()) == out.read_text()
    assert "step 10039" in capsys.readouterr().out


# ---- the extension (the owner's word, 9 December at 22:55: prove it either way) ------------------------------------

THE_NINE = [5, 10, 15, 20, 25, 30, 35, 40, 45]


def readings_of(frees: list, lowest: list) -> list[dict]:
    """Nine readings on the way (after passes 5 to 45): every level at 99 but the lowest, at `lowest`; the free writing
    at `frees`, in tokens right of 100. Each carries the verdict by the numbers written first."""
    out = []
    for no, free, low in zip(THE_NINE, frees, lowest, strict=True):
        hard = {str(k): [round(2 * (low if k == 34 else 99.0)), 200] for k in LEVELS}
        row = {"pass": no, "hard": hard, "free": [round(6 * free), 600], "loss": 0.5}
        row["verdict"] = MEM.verdict({int(k): v for k, v in hard.items()}, row["free"], LEVELS)
        out.append(row)
    return out


def test_a_middle_reading_comes_only_when_asked_and_never_after_the_last_pass():
    assert MEM.midpoints(45, 5) == [5, 10, 15, 20, 25, 30, 35, 40]
    assert MEM.midpoints(45, 0) == [] and MEM.midpoints(15, 5) == [5, 10] and MEM.midpoints(5, 5) == []


def test_the_proof_is_works_when_a_reading_passes_and_names_that_pass():
    climb = readings_of([60, 70, 80, 85, 88, 90, 91, 92, 93], [40, 60, 80, 90, 94, 96, 97, 98, 99])
    assert MEM.first_pass(climb) == 30 and MEM.proof(climb, 45)["proof"] == "WORKS"


def test_the_proof_is_does_not_work_only_when_nothing_passes_and_the_free_reading_has_settled():
    settled = readings_of([60, 70, 80, 85, 87, 88, 88.5, 89.0, 89.0], [99] * 9)        # every level passes, the tokens never do
    assert MEM.first_pass(settled) is None
    assert MEM.proof(settled, 45) == {"proof": "DOES NOT WORK BY THIS RECIPE", "first_pass": None, "moves": [0.5, 0.0], "passes": 45}
    climbing = readings_of([60, 70, 80, 85, 87, 88, 89.0, 90.0, 91.0], [90] * 9)        # a level short, the tokens still climbing
    assert MEM.proof(climbing, 45)["proof"] == "NEITHER PROVEN" and MEM.proof(climbing, 45)["moves"] == [1.0, 1.0]
    assert MEM.proof(settled[:2], 45)["proof"] == "NOT READ" and MEM.proof([], 45)["proof"] == "NOT READ"


def test_the_text_page_shows_the_readings_on_the_way_and_the_proof():
    row = picture_row()
    row["passes"], row["readings"] = 45, readings_of([60, 70, 80, 85, 88, 90, 91, 92, 93], [40, 60, 80, 90, 94, 96, 97, 98, 99])
    row["proof"] = MEM.proof(row["readings"], 45)
    text = MEM.text_page(row)
    assert "after pass 30: 13 of 13 levels at 95; free 90.00 of 100; the pass's loss 0.5000 PASS" in text
    assert "after pass 25: 12 of 13 levels at 95" in text
    assert "PROOF: WORKS (the first reading that passes both numbers is after pass 30)." in text
    settled = readings_of([60, 70, 80, 85, 87, 88, 88.5, 89.0, 89.0], [99] * 9)
    row["readings"], row["proof"] = settled, MEM.proof(settled, 45)
    text = MEM.text_page(row)
    assert "after pass 45: 13 of 13 levels at 95; free 89.00 of 100; the pass's loss 0.5000." in text
    assert ("PROOF: DOES NOT WORK BY THIS RECIPE (no reading passes at pass 45; the free reading moved "
            "+0.50 and +0.00 over its last two steps).") in text
    climbing = readings_of([60, 70, 80, 85, 87, 88, 89.0, 90.0, 91.0], [90] * 9)
    row["readings"], row["proof"] = climbing, MEM.proof(climbing, 45)
    text = MEM.text_page(row)
    assert "after pass 45: 12 of 13 levels at 95; free 91.00 of 100" in text
    assert ("PROOF: NEITHER PROVEN (no reading passes at pass 45; the free reading moved "
            "+1.00 and +1.00 over its last two steps).") in text


def test_off_is_tonight_s_walk_step_for_step(monkeypatch, tmp_path):
    run, *_ = memorised_run(monkeypatch, n=3, passes=2)
    run.out = tmp_path
    res = run.memorise()
    assert res["passes"] == 2 and [r["pass"] for r in res["readings"]] == [0, 2] and res["first_pass"] is None
    assert res["steps"] == 19 and res["proof"]["proof"] == "NOT READ"                 # nothing passed, and too little to call settled


def test_the_two_switches_are_pinned_where_the_walk_reads_them():
    source = inspect.getsource(W.Run.__init__)
    assert 'self.mem_passes = int(getattr(a, "memorise_passes", MEM.PASSES))' in source
    assert 'self.mem_every = int(getattr(a, "memorise_every", 0))' in source
    main_source = inspect.getsource(W.main)
    assert '"--memorise-passes", type=int, default=MEM.PASSES' in main_source and '"--memorise-every", type=int, default=0' in main_source


def test_a_middle_reading_is_taken_after_that_pass_s_last_lesson_and_a_line_is_printed_a_pass(monkeypatch, tmp_path, capsys):
    run, _, events, _ = memorised_run(monkeypatch, n=3, passes=4, learn=True)
    run.out, run.mem_passes, run.mem_every = tmp_path, 4, 2
    res = run.memorise()
    taught_at = [i for i, e in enumerate(events) if not isinstance(e, str) and e[0] == "teach"]
    on_the_way = [i for i, e in enumerate(events) if e == "probe" and taught_at[0] < i < taught_at[-1]]
    assert [r["pass"] for r in res["readings"]] == [0, 2, 4] and res["passes"] == 4 and res["steps"] == 39
    assert on_the_way and taught_at[77] < min(on_the_way) and max(on_the_way) < taught_at[80]
    # after pass 2's last lesson (the 78th), at the first whole step after it (39 lessons a pass is not whole steps of 4)
    assert res["first_pass"] == 2 and res["proof"]["proof"] == "WORKS"
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("[memorise] pass ")]
    assert len(lines) == 4 and lines[0].startswith("[memorise] pass 1/4: loss 1.5000") and "read:" in lines[1] and "read:" not in lines[0]


def test_the_pass_count_comes_from_the_switch_not_from_the_module_s_constant(monkeypatch, tmp_path, capsys):
    run, *_ = memorised_run(monkeypatch, n=3, passes=4)                                      # the module says 4
    run.out, run.mem_passes = tmp_path, 3                                                    # the switch says 3
    res = run.memorise()
    assert res["passes"] == 3 and res["steps"] == 29 and [r["pass"] for r in res["readings"]] == [0, 3]
    assert res["loss_by_pass"] == [1.5, 1.5, 1.5] and len([ln for ln in capsys.readouterr().out.splitlines()
                                                        if ln.startswith("[memorise] pass ")]) == 3
