"""Check 1, THE MAP (the flag --map N): the tests, each named for the fault it forbids.

The rule's numbers were written before any was seen (docs/design/WRITER_RECIPE_PLAN_2026-12-09.md, 10.4):
NEAR 5 points (its own errors read like random ones), LOST 5 points (a level whose own codes alone cost
so much is a killer), LIE 15 points (its confidence lies there).
"""
from __future__ import annotations

import inspect
import json
import re
from pathlib import Path

import numpy as np
import pytest
import torch
from test_show_sample import fake_trainer, judged

from scripts.writer_exp import map_test as MT
from scripts.writer_exp import writer_train as W

LEVELS = list(range(28, 41))
PICKED = (0, 2, 4, 6, 8, 10)                  # every second of the twelve fake pages


def codes_of(*values, n=1000):
    return [torch.full((1, n), v, dtype=torch.long) for v in values]


def gen_of(seed=7):
    return torch.Generator().manual_seed(seed)


# ---- random codes below the taught level -----------------------------------------------------------------------------


def test_corrupt_at_zero_changes_nothing_value_for_value():
    codes = codes_of(1, 2, 3, 4)
    out = MT.corrupt(codes, 4, 0.0, gen_of(), 50)
    assert all(torch.equal(o, c) for o, c in zip(out, codes))


def test_corrupt_touches_only_the_levels_below_and_leaves_the_taught_one_alone():
    codes = codes_of(1, 2, 3, 4, 5)
    out = MT.corrupt(codes, 3, 1.0, gen_of(), 50)
    assert all(float((o == v).float().mean()) < 0.05 for o, v in zip(out[:3], (1, 2, 3)))   # below: replaced
    assert torch.equal(out[3], codes[3]) and torch.equal(out[4], codes[4])                   # the taught level and above: untouched
    assert all(c is not o for c, o in zip(codes, out)) and int(codes[0].max()) == 1          # a copy; the original whole
    assert all(int(o.min()) >= 0 and int(o.max()) < 50 for o in out)                         # codes stay inside the codebook


def test_corrupt_replaces_the_share_asked_and_the_same_seed_draws_the_same():
    out = MT.corrupt(codes_of(2, n=200_000), 1, 0.5, gen_of(3), 50)[0]
    assert 0.48 <= float((out != 2).float().mean()) <= 0.50        # half replaced, less the one in fifty that lands on the old code
    assert int(out.min()) == 0 and int(out.max()) == 49            # every code of the codebook can be drawn
    again = MT.corrupt(codes_of(2, n=200_000), 1, 0.5, gen_of(3), 50)[0]
    other = MT.corrupt(codes_of(2, n=200_000), 1, 0.5, gen_of(4), 50)[0]
    assert torch.equal(again, out) and not torch.equal(other, out)


# ---- what one level scored ------------------------------------------------------------------------------------------


def test_hits_counts_every_unit_once_and_the_hard_units_apart():
    pred = torch.tensor([[7, 7, 7, 3]])
    tgt = torch.tensor([[7, 7, 5, 3]])
    conf = torch.tensor([[0.9, 0.6, 0.2, 0.8]])
    h = MT.hits(pred, tgt, conf, top=7)
    assert (h["right"], h["units"], h["hard_right"], h["hard_units"]) == (3, 4, 1, 2)
    assert h["hard_conf"] == pytest.approx(1.0)                 # the confidence of its answer on the two hard units: 0.2 + 0.8
    both = MT.merge([h, h])
    assert (both["hard_units"], both["hard_right"], both["units"]) == (4, 2, 8) and MT.pct(both["hard_right"], both["hard_units"]) == 50.0
    assert MT.pct(1, 1) == 100.0 and MT.pct(0, 0) == 0.0          # one of one is all of it; none of none is nothing, never a crash


def test_the_table_weighs_a_bin_by_its_units_never_by_its_batch():
    rows = MT.table([0.9, 0.9, 0.9, 0.1, 0.1], [True, True, False, False, False])
    high, low = rows[-1], rows[0]
    assert (high["units"], high["acc"]) == (3, 66.67) and (low["units"], low["acc"]) == (2, 0.0)
    assert MT.gap(rows) == pytest.approx(18.0)        # (3 x 23.33 + 2 x 10) / 5: per unit, not the mean of two bins (16.67)
    assert MT.gap(MT.table([], [])) == 0.0


def test_a_probability_of_one_is_in_the_last_bin_not_outside_every_bin():
    rows = MT.table([1.0, 0.0], [True, False])
    assert rows[-1]["units"] == 1 and rows[0]["units"] == 1


# ---- the readings, by the rules written before the numbers -----------------------------------------------------------


def rule_writing(own=None, rand=None, own_from=None, gaps=None):
    """The inputs of the rule with every number under the test's hand: `own` and `rand` the hard units right
    (percent) a level, `own_from` tokens right with its own codes from level j upward, `gaps` the confidence gap."""
    own = own or {k: 50.0 for k in LEVELS}
    rand = rand or {k: 50.0 for k in LEVELS}
    own_from = own_from or {k: 21.0 for k in LEVELS}
    gaps = gaps or {k: 0.0 for k in LEVELS}
    teacher = {k: 50.0 for k in LEVELS}
    reading = {k: 40.0 + 5 * (k - 28) for k in LEVELS}
    return MT.verdicts(teacher, rand, own, reading, dict(reading), own_from, 99.22, gaps, LEVELS)


def test_own_like_random_needs_nine_levels_within_five_points():
    v = rule_writing(own={k: 46.5 for k in LEVELS})                       # 3.5 under "all random" everywhere
    assert v["own_like_random"] and v["levels_near_random"] == 12 and not v["own_worse_than_random"]
    v = rule_writing(own={k: (44.0 if k < 33 else 47.0) for k in LEVELS})  # four levels above 28 are 6 under
    assert not v["own_like_random"] and v["levels_near_random"] == 8
    assert v["own_worse_than_random"] and v["levels_worse_than_random"] == 4
    v = rule_writing(own={k: (44.0 if k < 32 else 47.0) for k in LEVELS})  # three levels 6 under: still near, by the rule
    assert v["own_like_random"] and not v["own_worse_than_random"] and v["levels_worse_than_random"] == 3


def test_exactly_five_points_is_near_and_exactly_five_lost_is_a_killer():
    v = rule_writing(own={k: 45.0 for k in LEVELS})                       # exactly 5 under: near, never worse
    assert v["own_like_random"] and not v["own_worse_than_random"]
    own_from = {k: 94.0 for k in LEVELS}                                  # only level 40 costs anything
    own_from[40] = 94.0                                                  # level 40 alone costs 5.22: 99.22 - 94.0
    assert rule_writing(own_from=own_from)["killers"] == [40]
    own_from[40] = 94.22                                                 # level 40 alone costs exactly 5: a killer
    assert rule_writing(own_from=own_from)["killers"] == [40]
    own_from[40] = 94.3                                                  # 4.92: not a killer
    assert rule_writing(own_from=own_from)["killers"] == []


def test_confidence_lies_at_the_first_level_fifteen_points_out_and_nowhere_otherwise():
    gaps = {k: 0.0 for k in LEVELS}
    gaps[33] = 15.0
    assert rule_writing(gaps=gaps)["confidence_lies_at"] == 33
    gaps[33] = 14.99
    gaps[34] = 20.0
    assert rule_writing(gaps=gaps)["confidence_lies_at"] == 34
    assert rule_writing()["confidence_lies_at"] is None


def test_the_writing_dies_at_the_first_level_that_loses_five_points_of_the_teachers_reading():
    reading = {k: 40.0 + 5 * (k - 28) for k in LEVELS}
    run = dict(reading)
    run[34] = reading[34] - 5.0                                          # exactly 5 lost at 34: it dies there
    assert MT.verdicts(reading, reading, reading, reading, run, reading, 99.22, {k: 0.0 for k in LEVELS}, LEVELS)["dies_at"] == 34
    run[34] = reading[34] - 4.99
    assert MT.verdicts(reading, reading, reading, reading, run, reading, 99.22, {k: 0.0 for k in LEVELS}, LEVELS)["dies_at"] is None


# ---- the one page ----------------------------------------------------------------------------------------------------


def rows_of():
    return {k: {"teacher": 10.0, "rand_0.25": 9.0, "rand_0.5": 8.0, "rand_1.0": 7.0, "own": 6.0, "gap_teacher": 3.0,
                "gap_own": 12.0, "first_wrong": 1, "teacher_read": 38.0 + k, "own_run": 21.0, "own_from": 20.0,
                "alone": 1.0} for k in LEVELS}


def test_the_page_shows_every_level_with_its_groups_the_rules_and_the_bar_and_carries_no_clock():
    v = rule_writing()
    page = MT.text_page(10000, LEVELS, {k: k * 10 for k in LEVELS}, rows_of(), {"never": 6}, v,
                        {"raw": 15.8, "codes": 21.3, "pages": 6, "langs": {"python": 12.5, "c": 14.0, "rust": 20.8}})
    assert page == MT.text_page(10000, LEVELS, {k: k * 10 for k in LEVELS}, rows_of(), {"never": 6}, v,
                                {"raw": 15.8, "codes": 21.3, "pages": 6, "langs": {"python": 12.5, "c": 14.0, "rust": 20.8}})
    assert "step 10000" in page and "280" in page and "400" in page and "level 28" in page and "level 40" in page
    for word in ("NEAR", "LOST", "LIE", "raw body", "15.8", "21.3", "killers", "confidence lies", "void"):
        assert word in page
    assert re.search(r"\d\d:\d\d", page) is None                           # the page carries no clock of its own


def test_the_file_names_its_step_and_time_and_never_rewrites_an_earlier_one(tmp_path, monkeypatch):
    monkeypatch.setattr(MT.time, "strftime", lambda fmt: "235959")
    a = MT.write(tmp_path, 10000, "one")
    b = MT.write(tmp_path, 10000, "two")
    assert a.name == "map_step_10000_235959.txt" and b.name == "map_step_10000_235959_2.txt"
    assert a.read_text() == "one" and b.read_text() == "two"


# ---- the raw body alone on the judge's own holes ---------------------------------------------------------------------


def test_the_bar_is_the_raw_body_on_the_judges_own_holes():
    pages = np.array([[10 + t for t in range(16)], [20 + t for t in range(16)]])
    ctxs = np.array([[1, 1, 1, 1, 1, 1, 1, 1], [2, 2, 2, 2, 2, 2, 2, 2]], dtype=np.int64)
    calls = []

    def raw(ctx, n):
        calls.append((list(ctx), n))
        return list(range(14, 22))                                      # page 0's truth (its hole is tokens 14 to 21): right there, wrong on page 1

    out = MT.bar(raw, ctxs, pages, (4, 12), ["python", "c"])
    assert calls == [(ctxs[0].tolist(), 8), (ctxs[1].tolist(), 8)]
    assert out["raw"] == pytest.approx(50.0) and [p["raw"] for p in out["pages"]] == [100.0, 0.0]
    assert out["langs"] == {"python": 100.0, "c": 0.0}


def test_the_raw_body_block_zeroes_every_lora_scale_and_puts_them_back_even_on_an_error():
    from src import lora as L
    layers = [L.LoRALinear(torch.nn.Linear(4, 4), 2, 2.0), L.LoRALinear(torch.nn.Linear(4, 4), 2, 4.0)]
    before = [m.scale for m in layers]
    assert before == [1.0, 2.0]                                         # a scale is alpha over r: 2 over 2, then 4 over 2
    with MT.raw_body(layers):
        assert [m.scale for m in layers] == [0.0, 0.0]
    assert [m.scale for m in layers] == before
    with pytest.raises(RuntimeError), MT.raw_body(layers):
        raise RuntimeError("stop")
    assert [m.scale for m in layers] == before


# ---- the walk itself, on the fakes ----------------------------------------------------------------------------------


def reads(code, i):
    """Tokens right (percent) in fake page i's hole when the readout shows (code mod 50) + 10 on every unit."""
    if i == 2:
        return 0.0                                               # page 2's hole is all padding
    return 100.0 * sum(1 for t in range(4, 12) if (7 * i + t) % 61 == code % 50) / 8


def mapped_run(monkeypatch, broken=False):
    """The REAL `map_pass` on fakes. A page is 16 tokens and the hole the middle 8. The latent at a level is the code
    of the level just below, alone. The body is right at a level when that level carries the teacher's code there
    (k at level k), and writes k + 7 modulo 50 otherwise, or always when `broken`."""
    seen = []
    run = fake_trainer(monkeypatch)
    run.top, run.n_codes, run.map = list(range(48)), 50, 6             # the most common code at level k is k - 1: never the teacher's
    monkeypatch.setattr(W.P1, "cum_latent", lambda vq, codes, k: codes[k - 1].float()[..., None])

    def logits(model, head, soft, way, ctx, hole, rows, j):
        seen.append(torch.is_grad_enabled())
        ref = torch.cat([hole, hole], 1)                                    # a unit a token of the hole, twice over
        right = (ref == float(j)) & (not broken)                             # the level just below carries j, the teacher's code
        own = torch.where(right, torch.full_like(ref, j + 1, dtype=torch.long), torch.full_like(ref, (j + 8) % 50, dtype=torch.long))
        return torch.zeros(hole.shape[0], len(rows), 50).scatter_(2, own[..., None], 1.0)

    monkeypatch.setattr(W.P1, "code_logits", logits)
    run.raw_fill = lambda ctx, n: list(run.judge_pages[0][4:12])        # the raw body alone writes page 0's hole: right on page 0 only
    run.seen = seen
    return run


def test_the_map_walk_reads_the_teacher_random_and_own_codes_on_the_free_writing_pages(monkeypatch, tmp_path):
    run = mapped_run(monkeypatch)
    run.out, run.step = tmp_path, 10000
    out = run.map_pass({"hard_pct": [None] * 48, "free": {"own_tokens_right": 0.0}})
    rows = out["rows"]
    assert out["pages"] == 6 and not out["void"] and out["groups"] == {k: k for k in LEVELS}
    assert [rows[k]["teacher"] for k in LEVELS] == [100.0] * 13          # the teacher's codes below: every hard unit right
    assert [rows[k]["own"] for k in LEVELS] == [100.0] * 13              # its own codes are the teacher's here: the walk is right too
    shown = {k: (rows[k]["rand_0.25"], rows[k]["rand_0.5"], rows[k]["rand_1.0"]) for k in LEVELS}
    assert all(rows[k]["rand_1.0"] <= 10.0 for k in LEVELS), shown               # all random below: nothing right but chance (2 expected)
    assert all(30.0 <= rows[k]["rand_0.5"] <= 70.0 for k in LEVELS), shown       # half random: about half right (51 expected)
    assert all(55.0 <= rows[k]["rand_0.25"] <= 90.0 for k in LEVELS), shown      # a fourth random: about three quarters right (75 expected)
    assert out["first_wrong"] == {"never": 6}
    teacher = {k: round(float(np.mean([reads(k, i) for i in PICKED])), 2) for k in LEVELS}
    assert {k: rows[k]["teacher_read"] for k in LEVELS} == teacher
    assert {k: rows[k]["own_run"] for k in LEVELS} == teacher              # a right walk reads like the teacher's at every level
    assert {k: rows[k]["own_from"] for k in LEVELS} == {k: teacher[40] for k in LEVELS}
    pages = run.judge_pages
    raw = [round(100.0 * float((pages[i][4:12] == pages[0][4:12]).mean()), 2) for i in PICKED]   # what writing page 0's hole scores, page by page
    assert [p["raw"] for p in out["bar"]["per_page"]] == raw and out["bar"]["raw"] == round(float(np.mean(raw)), 2)
    assert [p["judge_page"] for p in out["bar"]["per_page"]] == list(PICKED)        # the free writing's pages: every second one
    assert [p["lang"] for p in out["bar"]["per_page"]] == ["python", "python", "c", "c", "rust", "rust"]
    pair = lambda a, b: round((a + b) / 2, 2)
    assert out["bar"]["langs"] == {"python": pair(raw[0], raw[1]), "c": pair(raw[2], raw[3]), "rust": pair(raw[4], raw[5])}
    assert out["bar"]["codes"] == teacher[40] and [rows[k]["first_wrong"] for k in LEVELS] == [0] * 13
    assert out["verdicts"]["killers"] == [] and out["verdicts"]["dies_at"] is None
    assert rows[28]["gap_teacher"] == pytest.approx(94.74, abs=0.01) and out["verdicts"]["confidence_lies_at"] == 28   # a one-hot logit of 1 among 50 classes: 5 percent sure of codes it gets all right
    assert "CHECK 1, THE MAP" in Path(out["path"]).read_text()
    assert Path(out["html"]).parent == Path(out["path"]).parent                    # the picture lies beside the page
    assert "Check 1, the map. Step 10000." in Path(out["html"]).read_text(encoding="utf-8")


def test_a_body_wrong_from_its_first_level_is_ledgered_there_and_reads_its_own_codes_at_every_level(monkeypatch, tmp_path):
    run = mapped_run(monkeypatch, broken=True)
    run.out, run.step = tmp_path, 10000
    out = run.map_pass({"hard_pct": [None] * 48, "free": {"own_tokens_right": 2.08}})
    rows = out["rows"]
    assert out["first_wrong"] == {28: 6} and rows[28]["first_wrong"] == 6     # every page leaves the teacher at the first level
    assert [rows[k]["own"] for k in LEVELS] == [0.0] * 13
    assert out["verdicts"]["own_like_random"] and not out["verdicts"]["own_worse_than_random"]   # 0 against all-random: near, by the rule
    own = {k: round(float(np.mean([reads((k + 7) % 50, i) for i in PICKED])), 2) for k in LEVELS}
    assert {k: rows[k]["own_run"] for k in LEVELS} == own
    assert {k: rows[k]["own_from"] for k in LEVELS} == {k: own[40] for k in LEVELS}
    assert rows[29]["gap_own"] == pytest.approx(5.26, abs=0.01) and out["verdicts"]["confidence_lies_at"] is None   # 5 percent sure of every wrong code: under-confident, not a lie


def test_the_map_is_void_when_its_reading_disagrees_with_the_judges_row(monkeypatch, tmp_path):
    run = mapped_run(monkeypatch)
    run.out, run.step = tmp_path, 10000
    row = [None] * 48
    row[27] = 98.0                                                        # the judge said 98.0 at level 28; the map reads 100
    out = run.map_pass({"hard_pct": row, "free": {"own_tokens_right": 0.0}})
    assert out["void"] and out["harness"]["teacher_diff"] == {28: 2.0} and out["harness"]["free_diff"] == 0.0
    assert Path(out["path"]).read_text().startswith("VOID")
    out = run.map_pass({"hard_pct": [None] * 48, "free": {"own_tokens_right": 9.0}})   # the free writing said 9.0; the walk reads 0
    assert out["void"] and out["harness"]["free_diff"] == 9.0


def test_the_map_walk_keeps_no_gradient_and_gives_the_callers_setting_back(monkeypatch, tmp_path):
    run = mapped_run(monkeypatch)
    run.out, run.step = tmp_path, 10000
    run.map_pass({"hard_pct": [None] * 48, "free": {"own_tokens_right": 0.0}})
    assert run.seen and set(run.seen) == {False} and torch.is_grad_enabled() and run.modes[-1] == "train"


def test_the_flag_map_reaches_the_run_and_a_missing_flag_means_off():
    assert 'self.map = int(getattr(a, "map", 0))' in inspect.getsource(W.Run.__init__)
    assert 'res["map"] = self.map_pass(res)' in inspect.getsource(W.Run.judge)
    source = inspect.getsource(W.Run)
    assert "self.raw_fill = self.fill_raw" in source and "with MT.raw_body(self.loras)" in source
    assert "manual_seed(MT.SEED)" in inspect.getsource(W.Run.map_pass)     # one seed: the same random codes at every check


def test_the_raw_bar_zeroes_the_lora_scales_while_the_raw_body_writes(monkeypatch):
    from src import lora as L
    from scripts.writer_exp import g3_stock_baseline as G3
    run = fake_trainer(monkeypatch)
    run.loras = [L.LoRALinear(torch.nn.Linear(4, 4), 2, 2.0)]
    seen = []

    def greedy(base, ctx, n):
        seen.append((run.loras[0].scale, tuple(int(x) for x in ctx[0]), n))
        return [1, 2], 0.0, 0.0

    monkeypatch.setattr(G3, "greedy_hole", greedy)
    assert run.fill_raw(np.array([5, 6, 7]), 2) == [1, 2]
    assert seen == [(0.0, (5, 6, 7), 2)] and run.loras[0].scale == 1.0    # zero while it writes, back to alpha over r after


def test_off_adds_nothing_and_on_adds_the_map_block_without_moving_a_reading(monkeypatch, tmp_path, capsys):
    run = mapped_run(monkeypatch)
    run.show, run.map = 0, 0
    (tmp_path / "off").mkdir()
    off = judged(run, tmp_path / "off")
    assert "map" not in off and not (tmp_path / "off" / "examples").exists() and "--map" not in capsys.readouterr().out
    run.map = 6
    (tmp_path / "on").mkdir()
    on = judged(run, tmp_path / "on")
    assert on["map"]["pages"] == 6 and "the flag --map read 6 pages" in capsys.readouterr().out
    still = lambda row: {k: v for k, v in row.items() if k not in ("map", "seconds", "at")}
    assert still(on) == still(off)


def test_map_the_argument_parses_and_a_negative_is_refused(monkeypatch, tmp_path):
    seen = []

    class Stub:
        def __init__(self, a):
            seen.append(a)

        def go(self):
            return 0

    monkeypatch.setattr(W, "Run", Stub)
    assert W.main(["--out", str(tmp_path), "--no-mlflow", "--map", "24"]) == 0 and seen[-1].map == 24
    W.main(["--out", str(tmp_path), "--no-mlflow"])
    assert seen[-1].map == 0
    with pytest.raises(SystemExit):
        W.main(["--out", str(tmp_path), "--map", "-1"])
    with pytest.raises(SystemExit):
        W.main(["--out", str(tmp_path), "--map", "two"])


# ---- the picture of the map -----------------------------------------------------------------------------------------


BAR = {"raw": 15.8, "codes": 21.3, "pages": 6, "langs": {"python": 12.5, "c": 14.0, "rust": 20.8}}
GROUPS = {k: k * 10 for k in LEVELS}


def verdicts_of():
    rows = rows_of()
    return MT.verdicts({k: 50.0 for k in LEVELS}, {k: 7.0 for k in LEVELS}, {k: 6.0 for k in LEVELS},
                       {k: rows[k]["teacher_read"] for k in LEVELS}, {k: rows[k]["own_run"] for k in LEVELS},
                       {k: rows[k]["own_from"] for k in LEVELS}, 99.22, {k: rows[k]["gap_own"] for k in LEVELS}, LEVELS)


def saved_row():
    """A judge row's map block as JSON gives it back: every level number a string."""
    m = {"levels": LEVELS, "groups": GROUPS, "rows": rows_of(), "verdicts": verdicts_of(), "bar": BAR, "pages": 6}
    return json.loads(json.dumps({"step": 10000, "map": m}))


def test_the_picture_has_a_level_a_block_five_bars_three_curves_and_no_clock():
    page = MT.html_page(10000, LEVELS, GROUPS, rows_of(), verdicts_of(), BAR)
    assert page.count("<h3>level ") == 13                                  # a block a level
    assert page.count('class="bar"') == 5 * 13 + 13 + 2 + 3                 # five bars a level, one "alone" a level, the bar and its languages
    assert page.count("<polyline") == 3                                    # the teacher's reading, its own from 28, its own from each level
    for word in ("level 40", "400", "the raw body alone", "15.8", "21.3", "Where the writing dies:</b> level 28.", "none"):
        assert word in page, word
    assert "<script" not in page and re.search(r"\d\d:\d\d", page) is None  # nothing runs, nothing ticks
    assert MT.html_page(10000, LEVELS, GROUPS, rows_of(), verdicts_of(), BAR) == page
    v = verdicts_of()                        # the last level is a killer in this fixture (own_from is a flat 20, the teacher's 99.22)
    assert v["killers"] == [40] and "or more:</b> 40." in page
    assert 'background:#ef6a6a"></div><div class="val">79.22</div>' in page
    v = dict(v, killers=[], alone={k: 1.0 for k in LEVELS})
    quiet = MT.html_page(10000, LEVELS, GROUPS, rows_of(), v, BAR)
    assert "or more:</b> none." in quiet and "#ef6a6a" not in quiet


def test_a_bar_is_as_long_as_its_number_and_a_zero_shows_a_hairline():
    page = MT.html_page(10000, LEVELS, GROUPS, rows_of(), verdicts_of(), BAR)
    assert 'width:15.80%;background:#6ea8fe"></div><div class="val">15.8</div>' in page     # the raw body alone
    assert 'width:21.30%;background:#ff9f43"></div><div class="val">21.3</div>' in page     # through codes
    rows = rows_of()
    rows[28]["teacher"] = 0.0
    assert 'width:0.40%;background:#6ea8fe"></div><div class="val">0</div>' in MT.html_page(10000, LEVELS, GROUPS, rows, verdicts_of(), BAR)


def test_a_saved_row_draws_the_same_picture_as_the_live_one():
    assert MT.html_from_row(saved_row()) == MT.html_page(10000, LEVELS, GROUPS, rows_of(), verdicts_of(), BAR)


def test_the_command_draws_the_last_row(tmp_path):
    log, out = tmp_path / "judge.jsonl", tmp_path / "map.html"
    log.write_text(json.dumps({"step": 9000, "map": {}}) + "\n" + json.dumps(saved_row()) + "\n")
    assert MT.main([str(log), str(out)]) == 0 and "Step 10000" in out.read_text(encoding="utf-8")
