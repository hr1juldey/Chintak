"""The sketch test and its ladder (plan: docs/design/FIRST_TESTS_ROAD2_ROAD3_PLAN_2026-12-11.md, tests 21, 21b, 23).

Three kinds of code, three kinds of test. A, rebuilt exactly: the walk is the judge's own free-writing walk, so the
real method and the rebuilt one must make the same calls on the same fake. B, the same logic under new names: the
damage is `map_test.corrupt` kept to the hole's units, and both run on the same seed must draw the same codes. C, new:
numbers worked by hand. Central processor only, no card.

What the suite does NOT see (measured by the break-tests, written here after the run): see the module's docstring.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_show_sample import fake_trainer, judged

from scripts.writer_exp import map_test as MT
from scripts.writer_exp import sketch_test as SK
from scripts.writer_exp import writer_train as W

DEPTH = 5                                   # the sketch is the taught band's first five levels (28 to 32)


def hand():
    """Two pages of a toy codebook (three levels of 3, 4 and 5 codes): the teacher's codes, a draft's, and the hole's
    units a level."""
    given = [torch.full((2, n), 10 * (k + 1)) for k, n in enumerate((3, 4, 5))]
    per = [torch.tensor([[1, 2, 3], [4, 5, 6]]), torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]]),
           torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]])]
    units = {1: np.array([1]), 2: np.array([1, 2]), 3: np.array([2, 3, 4])}
    return given, per, units


# ---------------------------------------------------------------- kind C: the draft's codes under the writer's hand
def test_with_draft_lays_the_drafts_codes_in_the_hole_and_nothing_else():
    given, per, units = hand()
    out = SK.with_draft(given, per, units, hi=2)
    assert out[0].tolist() == [[10, 2, 10], [10, 5, 10]]
    assert out[1].tolist() == [[20, 2, 3, 20], [20, 6, 7, 20]]
    assert out[2].tolist() == given[2].tolist()                      # above the sketch the draft is not laid
    assert given[0][0, 1] == 10 and given[1][1, 2] == 20              # the truth is not written in


def test_with_draft_can_lay_the_draft_on_the_upper_sketch_levels_only():
    given, per, units = hand()
    out = SK.with_draft(given, per, units, hi=3, lo=2)
    assert out[0].tolist() == given[0].tolist()                      # level 1 keeps the truth
    assert out[2][:, [2, 3, 4]].tolist() == [[3, 4, 5], [8, 9, 10]]
    assert out[2][0, 0] == 30                                         # and the units beside the hole keep the truth too


def test_damaged_at_rate_zero_is_the_original_and_never_writes_into_the_truth():
    given, _, units = hand()
    before = [g.clone() for g in given]
    same = SK.damaged(given, units, 1, 2, 0.0, torch.Generator().manual_seed(0), 4)
    assert [o.tolist() for o in same] == [b.tolist() for b in before]
    out = SK.damaged(given, units, 1, 2, 1.0, torch.Generator().manual_seed(0), 4)
    assert [g.tolist() for g in given] == [b.tolist() for b in before]  # the truth still holds its own codes
    assert out[0][:, 1].tolist() != [10, 10] and out[0][0, 0] == 10 and out[0][0, 2] == 10
    assert all(int(x) < 4 for x in out[1][:, [1, 2]].flatten().tolist()) and out[1][0, 0] == 20
    assert out[2].tolist() == given[2].tolist()                       # above the levels asked for: untouched


def test_damaged_is_map_tests_corrupt_on_the_same_seed_code_for_code():
    torch.manual_seed(3)
    given = [torch.randint(0, 10, (2, n)) for n in (3, 4, 5)]
    every = {k: np.arange(n) for k, n in enumerate((3, 4, 5), start=1)}
    mine = SK.damaged(given, every, 1, 3, 0.5, torch.Generator().manual_seed(7), 10)
    old = MT.corrupt(given, 3, 0.5, torch.Generator().manual_seed(7), 10)
    assert [m.tolist() for m in mine] == [o.tolist() for o in old]


def test_damaged_repeats_its_draw_on_the_same_seed_and_moves_on_another():
    given, _, units = hand()
    a = SK.damaged(given, units, 1, 3, 0.6, torch.Generator().manual_seed(11), 50)
    b = SK.damaged(given, units, 1, 3, 0.6, torch.Generator().manual_seed(11), 50)
    c = SK.damaged(given, units, 1, 3, 0.6, torch.Generator().manual_seed(12), 50)
    assert [x.tolist() for x in a] == [x.tolist() for x in b]
    assert [x.tolist() for x in a] != [x.tolist() for x in c]


def test_agrees_counts_the_codes_that_match_and_the_units_they_were_counted_over():
    _, per, units = hand()
    other = [torch.tensor([[1, 9, 3], [4, 9, 9]]), torch.tensor([[1, 2, 9, 9], [9, 6, 7, 8]])]
    got = SK.agrees(per, other, units, (1, 2))
    assert got == {1: [0, 2], 2: [3, 4]}                               # level 2: page 0 one of two, page 1 two of two


def test_hole_units_asks_the_codebook_for_the_holes_rows_a_level():
    asked = []

    def rows(level, frame, span):
        asked.append((level, frame, span.a, span.b))
        return [min(span.a + level - 1, span.b - 1)], list(range(span.b - span.a))

    got = SK.hole_units([3, 4, 5, 6], 16, W.DT.Span(4, 12), 3, rows)
    assert asked == [(3, 16, 4, 12), (4, 16, 4, 12), (5, 16, 4, 12)]  # the level's size, a level at a time, to kmax
    assert [got[k].tolist() for k in (1, 2, 3)] == [[6], [7], [8]] and 4 not in got


def test_a_page_with_a_new_hole_keeps_its_other_tokens_and_takes_the_new_ones():
    page = np.array([7, 8, 9, 9, 9, 9, 9, 9, 9, 9, 5, 6])
    got = SK.page_with(page, np.array([1, 2, 3, 4, 4, 3, 2, 1]), W.DT.Span(2, 10))
    assert got.tolist() == [7, 8, 1, 2, 3, 4, 4, 3, 2, 1, 5, 6] and isinstance(got, np.ndarray)


# ---------------------------------------------------------------- kind A: the walk is the judge's
def sketched(monkeypatch, n_pages: int = 12, zeros: bool = False):
    """`fake_trainer` plus what the sketch test needs. The hole's units are 4 to 11 at every level. The teacher's code
    of a page at level k, unit u is (token + k) mod 50, alike for the bank and for every page encoded later. The plain
    body hands the true hole, or (`zeros`) a hole of zeros."""
    run = fake_trainer(monkeypatch, n_pages=n_pages)
    run.n_codes = 50
    assert (run.judge_span.a, run.judge_span.b) == (4, 12)            # the judge's hole is computed: the middle eight
    hole = list(range(4, 12))
    monkeypatch.setattr(W.P1, "unit_rows", lambda level, frame, span: (hole, hole))
    monkeypatch.setattr(W.TG, "split_codes", lambda idx, levels: [idx[:, 16 * k:16 * (k + 1)] for k in range(len(levels))])

    def codes(pages):
        k = torch.arange(1, 49).view(1, 1, 48)
        return ((torch.as_tensor(np.asarray(pages))[:, :, None] + k) % 50).permute(0, 2, 1).reshape(len(pages), 768)

    run.bank_judge = codes(run.judge_pages)
    encoded = []

    def bank(rel, pages, device, amp):
        encoded.append(np.asarray(pages).copy())
        return codes(pages)

    monkeypatch.setattr(W.P1, "encode_bank", bank)
    truths = [run.judge_pages[i][4:12].tolist() for i in range(0, n_pages, 2)]

    def fill(ctx, n):
        return [0] * n if zeros else truths.pop(0)

    run.fill_raw = fill
    run.show = 0                                                     # the flag --show off, as its twins' tests do
    run.sketch, run.sketch_rounds = 0, 0
    return run, encoded


def own_text(page, under=27):
    """The fake's rule, counted here and never through the module: the hole as the writer's walk leaves it, read out.
    Levels 1 to `under` hold the page's teacher's codes, the levels after them up to 40 the body's own (k + 7)."""
    out = []
    for t in range(4, 12):
        z = sum((page[t] + k) % 50 for k in range(1, under + 1)) + sum((k + 7) % 50 for k in range(under + 1, 41))
        out.append(z % 50 + 10)
    return out


def test_the_walk_feeds_the_judge_the_same_calls_in_the_same_order_as_its_own_free_writing(monkeypatch):
    run, _ = sketched(monkeypatch)
    real, log = W.P1.code_logits, []

    def spy(model, head, soft, way, ctx, hole, rows, j):
        log.append((j, hole.flatten().tolist()))
        return real(model, head, soft, way, ctx, hole, rows, j)

    monkeypatch.setattr(W.P1, "code_logits", spy)
    run.free_write()
    cl = [c[::2] for c in W.TG.split_codes(run.bank_judge, run.levels)]
    ctxs = run.judge_contexts()[::2]
    for i in range(0, len(cl[0]), 4):
        SK.walk(run, [c[i:i + 4] for c in cl], 28, 40, torch.as_tensor(ctxs[i:i + 4]), run.judge_span)
    assert len(log) == 2 * 2 * 13                                   # two walks: two batches of thirteen levels each
    assert log[:26] == log[26:]                                     # the same level, the same holes, in the same order


def test_the_walk_writes_its_own_codes_forward_as_the_judge_does(monkeypatch):
    run, _ = sketched(monkeypatch)
    cl = [c[:4] for c in W.TG.split_codes(run.bank_judge, run.levels)]
    out = SK.walk(run, cl, 28, 40, torch.as_tensor(run.judge_contexts()[:4]), run.judge_span)
    assert out[27][0, 5].item() == 35 and out[39][0, 5].item() == 47    # 28 + 7, 40 + 7: the fake's own code a level
    assert out[27][0, 0].item() == cl[27][0, 0].item() and out[26].tolist() == cl[26].tolist()


def test_a_true_draft_carried_through_the_whole_test_leaves_every_reading_where_the_truth_puts_it(monkeypatch, tmp_path):
    run, encoded = sketched(monkeypatch)
    run.sketch = 6
    s = judged(run, tmp_path)["sketch"]
    assert s["pages"] == 6 and len(encoded) == 2 * 2                 # two batches: the true hole as a check, the draft
    assert s["check"] == s["true"]                                   # the true hole handed in as a draft changes nothing
    assert s["draft"]["agreement"]["sketch"] == 100.0 and s["draft"]["agreement"]["all"] == 100.0
    assert s["draft"]["sketch_alone"] == s["true"]["sketch_alone"] and s["draft"]["finish"] == s["true"]["finish"]
    assert s["draft"]["tokens_right"] == 100.0
    assert (np.vstack(encoded[1::2]) == run.judge_pages[::2]).all()     # the whole page goes to the teacher
    assert (np.vstack(encoded[0::2]) == run.judge_pages[::2]).all()     # and the check is handed the true page itself
    assert json.dumps(s)                                            # the row can be written


def test_a_draft_of_zeros_is_scored_as_wrong_and_its_agreement_is_counted_by_hand(monkeypatch, tmp_path):
    run, _ = sketched(monkeypatch, zeros=True)
    run.sketch = 6
    seen, real = [], SK.with_draft

    def spy(given, per, units, hi, lo=1):                # in this fixture the draft's code and the truth's are one
        seen.append((lo, hi))                            # number, so the range it is laid under is read from the calls
        return real(given, per, units, hi, lo)

    monkeypatch.setattr(SK, "with_draft", spy)
    s = judged(run, tmp_path)["sketch"]
    tokens = [pg[4:12].tolist() for pg in run.judge_pages[::2]]
    right = sum(1 for pg in tokens for tok in pg if tok % 50 == 0)    # (0 + k) equals (token + k) mod 50 only then
    share = round(100.0 * right * DEPTH / (len(tokens) * 8 * DEPTH), 2)
    assert s["draft"]["tokens_right"] == 0.0
    assert s["draft"]["agreement"]["levels"]["28"] == share and s["draft"]["agreement"]["sketch"] == share
    assert s["draft"]["agreement"]["all"] == round(100.0 * right * 32 / (len(tokens) * 8 * 32), 2)
    assert [rung["wrong"] for rung in s["ladder"]] == [10, 25, 50, 75, 100]
    assert all(isinstance(rung["sketch_alone"], float) and isinstance(rung["finish"], float) for rung in s["ladder"])
    below = sum(k % 50 for k in range(1, 33))                            # a hole of zeros: the code k at level k, under the hand
    alone, written = below % 50 + 10, (below + sum((k + 7) % 50 for k in range(33, 41))) % 50 + 10
    def same(text):
        return 100.0 * float(np.mean([(np.asarray(pg[4:12]) == text).mean() for pg in run.judge_pages[::2]]))

    assert abs(s["draft"]["sketch_alone"] - same(alone)) < 0.005        # laid under the writer on all five levels, alone
    assert abs(s["draft"]["finish"] - same(written)) < 0.005            # and with the writer's levels 33 to 40 on top
    assert seen == [(1, 32)] * 4                                        # two batches; the check and the draft, each under EVERY level to 32


def test_the_truth_written_on_is_counted_by_hand_and_the_ladder_breaks_the_sketch_at_five_shares(monkeypatch, tmp_path):
    run, _ = sketched(monkeypatch, zeros=True)
    seen, real = [], SK.damaged

    def spy(given, units, lo, hi, rate, gen, n_codes):
        seen.append((round(rate, 2), lo, hi, n_codes, gen.initial_seed()))
        return real(given, units, lo, hi, rate, gen, n_codes)

    monkeypatch.setattr(SK, "damaged", spy)
    run.sketch = 6
    s = judged(run, tmp_path)["sketch"]
    pages = run.judge_pages[::2]
    written = [(np.asarray(own_text(pg, under=32)) == pg[4:12]).mean() for pg in pages]
    assert abs(s["true"]["finish"] - 100.0 * float(np.mean(written))) < 0.005   # the truth with the writer's levels 33 to 40
    assert s["check"]["finish"] == s["true"]["finish"] and s["check"]["sketch_alone"] == s["true"]["sketch_alone"]
    assert seen == [(x / 100.0, 28, 32, 50, SK.SEED) for _ in range(2) for x in SK.LADDER]   # five shares, one seed, two batches


def test_the_summary_pools_the_agreement_over_the_sketch_levels_and_over_all_of_them():
    keep = SK.new_keep(0, 28, 32)
    for k in range(1, 33):
        keep["draft"]["agree"][k] = [2 * k, 100]
    keep["true"] = keep["check"] = {"sketch": [85.0], "finish": [81.0]}
    for x in SK.LADDER:
        keep["ladder"][x] = {"sketch": [70.0], "finish": [60.0]}
    keep["draft"].update(tokens=[13.0], sketch=[50.0], finish=[45.0])
    s = SK.summarise(keep, (28, 32, 33, 40), {"free": 20.0, "agree": 10.0})
    assert s["draft"]["agreement"]["sketch"] == 60.0 and s["draft"]["agreement"]["all"] == 33.0
    assert s["draft"]["agreement"]["levels"][28] == 56.0


def test_the_loop_reads_round_zero_as_the_judges_own_figure_and_feeds_its_own_text_back(monkeypatch, tmp_path):
    run, encoded = sketched(monkeypatch)
    run.sketch, run.sketch_rounds = 6, 2
    row = judged(run, tmp_path)
    s = row["sketch"]["loop"]
    assert s["rounds"] == 2 and len(s["tokens_right"]) == 3 and len(s["sketch_alone"]) == 2
    assert s["tokens_right"][0] == row["free"]["own_tokens_right"]      # round 0 IS today's writing, to the digit
    assert all(isinstance(x, float) for x in s["tokens_right"] + s["sketch_alone"])
    assert len(encoded) == 2 * 4                                        # two batches: a check, a draft, and a text a round
    pages = run.judge_pages[::2]
    first = [own_text(pg) for pg in pages]
    assert [pg[4:12].tolist() for pg in np.vstack(encoded[2::4])] == first     # round 1 is given the hole the walk wrote
    second = [own_text(np.concatenate([pg[:4], tx, pg[12:]]), under=32) for pg, tx in zip(pages, first)]
    assert [pg[4:12].tolist() for pg in np.vstack(encoded[3::4])] == second    # round 2 is given what round 1 wrote

    def sketch_text(tx):
        return [(sum((txu + k) % 50 for k in range(1, 33)) % 50) + 10 for txu in tx]

    alone1 = 100.0 * float(np.mean([(np.asarray(sketch_text(tx)) == pg[4:12]).mean() for pg, tx in zip(pages, first)]))
    assert abs(s["sketch_alone"][0] - alone1) < 0.005          # round 1's sketch alone: the teacher's codes of round 0's text
    assert (np.vstack(encoded[3::4])[:, :4] == pages[:, :4]).all() and (np.vstack(encoded[3::4])[:, 12:] == pages[:, 12:]).all()


def test_more_pages_than_there_are_reads_them_all_and_no_round_means_no_loop(monkeypatch, tmp_path):
    run, _ = sketched(monkeypatch)
    (tmp_path / "a").mkdir()
    row = judged(run, tmp_path / "a")
    assert "sketch" not in row                                        # the flag at 0 is off
    run.sketch = 99
    (tmp_path / "b").mkdir()
    row = judged(run, tmp_path / "b")
    assert row["sketch"]["pages"] == 6 and row["sketch"]["loop"] is None
    run, _ = sketched(monkeypatch)                                    # a fresh fake: the last one handed out its true holes
    run.sketch = 5
    (tmp_path / "c").mkdir()
    row = judged(run, tmp_path / "c")
    assert row["sketch"]["pages"] == 5                                # four and one: a pass need not be whole batches


def test_the_verdicts_follow_the_rules_written_before_the_numbers():
    def made(agree, sketch, rung, loop_tokens):
        return {"pages": 24, "true": {"sketch_alone": 85.0, "finish": 81.0},
                "check": {"sketch_alone": 85.0, "finish": 81.0},
                "draft": {"tokens_right": 13.0, "agreement": {"levels": {}, "sketch": agree, "all": agree},
                          "sketch_alone": sketch, "finish": sketch - 4.0},
                "ladder": [{"wrong": x, "sketch_alone": rung + (x - 25) / 100.0, "finish": rung - 3.0} for x in SK.LADDER],
                "loop": {"rounds": 1, "tokens_right": loop_tokens, "sketch_alone": [50.0]}, "seconds": 1.0}
    own = {"free": 20.0, "agree": 10.0}
    v = SK.verdict(made(30.0, 25.0, 70.01, [20.0, 26.0]), own)
    assert v["draft_agrees"].startswith("3.00 times") and v["draft_agrees"].endswith("HOLDS")
    assert v["draft_sketch"].endswith("ADDS") and v["draft_is_a_sketch"] == "YES"
    assert v["rung_25"].endswith("HOLDS") and v["loop"].endswith("ABOVE")
    v = SK.verdict(made(29.99, 24.99, 70.0, [20.0, 20.0]), own)
    assert v["draft_agrees"].endswith("NO") and v["draft_sketch"].endswith("DOES NOT ADD")
    assert v["draft_is_a_sketch"] == "NO" and v["rung_25"].endswith("NO") and v["loop"].endswith("LEVEL")
    assert SK.verdict(made(30.0, 25.0, 80.0, [20.0, 12.0]), own)["loop"].endswith("BELOW")
    assert SK.verdict(made(30.0, 25.0, 80.0, [20.0, 20.0, 26.0]), own)["loop"].endswith("LEVEL")   # round 1 only, not the last
    assert SK.verdict({**made(30.0, 25.0, 80.0, [20.0]), "loop": None}, own)["loop"] == "not run"


def test_the_text_page_shows_what_is_given_what_it_reads_and_the_rule():
    res = {"pages": 24, "sketch_levels": [28, 29, 30, 31, 32], "written_from": 33, "seconds": 12.5,
           "true": {"sketch_alone": 85.43, "finish": 81.72}, "check": {"sketch_alone": 85.43, "finish": 81.72},
           "ladder": [{"wrong": x, "sketch_alone": 70.0 + x / 10.0, "finish": 65.0} for x in SK.LADDER],
           "draft": {"tokens_right": 13.13, "agreement": {"levels": {"28": 40.0}, "sketch": 30.0, "all": 20.0},
                     "sketch_alone": 50.0, "finish": 45.0}, "loop": None}
    own = {"free": 21.29, "agree": 10.83}
    text = SK.text_page(res, own, SK.verdict(res, own), "THE SKETCH TEST, step 10000")
    for needle in ("85.43", "81.72", "13.13", "30.00", "21.29", "10 wrong", "100 wrong", "written on", "step 10000",
                   "carried through"):
        assert needle in text, needle
    assert len(text.splitlines()) > 20 and max(len(line) for line in text.splitlines()) < 100
    assert "alone ..........  85.43" in text and "written on from 33 to 40 ..........  81.72" in text   # each reading on its own line


# ---------------------------------------------------------------- the switch on the trainer
def test_the_flag_sketch_reaches_the_run_and_a_missing_flag_means_off(monkeypatch, tmp_path):
    import inspect

    init = inspect.getsource(W.Run.__init__)             # the lines that copy the flags into the run are reached by
    assert 'self.sketch = int(getattr(a, "sketch", 0))' in init        # no unit test, so they are read here (the memorise
    assert 'self.sketch_rounds = int(getattr(a, "sketch_rounds", 0))' in init   # flag's way); the behaviour is read on the card
    seen = []

    class Stub:
        def __init__(self, a):
            seen.append(a)

        def go(self):
            return 0

    monkeypatch.setattr(W, "Run", Stub)
    out = ["--out", str(tmp_path), "--no-mlflow"]
    assert W.main([*out, "--sketch", "24", "--sketch-rounds", "3"]) == 0
    assert (seen[-1].sketch, seen[-1].sketch_rounds) == (24, 3)
    W.main(out)
    assert (seen[-1].sketch, seen[-1].sketch_rounds) == (0, 0)
    for bad in (["--sketch", "-1"], ["--sketch", "two"], ["--sketch-rounds", "-2"], ["--sketch-rounds", "x"]):
        with pytest.raises(SystemExit):
            W.main([*out, *bad])


def test_off_adds_nothing_and_on_adds_the_sketch_block_without_moving_a_reading(monkeypatch, tmp_path, capsys):
    run, _ = sketched(monkeypatch)

    def logits(model, head, soft, way, ctx, hole, rows, j):         # the body's own code moves with the level, so the
        out = torch.zeros(hole.shape[0], len(rows), 50)            # writer's agreement differs a level
        out[:, :, (3 * j + 7) % 50] = 1.0
        return out

    monkeypatch.setattr(W.P1, "code_logits", logits)
    (tmp_path / "off").mkdir()
    off = judged(run, tmp_path / "off")
    assert "sketch" not in off and "--sketch" not in capsys.readouterr().out
    seen, real = [], SK.pass_

    def spy(r, n, rounds, taught, frame, own):
        seen.append((n, rounds, tuple(taught), frame, own))
        return real(r, n, rounds, taught, frame, own)

    monkeypatch.setattr(SK, "pass_", spy)
    run.sketch, run.sketch_rounds = 6, 0
    (tmp_path / "cold").mkdir()
    cold = judged(run, tmp_path / "cold")
    assert cold["sketch"]["pages"] == 6 and len(seen) == 1
    assert seen[0][:4] == (6, 0, tuple(range(28, 41)), W.FRAME)
    five = round(float(np.mean(cold["free"]["level_codes_right_pct"][:DEPTH])), 2)
    assert five != round(float(np.mean(cold["free"]["level_codes_right_pct"])), 2)   # or this test would see nothing
    assert seen[0][4] == {"free": cold["free"]["own_tokens_right"], "agree": five}    # the writer's own, at the sketch levels
    still = lambda row: {k: v for k, v in row.items() if k not in ("sketch", "seconds", "at")}
    assert still(cold) == still(off)
    assert "the flag --sketch" in capsys.readouterr().out
    assert (tmp_path / "cold" / "examples" / "sketch.txt").exists()
