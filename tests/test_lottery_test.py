"""The lottery through the code path (plan: docs/design/WRITER_RECIPE_PLAN_2026-12-09.md, section 10.8).

Three kinds of code, three kinds of test. A, rebuilt exactly: the walk is the judge's own `free_write`, so the
real method and the rebuilt one run on the same fake and must agree to the digit, call for call. B, the same
logic under new names: the 8 December functions of `g3_stock_baseline` and the new ones run on the same input
and must answer the same. C, new: numbers worked by hand. Central processor only, no card."""
from __future__ import annotations

import functools
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_show_sample import fake_trainer, judged

from scripts.writer_exp import g3_stock_baseline as G
from scripts.writer_exp import lottery_test as LT
from scripts.writer_exp import writer_train as W

FIRST, LAST = 28, 40                # the judge's taught band (the trainer's TAUGHT), for the hand counts below


def sharper(monkeypatch):
    """Over `fake_trainer`: the body's own code at a level is (the latent there + 7) mod 50, so a level's codes
    depend on the codes the walk itself wrote below it. Units 4 to 11 are the hole's eight positions."""
    run = fake_trainer(monkeypatch)
    monkeypatch.setattr(W.P1, "unit_rows",
                        lambda level, frame, span: (list(range(span.a, span.b)), list(range(span.b - span.a))))

    def logits(model, head, soft, way, ctx, hole, rows, j):
        own = (hole.long() + 7) % 50
        out = torch.zeros(hole.shape[0], len(rows), 50)
        out[:, torch.arange(len(rows)), own] = 1.0
        return out

    monkeypatch.setattr(W.P1, "code_logits", logits)
    return run


def soft(monkeypatch, probs=(0.7, 0.2, 0.1), n_pages: int = 12):
    """`fake_trainer` with a body that spreads `probs` over codes a unit: (j + 1), (j + 8), (j + 15), (j + 22) mod 50."""
    run = fake_trainer(monkeypatch, n_pages=n_pages)

    def logits(model, head, soft_, way, ctx, hole, rows, j):
        out = torch.full((hole.shape[0], len(rows), 50), -80.0)
        for code, p in zip((j + 1, j + 8, j + 15, j + 22)[:len(probs)], probs):
            out[:, :, code % 50] = float(np.log(p))
        return out

    monkeypatch.setattr(W.P1, "code_logits", logits)
    return run


def hand_codes():
    """The walk's own codes a level, counted here from the fake's rule, never through the module. The levels below
    28 keep the teacher's codes 1 to 27, whose sum is 378."""
    z, out = sum(range(1, FIRST)), []
    for _ in range(FIRST, LAST + 1):
        out.append((z + 7) % 50)
        z += out[-1]
    return out


def traced(monkeypatch):
    """Every call a walk makes to its five pieces, in order: (the piece, its level argument, its batch size)."""
    seen = []

    def note(name, level_at, batch_at):
        owner = W.P1 if hasattr(W.P1, name) else W.TG
        real = getattr(owner, name)

        def noted(*a, **kw):
            lv = a[level_at] if level_at is not None else None
            bs = a[batch_at][0].shape[0] if name == "cum_latent" else (a[batch_at].shape[0] if batch_at is not None else None)
            seen.append((name, lv, bs))
            return real(*a, **kw)

        monkeypatch.setattr(owner, name, noted)

    for name, level_at, batch_at in (("cum_latent", 2, 1), ("hole_input", None, 2), ("unit_rows", 0, None),
                                     ("code_logits", 7, 5), ("readout_tokens", None, 1)):
        note(name, level_at, batch_at)
    return seen


# ------------------------------------------------------------------ kind A: rebuilt exactly
def test_the_rebuilt_walk_is_the_judges_own_walk_to_the_digit(monkeypatch):
    run = fake_trainer(monkeypatch)
    judges = W.Run.free_write(run)
    walk = LT.judge_walk(run, LT.take_argmax)
    assert walk["own_tokens_right"] == judges["own_tokens_right"]
    assert walk["codes_right_pct"] == judges["codes_right_pct"]
    assert walk["level_codes_right_pct"] == judges["level_codes_right_pct"]


def test_the_walk_makes_the_same_calls_in_the_same_order_as_the_judge(monkeypatch):
    run = sharper(monkeypatch)
    seen = traced(monkeypatch)
    W.Run.free_write(run)
    judge_calls = list(seen)
    del seen[:]
    LT.judge_walk(run, LT.take_argmax)
    assert len(judge_calls) == 2 * ((LAST - FIRST + 1) * 4 + 4)   # four pieces a level, two readouts twice (six pages: two batches)
    assert seen == judge_calls                                  # the same pieces, the same levels, the same batch sizes
    assert [c for c in judge_calls if c[0] == "code_logits"][:2] == [("code_logits", FIRST - 1, 4), ("code_logits", FIRST, 4)]


def assert_own_codes(page, want):
    """A walked page: its own codes in the hole at every taught level, the teacher's outside the band."""
    for k, code in zip(range(FIRST, LAST + 1), want):
        assert page[k - 1][4:12].tolist() == [code] * 8      # its own codes, in the hole
    assert page[FIRST - 2][4:12].tolist() == [FIRST - 1] * 8   # the level below the band: the teacher's, untouched
    assert page[LAST][4:12].tolist() == [LAST + 1] * 8         # the level above the band: the teacher's


def test_the_walk_feeds_its_own_codes_forward_as_the_judge_does(monkeypatch):
    run = sharper(monkeypatch)
    judges = W.Run.free_write(run)
    walk = LT.judge_walk(run, LT.take_argmax)
    assert walk["own_tokens_right"] == judges["own_tokens_right"]
    assert walk["codes_right_pct"] == judges["codes_right_pct"]
    want = hand_codes()
    assert want[:3] == [35, 20, 40] and 28 not in want           # a level's code is not the teacher's: it came from the walk
    assert len(walk["codes"]) == 6 and len(walk["right"]) == 6
    for page in walk["codes"]:
        assert_own_codes(page, want)


def test_every_second_page_four_at_a_time_and_the_middle_hole(monkeypatch):
    run = fake_trainer(monkeypatch, n_pages=14)
    seen = traced(monkeypatch)
    walk = LT.judge_walk(run, LT.take_argmax)
    assert len(walk["right"]) == 7 and all(len(t) == W.HOLE_JUDGE for t in walk["tokens"])
    sizes = [c[2] for c in seen if c[0] == "code_logits"]
    assert sizes == [4] * (LAST - FIRST + 1) + [3] * (LAST - FIRST + 1)
    assert run.modes == ["eval", "train"]                          # the judge's own way: look, then back to training


def test_the_band_is_the_trainers_and_not_a_number_typed_in_the_module(monkeypatch):
    run = sharper(monkeypatch)
    monkeypatch.setattr(W, "TAUGHT", (FIRST, FIRST + 1))
    walk = LT.judge_walk(run, LT.take_argmax)
    page = walk["codes"][0]
    want = hand_codes()
    assert page[FIRST - 1][4:12].tolist() == [want[0]] * 8 and page[FIRST][4:12].tolist() == [want[1]] * 8
    assert page[FIRST + 1][4:12].tolist() == [FIRST + 2] * 8     # the third level was left to the teacher
    assert len(walk["level_codes_right_pct"]) == 2


# ------------------------------------------------------- kind B: the 8 December logic, new names
def test_draw_is_the_eight_december_sampler_line_for_line():
    cases = [(seed, temperature, top_p) for seed in range(300)
             for temperature, top_p in ((1.0, 0.95), (0.8, 0.95), (1.0, 0.7), (0.0, 0.95))]
    for seed, temperature, top_p in cases:
        torch.manual_seed(seed)
        logits = torch.randn(50) * 2.0
        gen = torch.Generator().manual_seed(seed)
        if temperature > 0:                                        # `g3_stock_baseline._decode`, word for word
            probs = torch.softmax(logits / temperature, -1)
            sp, si = torch.sort(probs, descending=True)
            keep = (sp.cumsum(-1) - sp) <= top_p                    # the tokens whose share comes before the cut
            old = int(si[keep][torch.multinomial(sp[keep] / sp[keep].sum(), 1, generator=gen)])
        else:
            old = int(logits.argmax(-1))
        old_logp = float(torch.log_softmax(logits, -1)[old])
        code, logp = LT.draw(logits[None], torch.Generator().manual_seed(seed), temperature, top_p)
        assert int(code[0]) == old and float(logp[0]) == pytest.approx(old_logp, abs=1e-6)


def test_draw_stays_inside_the_top_p_mass_and_reaches_every_code_inside_it():
    logits = torch.log(torch.tensor([[0.7, 0.2, 0.1]]))
    gen = torch.Generator().manual_seed(5)
    draws = torch.cat([LT.draw(logits, gen, 1.0, 0.85)[0] for _ in range(2000)])
    assert set(draws.tolist()) == {0, 1}                          # the last tenth lies outside the cut
    draws = torch.cat([LT.draw(logits, gen, 1.0, 1.0)[0] for _ in range(2000)])
    assert set(draws.tolist()) == {0, 1, 2}
    assert LT.draw(logits, gen, 0.0, 1.0)[0].tolist() == [0]      # temperature 0 is the argmax


def assert_rows(scores, code, logp, sp, si, keep):
    """Every drawn code lies inside its own row's reach and carries its own log-probability."""
    for r in range(scores.shape[0]):
        assert int(code[r]) in si[r][keep[r]].tolist()
        want = float(torch.log_softmax(scores[r], -1)[int(code[r])])
        assert float(logp[r]) == pytest.approx(want, abs=1e-6)


def test_draw_draws_every_row_by_its_own_reach():
    torch.manual_seed(11)
    scores = torch.randn(6, 40) * 3.0
    gen = torch.Generator().manual_seed(3)
    sp, si = torch.sort(torch.softmax(scores, -1), descending=True)
    keep = (sp.cumsum(-1) - sp) <= 0.6
    assert len(set(keep.sum(-1).tolist())) > 1                    # the rows do not all reach as far
    for _ in range(60):
        code, logp = LT.draw(scores, gen, 1.0, 0.6)
        assert_rows(scores, code, logp, sp, si, keep)


def test_the_key_keeps_the_try_with_the_most_tokens_right_and_the_first_of_equals():
    def tries(*right):
        return [{"right": r, "logp": 0.0} for r in right]

    assert LT.keep_key(tries(0.25, 1.0, 0.5)) == 1
    assert LT.keep_key(tries(0.5, 0.9, 0.9)) == 1
    assert LT.keep_key(tries(0.3, 0.3, 0.3)) == 0
    assert LT.keep_key(tries(0.7)) == 0


def test_keep_confidence_is_the_old_mean_logprob_pick_on_the_same_tries():
    rng = np.random.default_rng(7)
    for _ in range(500):
        tries = [{"right": float(x), "logp": float(y)} for x, y in zip(rng.random(5), -rng.random(5))]
        assert LT.keep_confidence(tries) == G.mean_logprob_pick(tries)


def test_keep_agreement_is_the_old_agreement_pick_on_the_same_tokens():
    rng = np.random.default_rng(9)
    for _ in range(500):
        tokens = rng.integers(0, 4, size=(5, 12)).tolist()
        assert LT.keep_agreement(tokens) == G.agreement_pick(tokens)
    assert LT.keep_agreement([1, 2, 3]) == G.agreement_pick([1, 2, 3]) == 0     # not a table of tries: the first


def test_the_surest_try_can_be_the_wrong_one_and_agreement_is_blind_too():
    tries = [{"right": 1.0, "logp": -0.9}, {"right": 0.0, "logp": -0.1}]
    assert LT.keep_key(tries) == 0 and LT.keep_confidence(tries) == 1
    tokens = [[1, 1], [2, 2], [2, 2]]                             # two wrong tries agree with each other
    assert LT.keep_agreement(tokens) == 1


def test_with_one_try_all_three_keeps_give_that_try():
    tries = [{"right": 0.4, "logp": -0.7}]
    assert LT.keep_key(tries) == LT.keep_confidence(tries) == LT.keep_agreement([[3, 4, 5]]) == 0


def test_the_confidence_of_a_walk_is_the_mean_log_probability_of_its_own_codes(monkeypatch):
    walk = LT.judge_walk(soft(monkeypatch), functools.partial(LT.draw, temperature=0.0), torch.Generator().manual_seed(1))
    assert walk["logp"] == pytest.approx([np.log(0.7)] * 6, abs=1e-5)   # every level spreads 0.7 over its first code
    assert LT.take_argmax(torch.tensor([[2.0, 1.0, 0.5]]))[1].tolist() == [0.0]   # the judge's walk keeps no probability


# --------------------------------------------------------------------------- kind C: new
def page(lang="python", plain=0.2, right=(0.5,), logp=None, tokens=None):
    right = list(right)
    return {"lang": lang, "plain": plain, "right": right, "logp": logp or [-1.0] * len(right),
            "tokens": tokens or [[i] * 4 for i in range(len(right))]}


def test_the_best_of_the_first_eight_and_the_best_of_all_come_from_one_run_in_try_order():
    s = LT.summarise([page(right=[0.95, 0.3, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 1.0, 0.0])], samples=10)
    assert s["best8"] == 95.0 and s["best"] == 100.0 and s["best_exact"] == 100.0 and s["best8_exact"] == 0.0
    s = LT.summarise([page(right=[0.2, 1.0])], samples=2)
    assert s["best8"] == s["best"] == 100.0                       # fewer tries than eight: all of them are the first


def test_the_summary_is_the_mean_a_page_and_speaks_a_language():
    pages = [page("python", 0.2, [0.5, 0.1, 0.2], [-1.0, -0.2, -0.5], [[1, 2, 3, 4], [1, 2, 3, 4], [9, 9, 9, 9]]),
             page("python", 0.4, [0.4, 0.4, 0.4], [-1.0, -1.0, -1.0], [[5] * 4, [5] * 4, [6] * 4]),
             page("c", 0.6, [1.0, 0.0], [-2.0, -0.1], [[7] * 4, [8] * 4])]
    s = LT.summarise(pages, samples=3)
    assert s["plain"] == pytest.approx(40.0) and s["best"] == pytest.approx(63.33, abs=0.01)
    assert s["confidence"] == pytest.approx(16.67, abs=0.01)      # sure of the wrong try on two pages
    assert s["agreement"] == pytest.approx(63.33, abs=0.01)       # ties go to the first try
    assert s["plain_exact"] == 0.0 and s["best_exact"] == pytest.approx(33.33, abs=0.01) and s["confidence_exact"] == 0.0
    assert s["langs"]["python"]["plain"] == pytest.approx(30.0) and s["langs"]["c"]["plain"] == pytest.approx(60.0)
    assert s["langs"]["python"]["pages"] == 2 and s["langs"]["c"]["best"] == pytest.approx(100.0)
    assert s["pages_better"] == 2 and s["pages"] == 3 and s["samples"] == 3


def test_pages_better_counts_a_page_once_however_many_tries_beat_the_plain_walk():
    s = LT.summarise([page(plain=0.2, right=[0.5, 0.6, 0.1, 0.7]), page(plain=0.3, right=[0.3, 0.1])], samples=4)
    assert s["pages_better"] == 1 and s["best"] == pytest.approx(50.0)


def test_the_two_readings_follow_the_rule_written_before_the_numbers():
    s = LT.summarise([page("python", 0.22, [0.24, 0.2], [-0.5, -0.3], [[1] * 4, [2] * 4])], samples=2)
    assert s["headroom"] == pytest.approx(2.0) and s["blind"] == pytest.approx(2.0)   # a tie in agreement: the first, the better
    assert (s["headroom_reading"], s["blind_reading"]) == ("none", "cannot")
    s = LT.summarise([page("python", 0.22, [0.29, 0.22, 0.22], [-1.0, -0.1, -0.3],
                           [[0] * 4, [1] * 4, [1] * 4])], samples=3)   # two poor tries agree with each other
    assert s["confidence"] == pytest.approx(22.0) and s["agreement"] == pytest.approx(22.0)
    assert s["blind"] == pytest.approx(0.0)
    assert (s["headroom_reading"], s["blind_reading"]) == ("thin", "cannot")
    s = LT.summarise([page(plain=0.22, right=[0.35]), page(plain=0.22, right=[0.35])], samples=1)
    assert (s["headroom_reading"], s["blind_reading"]) == ("much", "works")
    assert (LT.HEADROOM_MUCH, LT.HEADROOM_NONE, LT.BLIND_WORKS) == (12.0, 5.0, 3.0)


def test_run_walks_once_plain_then_draws_a_try_a_seed_and_repeats(monkeypatch):
    run = soft(monkeypatch, n_pages=24)
    first, again = LT.run(run, 3), LT.run(run, 3)
    assert first["samples"] == 3 and first["pages"] == 12 and first["seconds"] >= 0.0
    kept = [(p["lang"], p["right"], p["logp"]) for p in first.pop("tries")]
    assert kept == [(p["lang"], p["right"], p["logp"]) for p in again.pop("tries")]
    assert first.pop("seconds") >= 0.0 and again.pop("seconds") >= 0.0
    assert first == again                                         # the same seeds: the same run
    assert all(len(p["right"]) == 3 for p in LT.run(run, 3)["tries"])
    assert any(len({round(x, 4) for x in logp}) > 1 for _, _, logp in kept)   # no two tries share a seed
    assert any(right[0] != r for _, right, _ in kept for r in right[1:])
    assert first["plain"] == pytest.approx(first["own_tokens_right"], abs=0.01)   # full batches: the judge's own figure
    assert first["own_tokens_right"] == W.Run.free_write(run)["own_tokens_right"]   # the plain walk IS the judge's
    assert first["best"] >= first["plain"] and first["best8"] >= first["plain"]


def test_the_plain_walk_of_a_run_is_the_judges_argmax_walk_and_every_try_is_drawn_with_its_own_seed(monkeypatch):
    run = soft(monkeypatch)
    seen = []
    real = LT.judge_walk
    monkeypatch.setattr(LT, "judge_walk",
                        lambda t, choose, gen=None: (seen.append((choose, gen)), real(t, choose, gen))[1])
    LT.run(run, 3)
    assert len(seen) == 4 and seen[0] == (LT.take_argmax, None)     # the first walk is the judge's own, never drawn
    assert all(choose is not LT.take_argmax and gen is not None for choose, gen in seen[1:])
    assert [gen.initial_seed() for _, gen in seen[1:]] == [LT.SEED, LT.SEED + 1, LT.SEED + 2]


def test_no_page_and_no_try_are_refused(monkeypatch):
    run = fake_trainer(monkeypatch)
    with pytest.raises(ValueError, match="try"):
        LT.run(run, 0)
    with pytest.raises(ValueError, match="try"):
        LT.run(run, -3)
    with pytest.raises(ValueError, match="page"):
        LT.summarise([])


def test_the_text_page_names_the_five_walks_the_languages_and_the_rule():
    pages = [page("python", 0.2, [0.5, 0.1, 0.2], [-1.0, -0.2, -0.5], [[1, 2, 3, 4], [1, 2, 3, 4], [9, 9, 9, 9]]),
             page("c", 0.6, [1.0, 0.0], [-2.0, -0.1], [[7] * 4, [8] * 4])]
    s = LT.summarise(pages, samples=25)
    s.update(step=13000, own_tokens_right=40.0, teacher=99.22)
    text = LT.text_page(s)
    for word in ("step 13000", "2 pages", "25 tries", "plain walk", "best of 8", "best of 25", "confidence",
                 "agreement", "python", "c:", "12", "under 5", "3 points", "99.22"):
        assert word in text, word
    assert text.endswith("\n") and "  \n" not in text


# ------------------------------------------------ the trainer's switch: red until the hunks land
def test_the_flag_lottery_reaches_the_run_and_a_missing_flag_means_off():
    import inspect

    source = inspect.getsource(W.Run.__init__)
    for line in ('self.lottery = int(getattr(a, "lottery", 0))', 'self.lottery_temperature = float(getattr(a, "lottery_temperature", 1.0))',
                 'self.lottery_top_p = float(getattr(a, "lottery_top_p", 0.95))'):
        assert line in source, line                     # the three arguments are read into the run; no flag, all off


def test_off_adds_nothing_and_on_adds_the_lottery_block_without_moving_a_reading(monkeypatch, tmp_path, capsys):
    run = soft(monkeypatch, probs=(0.7, 0.15, 0.1, 0.05), n_pages=24)
    run.show = 0                                      # the flag --show off, as its twins are tested
    (tmp_path / "off").mkdir()
    off = judged(run, tmp_path / "off")
    assert "lottery" not in off and "--lottery" not in capsys.readouterr().out
    seen, real = [], LT.run                     # a spy: what the trainer hands the lottery
    monkeypatch.setattr(LT, "run", lambda t, n, temperature, top_p: (seen.append((n, temperature, top_p)), real(t, n, temperature, top_p))[1])
    run.lottery, run.lottery_temperature, run.lottery_top_p = 3, 0.0, 0.95
    (tmp_path / "cold").mkdir()
    cold = judged(run, tmp_path / "cold")
    lot = cold["lottery"]
    assert lot["samples"] == 3 and lot["pages"] == 12 and lot["tries_per_page"] == 8
    assert lot["own_tokens_right"] == cold["free"]["own_tokens_right"]   # one row: the plain walk IS the judge's figure
    assert all(p["logp"][1:] == p["logp"][:1] * 2 and p["right"][1:] == p["right"][:1] * 2 for p in lot["tries"])
    assert "the flag --lottery: 12 pages, 3 tries; plain walk" in capsys.readouterr().out     # temperature 0: three plain walks
    still = lambda row: {k: v for k, v in row.items() if k not in ("lottery", "seconds", "at")}
    assert still(cold) == still(off)                  # nothing else in the row moved
    run.lottery_temperature, run.lottery_top_p = 1.0, 0.9
    (tmp_path / "hot").mkdir()
    hot = judged(run, tmp_path / "hot")["lottery"]["tries"]
    assert any(p["logp"][1:] != p["logp"][:1] * 2 for p in hot)          # the temperature given reaches the draw
    assert seen == [(3, 0.0, 0.95), (3, 1.0, 0.9)]                      # and all three settings reach it as given


def test_the_lottery_arguments_parse_and_a_negative_is_refused(monkeypatch, tmp_path):
    seen = []

    class Stub:
        def __init__(self, a):
            seen.append(a)

        def go(self):
            return 0

    monkeypatch.setattr(W, "Run", Stub)
    out = ["--out", str(tmp_path), "--no-mlflow"]
    assert W.main([*out, "--lottery", "25", "--lottery-temperature", "1.5", "--lottery-top-p", "0.9"]) == 0
    assert (seen[-1].lottery, seen[-1].lottery_temperature, seen[-1].lottery_top_p) == (25, 1.5, 0.9)
    W.main(out)
    assert (seen[-1].lottery, seen[-1].lottery_temperature, seen[-1].lottery_top_p) == (0, 1.0, 0.95)
    with pytest.raises(SystemExit):
        W.main([*out, "--lottery", "-1"])
    with pytest.raises(SystemExit):
        W.main([*out, "--lottery", "two"])
    with pytest.raises(SystemExit):
        W.main([*out, "--lottery-temperature", "hot"])
