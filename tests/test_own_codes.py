"""Check 7, OWN: the writer's own codes in its lessons (docs/design/OWN_CODES_PLAN_2026-12-11.md, section 7).

On fakes. A page is 16 tokens and the hole the middle 8 (4 to 12). The teacher's code at level k is k on
every position. The readout makes (the sum of the codes below, mod 50) + 10. The body's answer at level k
is the largest place of one parameter, `theta` [48, 50]; with theta at zero the body writes code 0.
"""
from __future__ import annotations

import inspect
import sys
from argparse import ArgumentTypeError
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from test_show_sample import fake_trainer, judged

from scripts.writer_exp import own_codes as OC
from scripts.writer_exp import writer_train as W


def own_run(monkeypatch, n_pages: int = 12, one: bool = False):
    """The show fake, with a body that has one parameter and remembers every reading it is asked for.
    `one`: the teacher's codes come one page at a time, as a lesson sees them."""
    run = fake_trainer(monkeypatch, n_pages)
    modes: list[str] = []
    run.modes, run.calls, run.sums, run.holes = modes, [], [], []

    def ev():
        run.model.training = False
        modes.append("eval")

    def tr():
        run.model.training = True
        modes.append("train")

    theta = torch.nn.Parameter(torch.zeros(48, 50))
    run.model = SimpleNamespace(training=True, eval=ev, train=tr, theta=theta)

    def logits(model, head, soft, way, ctx, hole, rows, j):
        run.calls.append((j, torch.is_grad_enabled()))
        run.holes.append(float(hole[0, 0]))                # the hole's first reading, as this forward saw it
        tilt = 0.01 * (torch.arange(len(rows)) % 3).float().view(1, -1, 1)
        return model.theta[j].view(1, 1, 50).expand(hole.shape[0], len(rows), 50) + tilt

    cum0 = W.P1.cum_latent

    def cum(vq, codes, k):                                   # the fake's sum, and a copy of what it was asked to sum
        run.sums.append([c.clone() for c in codes])
        return cum0(vq, codes, k)

    monkeypatch.setattr(W.P1, "unit_rows", lambda level, frame, span: (list(range(span.a, span.b)), list(range(span.a, span.b))))
    monkeypatch.setattr(W.P1, "code_logits", logits)
    monkeypatch.setattr(W.P1, "cum_latent", cum)
    monkeypatch.setattr(W.TG, "teacher_codes", lambda model, frame: (None, None))
    if one:
        monkeypatch.setattr(W.TG, "split_codes", lambda bank, levels: [torch.full((1, 16), lv) for lv in range(1, 49)])
    run.trainables = [theta]
    run.own_frac, run.own_reward, run.own_reward_calib = 0.0, 0.0, False
    run.own_weight_value, run.own_base, run.n_reward, run.n_own, run.n = 1.0, 0.0, 100, 0, 0
    run.own_calibrated = False
    run.n_codes = 50
    return run


def lesson(run, i: int = 0):
    return SimpleNamespace(page=run.judge_pages[i], span=(4, 12), ctx=np.zeros(8, dtype=np.int64))


# ---------------------------------------------------------------- the share and the hook

def test_the_switch_off_is_the_control_lesson_bit_for_bit(monkeypatch):
    run = own_run(monkeypatch, one=True)
    torch.manual_seed(3)
    a = float(W.Run.teach_one(run, lesson(run), 33, ()))
    first = list(run.calls)
    run.calls.clear()
    del run.own_frac                                      # a trainer that never heard of Check 7
    torch.manual_seed(3)
    b = float(W.Run.teach_one(run, lesson(run), 33, ()))
    assert a == b
    assert first == run.calls == [(32, True)]             # one reading each, with gradient; nothing was rolled out
    given = run.sums[-1]
    assert [int(given[lv - 1][0, 5]) for lv in range(1, 49)] == list(range(1, 49))


def test_the_share_decides_and_the_seed_remembers(monkeypatch):
    run = own_run(monkeypatch, one=True)

    def pattern(share: float, seed: int) -> list[bool]:
        run.own_frac, run.calls = share, []
        torch.manual_seed(seed)
        out = []
        for _ in range(40):
            W.Run.teach_one(run, lesson(run), 33, ())
            out.append(len(run.calls) > 1)                # an OWN lesson reads levels 28 to 32 first
            run.calls = []
        return out

    assert pattern(1.0, 1) == [True] * 40
    assert pattern(0.0, 1) == [False] * 40
    assert pattern(0.5, 1) == pattern(0.5, 1)
    assert pattern(0.5, 1) != pattern(0.5, 2)
    assert 8 <= sum(pattern(0.5, 7)) <= 32


def test_at_level_28_an_own_lesson_is_the_control_lesson(monkeypatch):
    run = own_run(monkeypatch, one=True)
    run.own_frac = 1.0
    torch.manual_seed(1)
    a = float(W.Run.teach_one(run, lesson(run), 28, ()))
    assert a == pytest.approx(float(np.log(50)))          # a uniform body: every code as likely
    assert run.calls == [(27, True)] and run.n_own == 0   # nothing of its own is below 28, so nothing was written


def test_own_codes_sit_in_the_hole_from_28_to_k_minus_one_and_nowhere_else(monkeypatch):
    run = own_run(monkeypatch, one=True)
    with torch.no_grad():                                 # the body's code at levels 28 to 31 is the level plus 7
        for j in range(27, 31):
            run.model.theta[j, (j + 8) % 50] = 1.0
    run.own_frac = 1.0
    W.Run.teach_one(run, lesson(run), 32, ())
    given = run.sums[-1]                                  # the codes the lesson's forward read
    for lv in range(1, 49):
        row = given[lv - 1][0]
        want = (lv + 7) % 50 if 28 <= lv <= 31 else lv
        assert (row[4:12] == want).all(), lv
        assert (torch.cat([row[:4], row[12:]]) == lv).all(), lv
    assert len(run.calls) == 4 + 1 and run.n_own == 1     # levels 28 to 31 rolled out, then the lesson's forward


def test_own_codes_are_made_level_by_level_over_its_own(monkeypatch):
    run = own_run(monkeypatch, one=True)

    def logits(model, head, soft, way, ctx, hole, rows, j):   # the body answers from what is below it
        run.calls.append((j, torch.is_grad_enabled()))
        run.holes.append(float(hole[0, 0]))
        code = (hole.long()[:, :1] + 3) % 50
        out = torch.zeros(hole.shape[0], len(rows), 50)
        return out.scatter(-1, code.expand(hole.shape[0], len(rows))[..., None], 1.0)

    monkeypatch.setattr(W.P1, "code_logits", logits)
    run.own_frac = 1.0
    W.Run.teach_one(run, lesson(run), 30, ())
    given = run.sums[-1]
    below_28 = sum(range(1, 28))                           # 378
    own_28 = (below_28 + 3) % 50                           # 31
    own_29 = (below_28 + own_28 + 3) % 50                  # 12: read over ITS 28, not the teacher's (that gives 9)
    assert (given[27][0, 4:12] == own_28).all()
    assert (given[28][0, 4:12] == own_29).all() and own_29 != (below_28 + 28 + 3) % 50
    assert run.holes[-1] == 31.0                          # the lesson's forward reads the hole as TOKENS over its own 28 and 29:
    #                                                        378 + 31 + 12 = 421, and 421 mod 50, plus 10, is 31


def test_the_labels_are_the_teachers_codes_clean_in_an_own_lesson_too(monkeypatch):
    run = own_run(monkeypatch, one=True)
    run.own_frac = 1.0
    seen = []
    real = W.P1.lesson_loss
    monkeypatch.setattr(W.P1, "lesson_loss", lambda scores, target: (seen.append(target.clone()), real(scores, target))[1])
    W.Run.teach_one(run, lesson(run), 32, ())
    assert (seen[0] == 32).all()


def test_the_rollouts_read_without_gradient_and_the_lesson_keeps_one_forward_with_it(monkeypatch):
    run = own_run(monkeypatch, one=True)
    run.own_frac = 1.0
    loss = W.Run.teach_one(run, lesson(run), 33, ())
    assert [g for _, g in run.calls] == [False] * 5 + [True]
    loss.backward()
    assert run.model.theta.grad is not None and bool(torch.isfinite(run.model.theta.grad).all())
    assert run.modes[-1] == "train" and run.model.training


def test_the_rollouts_calls_are_the_judges_own_calls_in_the_judges_order(monkeypatch):
    run = own_run(monkeypatch)
    names = []
    def spy(name, real):                                         # every call to one of the four readings is written down
        def inner(*a, **k):
            names.append(name)
            return real(*a, **k)
        return inner

    for fn in ("cum_latent", "hole_input", "unit_rows", "code_logits"):
        monkeypatch.setattr(W.P1, fn, spy(fn, getattr(W.P1, fn)))
    W.Run.free_write(run)                                 # the judge's walk, two batches of its six pages
    judge = [n for n in names if n in ("cum_latent", "hole_input", "unit_rows", "code_logits")]
    names.clear()
    cl = W.TG.split_codes(run.bank_judge, run.levels)
    OC.write_own(run, [c[:1].clone() for c in cl], 41, torch.as_tensor(run.judge_contexts()[:1]), run.judge_span)
    one = ["cum_latent", "hole_input", "unit_rows", "code_logits"]
    assert judge[:4 * 13] == one * 13 and names == one * 13


def test_the_body_is_quiet_while_it_writes_and_training_after_even_if_a_reading_raises(monkeypatch):
    run = own_run(monkeypatch)
    cl = W.TG.split_codes(run.bank_judge, run.levels)
    ctx, span = torch.as_tensor(run.judge_contexts()[:1]), run.judge_span
    OC.write_own(run, [c[:1].clone() for c in cl], 30, ctx, span)
    assert run.modes == ["eval", "train"] and run.model.training
    run.model.training = False                            # a body already quiet is left quiet, and not woken
    run.modes.clear()
    OC.write_own(run, [c[:1].clone() for c in cl], 30, ctx, span)
    assert run.modes == ["eval"] and not run.model.training

    def broken(*a, **k):
        raise RuntimeError("a reading failed")

    monkeypatch.setattr(W.Run, "score_level", broken)
    run.model.training = True
    with pytest.raises(RuntimeError):
        OC.write_own(run, [c[:1].clone() for c in cl], 30, ctx, span)
    assert run.modes[-2:] == ["eval", "train"] and run.model.training


def test_own_lessons_come_at_the_share_over_many_draws():
    torch.manual_seed(11)
    n = sum(OC.draw() < 0.125 for _ in range(4000))
    assert abs(n / 4000 - 0.125) < 0.03


def test_a_bad_share_or_weight_is_refused_and_the_two_disturbances_do_not_mix():
    for bad in ("-0.1", "1.5", "abc", ""):
        with pytest.raises(ArgumentTypeError):
            OC.share(bad)
    assert OC.share("0") == 0.0 and OC.share("0.125") == 0.125 and OC.share("1") == 1.0
    assert OC.weight("calib") == (True, 0.0)
    assert OC.weight("0.5") == (False, 0.5) and OC.weight("0") == (False, 0.0)
    for bad in ("-1", "lots", ""):
        with pytest.raises(ArgumentTypeError):
            OC.weight(bad)
    OC.check_together(0.125, False)
    OC.check_together(0.0, True)
    OC.check_together(0.0, False, True)
    with pytest.raises(SystemExit):
        OC.check_together(0.125, True)
    with pytest.raises(SystemExit):
        OC.check_together(0.125, False, True)          # with the one-pass lesson, refused too


# ---------------------------------------------------------------- the reward and its weight

def test_the_reward_pulls_toward_a_sample_that_reads_above_the_baseline_and_from_one_below():
    logp = torch.zeros(1, 2, 50, requires_grad=True)
    OC.reward(logp, torch.tensor([[3, 4]]), 30.0, 20.0).backward()
    assert logp.grad[0, 0, 3] < 0 and logp.grad[0, 1, 4] < 0      # down the loss is up the log-probability
    assert float(torch.abs(logp.grad).sum()) == pytest.approx(10.0)
    logp = torch.zeros(1, 2, 50, requires_grad=True)
    OC.reward(logp, torch.tensor([[3, 4]]), 10.0, 20.0).backward()
    assert logp.grad[0, 0, 3] > 0 and logp.grad[0, 1, 4] > 0


def test_the_baseline_is_a_running_mean_that_starts_from_what_was_measured():
    assert OC.new_base(20.0, 100, 30.0) == pytest.approx(20.0 + 10.0 / 101)
    assert OC.new_base(20.0, 0, 30.0) == pytest.approx(30.0)


def test_with_the_weight_at_zero_an_own_lesson_is_the_teacher_term_alone(monkeypatch):
    run = own_run(monkeypatch, one=True)
    run.own_frac = 1.0
    torch.manual_seed(4)
    a = float(W.Run.teach_one(run, lesson(run), 33, ()))
    assert len(run.calls) == 5 + 1 and run._own_parts is None
    run.calls.clear()
    run.own_reward = 0.0
    torch.manual_seed(4)
    assert float(W.Run.teach_one(run, lesson(run), 33, ())) == a


@pytest.mark.parametrize("k", [29, 33, 40])
def test_with_the_reward_on_the_lesson_reads_thirteen_times_and_keeps_one_gradient(monkeypatch, k):
    run = own_run(monkeypatch, one=True)
    run.own_frac, run.own_reward, run.own_base = 1.0, 3.0, -10.0      # a baseline the reading cannot tie: the term is never zero
    loss = W.Run.teach_one(run, lesson(run), k, ())
    assert len(run.calls) == 13
    assert [g for _, g in run.calls].count(True) == 1
    assert [g for _, g in run.calls].index(True) == k - 28          # the forward comes after the rollout, before the tail
    teacher, term = run._own_parts
    assert float(loss) == pytest.approx(float(teacher) + 3.0 * float(term))
    assert run.n_reward == 101                                       # the lesson moved the baseline once
    drawn = [int(s) for s in run._own_sample]                        # the reading by hand: below the sample the sum is 378,
    right = sum(1 for j, s in enumerate(drawn) if (28 + s) % 50 == 4 + j)   # so unit j reads 10 + (28 + s) mod 50; page 0's
    assert len(drawn) == 8 and run._own_r == pytest.approx(12.5 * right)    # hole holds 14 to 21, right when that is 4 + j


def test_the_calibration_measures_the_two_pulls_and_sets_the_weight_and_the_baseline(monkeypatch):
    run = own_run(monkeypatch)
    run.own_frac, run.n, run.own_reward_calib, run.own_weight_value = 0.125, 40, True, None
    out = W.Run.own_calibrate(run)
    assert out["lessons"] == 36                                      # 12 judge pages, three levels each
    assert out["g_teacher"] > 0 and out["g_reward"] > 0
    assert out["g_reward"] > out["g_teacher"]                     # in this fake the reward's lever is the advantage 10.69, the teacher's 1
    assert run.own_weight_value == pytest.approx(out["g_teacher"] / out["g_reward"], rel=1e-4)
    assert W.Run.own_weight(run) == pytest.approx(out["weight"], abs=1e-6)   # what a lesson will use is what was measured
    assert run.own_base == pytest.approx(out["R_mean"], abs=0.006) and run.n == 40
    assert run.model.training and run.modes[-1] == "train"
    assert run.n_reward == 100 and run.n_own == 0 and run.own_frac == 0.125   # it teaches nothing, counts nothing, changes no share
    assert run.own_calibrated                                   # and says it was read: once, not at every judge


# ---------------------------------------------------------------- the judge's readings

def test_the_trust_needs_99_of_100_units():
    assert OC.trusted(99.0) and not OC.trusted(98.99)


def test_own_readings_trust_the_two_roads_and_count_the_ceiling_row_by_hand(monkeypatch):
    run = own_run(monkeypatch)                                       # 12 pages, the judge reads every second one
    handed, seen, real = [], [], W.Run.read_pct

    def spy(self, codes, k, want, span):                             # what the reading is handed, kept: on the card the
        handed.append(want)                                          # truth must be a tensor on the run's device (the first
        seen.append(codes[OC.FIRST][0, 4:12].clone())                # smoke died on a numpy slice: two devices); and the
        return real(self, codes, k, want, span)                      # codes: whose road each reading was given

    monkeypatch.setattr(W.Run, "read_pct", spy)
    with torch.no_grad():
        run.model.theta[27, 6] = 1.0                                 # the body's level 28 is code 6; every other level, 0
    run.own_frac, run.n, run.n_own = 0.125, 40, 5
    out = W.Run.own_readings(run, {"own_tokens_right": 21.29})
    assert len(handed) == 12 and all(torch.is_tensor(w) and w.device.type == run.dev.type and w.dtype == torch.int64
                                     for w in handed)                   # six single roads and six ceiling rows
    assert all(bool((c == 0).all()) for c in seen[0::2])           # a single road is read on its OWN level 29: code 0
    assert all(bool((c == 29).all()) for c in seen[1::2])          # a ceiling row on the TEACHER'S level 29: code 29
    assert out["trust_pct"] == 100.0 and out["trusted"] is True
    # the ceiling: its level 28 (6) and the teacher's from 29 to 40: the sum is 798, the token 58; only page 6
    # holds a 58 in its hole (one of eight), and the judge reads six pages: 12.5 / 6
    assert out["ceiling"] == pytest.approx(2.08, abs=0.006)
    assert (out["lessons_own"], out["lessons"]) == (5, 40)
    roads = out["roads"]                                       # B (the owner, 11 Dec): the trust split by level
    assert roads["levels"] == list(range(28, 41))
    assert roads["walk_against_single"] == [[48, 48]] * 13     # six pages, eight hole units a level: all equal
    assert roads["walk_against_same_batch"] == [[48, 48]] * 13 and roads["single_again"] == [[48, 48]] * 13
    assert roads["pct"]["walk_against_single"] == 100.0 and roads["pct"]["walk_against_same_batch"] == 100.0
    assert roads["pct"]["single_again"] == 100.0
    assert len(roads["single_free_by_page"]) == 6 and roads["pct"]["single_free"] == pytest.approx(
        float(np.mean(roads["single_free_by_page"])), abs=0.01)


def test_agree_levels_and_plus_count_a_level_at_a_time_by_hand():
    a, b = torch.tensor([0, 1, 2]), torch.tensor([0, 1, 2, 3])
    units = [a, b, a, b, a, b, a, b, a, b, a, b, a]           # thirteen levels: three units, then four, and so on
    mine = [torch.zeros(1, 4, dtype=torch.long) for _ in range(48)]
    walk = [torch.zeros(1, 4, dtype=torch.long) for _ in range(48)]
    for lv in range(28, 41):
        mine[lv - 1][0, :3] = torch.arange(3) + lv
        walk[lv - 1][0, :3] = torch.arange(3) + lv
    mine[27][0, 0] = 5                                        # level 28: one of its three units differs
    walk[28][0, 3] = 9                                        # level 29 is read on its first three units only: not seen
    rows = OC.agree_levels(mine, walk, units)
    assert rows == [[2, 3], [3, 4], [3, 3], [4, 4], [3, 3], [4, 4], [3, 3], [4, 4], [3, 3], [4, 4], [3, 3], [4, 4], [3, 3]]
    assert OC.agree(mine, walk, units) == (43, 45)            # the same count as one pair of numbers
    assert OC.pct(rows) == 95.56                                 # rounded to two decimals, as the row carries it
    zero = [[0, 0] for _ in units]
    assert OC.plus(zero, rows) == rows and OC.plus(rows, rows) == [[2 * r, 2 * n] for r, n in rows]
    with pytest.raises(ValueError):
        OC.plus(rows, rows[:-1])
    keep = OC.Keeper()                                         # what the walk keeps: four pages, then two
    keep.keep(slice(0, 4), None, None, None, [torch.arange(16).reshape(4, 4)] * 2)
    keep.keep(slice(4, 6), None, None, None, [torch.arange(8).reshape(2, 4)] * 2)
    assert keep.codes_of_batch(5)[0] == slice(4, 6) and keep.codes_of_batch(2)[1][0].shape[0] == 4
    want5 = [torch.arange(8).reshape(2, 4)[1:2]] * 2
    assert all(bool((a == b).all()) for a, b in zip(keep.codes_of(5), want5))   # page 5 is the second row of that batch
    with pytest.raises(IndexError):
        keep.codes_of_batch(9)


def test_the_roads_block_tells_a_batch_shape_difference_from_a_road_difference(monkeypatch):
    run = own_run(monkeypatch)                                # 12 pages; the judge reads six, four at a time, then two
    with torch.no_grad():
        run.model.theta[27, 6] = 1.0
    real = W.Run.score_level

    def by_row(self, given, k, ctx, span):                    # a body whose code moves with the row it is read on
        own, conf, u = real(self, given, k, ctx, span)       # (what a difference of batch shape would move)
        return (own + torch.arange(own.shape[0], device=own.device)[:, None]) % 50, conf, u

    monkeypatch.setattr(W.Run, "score_level", by_row)        # the walk does not go through it: it stays as it was
    run.own_frac, run.n, run.n_own = 0.125, 40, 5
    pct = W.Run.own_readings(run, {"own_tokens_right": 21.29})["roads"]["pct"]
    assert pct["walk_against_single"] == 100.0 and pct["single_again"] == 100.0   # one page at a time: row 0, unmoved
    assert pct["walk_against_same_batch"] == pytest.approx(33.33)                 # four rows, then two: one of each equal
    assert pct["walk_against_single"] != pct["walk_against_same_batch"]           # the two readings can tell it apart


def test_a_road_that_does_not_repeat_itself_is_seen_by_the_again_reading(monkeypatch):
    run = own_run(monkeypatch)
    with torch.no_grad():
        run.model.theta[27, 6] = 1.0
    real, calls = W.Run.score_level, []

    def unsteady(self, given, k, ctx, span):                  # a body that answers differently every second time
        calls.append(k)                                       # it is asked: thirteen levels, so the second road
        own, conf, u = real(self, given, k, ctx, span)       # lands on the other answers at every level
        return (torch.full_like(own, 6 if k == 28 else 0) + len(calls) % 2) % 50, conf, u

    monkeypatch.setattr(W.Run, "score_level", unsteady)
    run.own_frac, run.n, run.n_own = 0.125, 40, 5
    pct = W.Run.own_readings(run, {"own_tokens_right": 21.29})["roads"]["pct"]
    assert pct["single_again"] == 0.0 and pct["walk_against_single"] not in (0.0, 100.0)


def test_with_the_switch_off_the_judges_row_does_not_carry_check_7_and_with_it_on_it_does(monkeypatch, tmp_path):
    run = own_run(monkeypatch)
    run.show = 0                                                 # the debugging flag --show, off
    assert "own" not in judged(run, tmp_path)
    run = own_run(monkeypatch)
    run.show, run.own_frac, run.n, run.n_own = 0, 0.125, 40, 5
    row = judged(run, tmp_path)
    assert row["own"]["trusted"] is True and row["own"]["lessons_own"] == 5
    run = own_run(monkeypatch)
    run.show, run.own_frac, run.n, run.n_own, run.own_reward_calib = 0, 0.125, 40, 5, True
    row = judged(run, tmp_path)                                  # the row carries the weight AS MEASURED, not as before
    assert row["own"]["weight"] == row["own"]["calibration"]["weight"]   # the codes are sampled, so the number moves
    assert 0.3 < row["own"]["weight"] < 0.4                              # a little from one reading to the next (0.330, 0.337)
    assert row["own"]["base"] == row["own"]["calibration"]["R_mean"]


# ---------------------------------------------------------------- what a break could have slipped past

def test_write_own_leaves_the_list_it_was_given_alone(monkeypatch):
    run = own_run(monkeypatch, one=True)
    with torch.no_grad():
        run.model.theta[27, 9] = 1.0                                 # the body's level 28 is code 9; level 29, code 0
    given = [torch.full((1, 16), lv) for lv in range(1, 49)]
    before = [c.clone() for c in given]
    out = OC.write_own(run, given, 30, torch.zeros(1, 8, dtype=torch.int64), W.DT.Span(4, 12))
    assert all(bool((a == b).all()) for a, b in zip(given, before))
    assert (out[27][0, 4:12] == 9).all() and (out[28][0, 4:12] == 0).all()
    assert (out[26] == 27).all() and (out[29] == 30).all()           # the levels outside 28 and 29 are the teacher's


def test_agree_counts_every_level_not_only_the_first():
    units = [torch.arange(8)] * 13
    mine = [torch.zeros(1, 16, dtype=torch.long) for _ in range(48)]
    walk = [torch.zeros(1, 16, dtype=torch.long) for _ in range(48)]
    walk[34][0, 4] = 1                                              # one code differs, at level 35
    assert OC.agree(mine, walk, units) == (103, 104)


def test_tokens_right_counts_the_hole_by_hand(monkeypatch):
    run = own_run(monkeypatch)
    codes = [torch.full((1, 16), lv) for lv in range(1, 49)]        # the teacher's: the sum is 820, the token 30
    assert OC.tokens_right(run, codes, run.judge_pages[10], W.DT.Span(4, 12)) == pytest.approx(12.5)   # its hole: 23 to 30
    assert OC.tokens_right(run, codes, run.judge_pages[2], W.DT.Span(4, 12)) == 0.0                   # the padding page
    assert OC.tokens_right(run, codes, run.judge_pages[0], W.DT.Span(4, 12)) == 0.0                   # its hole: 14 to 21


def test_the_reward_samples_the_bodys_codes_not_its_best_guess(monkeypatch):
    run = own_run(monkeypatch, one=True)
    with torch.no_grad():                                           # one code likelier than the rest, not certain
        run.model.theta[:, 7] = 1.0
    run.own_frac, run.own_reward, run.own_base = 1.0, 1.0, -10.0
    seen = set()
    torch.manual_seed(5)
    for _ in range(40):
        W.Run.teach_one(run, lesson(run), 33, ())
        seen.add(int(run._own_sample[0]))
    assert len(seen) > 1                                            # forty lessons, more than one code drawn


def test_under_calib_nothing_is_rewarded_before_its_weight_is_read(monkeypatch):
    run = own_run(monkeypatch, one=True)
    run.own_frac, run.own_reward_calib, run.own_weight_value = 1.0, True, None
    W.Run.teach_one(run, lesson(run), 33, ())
    assert len(run.calls) == 5 + 1 and run._own_parts is None      # the teacher's codes alone until the reading
    run.own_weight_value = 3.0
    assert W.Run.own_weight(run) == pytest.approx(3.0)             # the measured ratio after it


def test_a_clean_lesson_carries_no_reward_even_with_the_weight_on(monkeypatch):
    run = own_run(monkeypatch, one=True)
    run.own_reward = 1.0                                           # the weight on, the share off: nothing of its own, nothing to reward
    W.Run.teach_one(run, lesson(run), 33, ())
    assert run.calls == [(32, True)] and run._own_parts is None and run.n_reward == 100


def test_the_trust_fails_when_the_walk_and_the_lesson_disagree_by_hand(monkeypatch):
    run = own_run(monkeypatch)                                     # the body writes code 0; the walk says 0 everywhere but
    codes = [torch.full((6, 16), lv) for lv in range(1, 49)]        # level 30, where its hole says 7: 48 of 624 units differ
    for lv in range(28, 41):
        codes[lv - 1][:, 4:12] = 0
    codes[29][:, 4:12] = 7

    def walk(self, show=None):                                     # the judge's walk, as the keeper would have kept it
        show.choose([], [])
        show.keep(slice(0, 6), [], None, None, codes)

    monkeypatch.setattr(W.Run, "free_write", walk)
    out = W.Run.own_readings(run, {})
    assert out["trust_pct"] == pytest.approx(100.0 * 576 / 624, abs=0.01) and out["trusted"] is False
    assert out["ceiling"] == 0.0                                  # the walk's own 28 is 0 here: the sum is 792, the token 52, on no judged page


def test_the_two_flags_go_through_the_command_line_and_a_missing_flag_means_off(monkeypatch, tmp_path):
    init = inspect.getsource(W.Run.__init__)                         # the lines that copy the flags into the run are reached
    seen = []                                                       # by no unit test, so they are read here (the memorise flag's way)

    class Stub:
        def __init__(self, a):
            seen.append(a)

        def go(self):
            return 0

    monkeypatch.setattr(W, "Run", Stub)
    out = ["--out", str(tmp_path), "--no-mlflow"]
    assert W.main([*out, "--own-frac", "0.125", "--own-reward", "calib"]) == 0
    assert (seen[-1].own_frac, seen[-1].own_reward) == (0.125, (True, 0.0))
    W.main([*out, "--own-reward", "0.5"])
    assert (seen[-1].own_frac, seen[-1].own_reward) == (0.0, (False, 0.5))
    W.main(out)
    assert (seen[-1].own_frac, seen[-1].own_reward) == (0.0, (False, 0.0))   # off unless asked, bit for bit
    for bad in (["--own-frac", "1.5"], ["--own-frac", "x"], ["--own-reward", "-1"], ["--own-reward", "lots"]):
        with pytest.raises(SystemExit):
            W.main([*out, *bad])
    assert 'self.own_frac = float(getattr(a, "own_frac", 0.0))' in init               # by no unit test, so they are read here
    assert 'self.own_reward_calib, self.own_reward = getattr(a, "own_reward", (False, 0.0))' in init   # (the memorise flag's way)


def test_the_weight_is_measured_at_the_start_of_a_training_loop_before_the_first_lesson(monkeypatch):
    run = own_run(monkeypatch)
    run.own_frac, run.own_reward_calib, run.own_reward = 0.125, False, 0.0
    assert W.Run.own_start(run) is None and not run.own_calibrated   # the reward not asked for: nothing to measure
    run.own_reward_calib = True
    out = W.Run.own_start(run)
    assert out["lessons"] == 36 and run.own_calibrated and W.Run.own_weight(run) > 0
    assert W.Run.own_start(run) is None                             # once: not again at every judge
    other = own_run(monkeypatch)
    other.own_frac, other.own_reward_calib = 0.0, True
    assert W.Run.own_start(other) is None                           # the share off: nothing of its own to reward
    loop = inspect.getsource(W.Run.loop)                            # and BEFORE the first lesson is taken: a training run
    assert loop.index("self.own_start()") < loop.index("while self.step < max_steps")   # has no judge at the step it resumes from
