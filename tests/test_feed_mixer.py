"""Stage S3 (scripts/writer_exp/feed_mixer.py): the mixer's rules R1 to R4, d(step), the three brakes, D1 to D4.

Every test injects a fault or checks against a hand value or a record the test keeps itself: the hand values of
the curve are worked out on paper in HAND below; the bags are checked against the test's own lists of draws, also
after a resume from a saved state in the middle of a bag; the brakes are driven through written lists of
(step, loss, gain) and the state and difficulty after every call are read against the list; the shares are checked
against hand values and the sum rule; choose() is checked against the test's own served counts, with a Rust
reader that answers False until a clock has passed (A6); the disturbances against their rates at d = 0, 1/2 and 1.
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.writer_exp import feed_mixer as FM  # noqa: E402
from scripts.writer_exp import feed_types as FT  # noqa: E402

THIRD = 1 / 3
# d(step) by hand (plan section 7): rise = 3t² - 2t³ with t = (step - 400) / 1,600 capped at 1, d = cut(0.9 x rise
# + 0.2 x sin(2 pi (step - 400) / 300)).
#   400   t = 0        -> 0
#   800   t = 1/4: rise 3/16 - 2/64 = 0.15625 -> 0.140625; sin(2 pi x 800/300) = sin(8 pi/3) = +0.866 -> +0.173 -> 0.314
#         (a straight rise would give 0.225 + 0.173 = 0.398: this line tells the smooth step from a line)
# 1000   t = 3/8: rise 27/64 - 54/512 = 0.31640625 -> 0.284765625; sin(4 pi) = 0 -> 0.285   (a line: 0.3375)
# 1200   t = 1/2: rise 1/2 -> 0.45; sin(16 pi/3) = sin(4 pi/3) = -0.866 -> -0.173 -> 0.277
# 1400   t = 5/8: rise 75/64 - 250/512 = 0.68359375 -> 0.615234375; sin(20 pi/3) = sin(2 pi/3) = +0.866 -> 0.788
# 1600   t = 3/4: rise 27/16 - 54/64 = 0.84375 -> 0.759375; sin(8 pi) = 0 -> 0.759   (a line: 0.675)
# 2000   t = 1: 0.9 + 0.2 x sin(32 pi/3) = 0.9 + 0.173 = 1.073, cut -> 1.000
# 2050   0.9 + 0.2 x sin(11 pi) = 0.900;   2075  0.9 + 0.2 x sin(11 pi + pi/6) = 0.9 - 0.1 = 0.800
HAND = {400: 0.000, 800: 0.314, 1000: 0.285, 1200: 0.277, 1400: 0.788, 1600: 0.759,
        2000: 1.000, 2050: 0.900, 2075: 0.800}


def all_stock(rows: int) -> dict:
    """Every (language, source) with the same rows left."""
    return {(lang, source): rows for lang in FT.LANGS for source in FT.SOURCES}


def always_ready(lang, source) -> bool:
    """have() when every reservoir holds a row."""
    return True


def drive(m, rows):
    """brake() through a written list of (step, loss, gain); the test reads (step, state, difficulty) back."""
    return [(step, m.brake(step, loss, gain), m.d_at(step)) for step, loss, gain in rows]


def assert_plain(x, where: str = "state") -> None:
    """Plain Python only: dict, list, str, int, float, bool, None; no tuple, no set, no numpy."""
    assert isinstance(x, (dict, list, str, int, float, bool, type(None))), where
    if isinstance(x, dict):
        for key, value in x.items():
            assert isinstance(key, str), where
            assert_plain(value, f"{where}.{key}")
    if isinstance(x, list):
        for i, value in enumerate(x):
            assert_plain(value, f"{where}[{i}]")


def run_speed_world(rate: float, start_rows: float, lessons: int = 3000):
    """A6's world: a lesson takes 0.55 s (the plan's pace), Rust's reader delivers `rate` rows a second and
    have() answers False for Rust until a whole row has arrived; the test keeps its own served counts."""
    m = FM.Mixer(seed=5)
    rng = random.Random(5)
    rows = [start_rows]
    served = Counter()
    behind_quota = []

    def have(lang, source):
        return lang != "rust" or rows[0] >= 1

    for n in range(lessons):
        pick = m.choose(have, all_stock(10 ** 6), {}, rng)
        assert pick is not None, n
        served[pick[0]] += 1
        if pick[0] == "rust":
            rows[0] -= 1
        rows[0] += 0.55 * rate
        behind_quota.append(max(abs(c - (n + 1) * THIRD) for c in served.values()))
    return m, served, max(behind_quota)


# -- A8, A9: the bags -------------------------------------------------------------------------------------


def test_a8_level_bag_each_level_once_in_48_shuffled_and_so_after_a_resume():
    m = FM.Mixer(seed=3)
    rng = random.Random(3)
    draws = [m.level(rng) for _ in range(5000)]
    bags = [draws[i:i + 48] for i in range(0, 4801, 48)]
    assert all(sorted(bag) == list(FT.LEVELS) for bag in bags)       # the test's own count, bag by bag
    assert bags[0] != list(FT.LEVELS) and bags[0] != bags[1]            # shuffled, and not the same twice

    # resume 17 draws into the 21st bag: the saved bag and position must finish that bag with the rule intact
    r = FM.Mixer(seed=3)
    rng2 = random.Random(3)
    taken = [r.level(rng2) for _ in range(20 * 48 + 17)][20 * 48:]    # what the first run drew from bag 21
    again = FM.Mixer(seed=99)
    again.load(json.loads(json.dumps(r.state())))
    rest = [again.level(random.Random(123)) for _ in range(31 + 96)]  # a fresh rng: the bag is in the state
    assert sorted(taken + rest[:31]) == list(FT.LEVELS)
    assert sorted(rest[31:79]) == list(FT.LEVELS)
    assert sorted(rest[79:127]) == list(FT.LEVELS)


def test_a9_hole_bag_each_of_the_four_once_in_every_four_lessons():
    m = FM.Mixer(seed=3)
    rng = random.Random(3)
    draws = [m.hole(rng) for _ in range(5000)]
    fours = [draws[i:i + 4] for i in range(0, 4997, 4)]
    assert all(sorted(four) == [64, 128, 256, 512] for four in fours)
    assert draws[:4] != [64, 128, 256, 512]                             # shuffled


# -- A10: the curve and the surprises ------------------------------------------------------------------------


def test_a10_the_curve_matches_the_hand_values_and_stays_inside_zero_to_one():
    for step, want in HAND.items():
        assert round(FM.d_formula(step), 3) == want, step
        assert round(FM.Mixer().d_formula(step), 3) == want, step
    ds = [FM.d_formula(step) for step in range(100_000)]
    assert min(ds) >= 0.0 and max(ds) <= 1.0
    assert max(ds) == 1.0 and FM.d_formula(0) == 0.0 and FM.d_formula(400) == 0.0 and FM.d_formula(401) > 0.0
    # the wave's bottom on the plateau: 0.9 - 0.2, by hand; its tops touch 1.0 once the ramp has passed 0.8
    assert min(ds[2000:10000]) == pytest.approx(0.7, abs=1e-9)
    assert max(ds[1600:2000]) == 1.0


def test_a10_surprises_are_five_percent_after_the_clean_steps_and_none_before():
    m = FM.Mixer(seed=1)
    rng = random.Random(1)
    before = [m.disturbances(step, 10, "F1", rng) for step in range(0, 401)]
    assert not any(x[1] for x in before)
    after = [m.disturbances(step, 10, "F1", rng) for step in range(401, 401 + 20_000)]
    rate = sum(x[1] for x in after) / len(after)
    assert abs(rate - 0.05) <= 0.1                                      # the plan's tolerance
    assert abs(rate - 0.05) <= 0.01                                      # what 20,000 draws allow
    assert all(x[0] == 1.0 for x in after if x[1])                       # a surprise is drawn at d = 1
    assert all(x[0] == pytest.approx(FM.d_formula(step)) for step, x in zip(range(401, 401 + 20_000), after) if not x[1])


# -- A11 to A13: the brakes -------------------------------------------------------------------------------------


def lines_of(plan, stop: int = 3400, base: float = 1.0):
    """(step, loss, None) for every line from step 20 to `stop`; plan = [(from_step, to_step, loss), ...], base elsewhere."""
    def loss_at(step):
        return next((x for lo, hi, x in plan if lo <= step <= hi), base)
    return [(step, loss_at(step), None) for step in range(20, stop + 1, 20)]


def test_a11_one_costly_line_moves_nothing_a_jump_of_two_checks_backs_the_ramp_and_holds_two_checks():
    """The brake compares the last 200 steps with the 200 before them (9 December: one line's loss moves with the
    levels it drew, so a line is compared with no line). One costly line is nothing. A jump that stays is one
    hard check (nothing moves); the second takes the ramp back by 0.2 and holds it for two checks; when the
    cost is back the ramp runs on from where it stopped, 400 steps behind."""
    m = FM.Mixer(surprise_rate=0.0)
    fresh = FM.Mixer(surprise_rate=0.0)
    got = drive(m, lines_of([(1400, 1400, 3.0), (1760, 2240, 3.0)], stop=2600))
    state = {step: s for step, s, _ in got}
    assert (state[1200], state[1400], state[1800]) == ("run", "run", "run")    # the spike, and the first hard check: nothing moves
    assert (state[2000], state[2200], state[2400], state[2600]) == ("back", "hold", "hold", "run")
    d = {step: value for step, _, value in got}
    assert d[1400] == pytest.approx(0.788, abs=1e-3) == fresh.d_at(1400)    # the spike moved nothing
    assert d[1800] == pytest.approx(fresh.d_at(1800))                       # one hard check moves nothing
    assert d[2000] == pytest.approx(fresh.d_at(2000) - 0.2) == pytest.approx(0.8, abs=1e-3)
    assert d[2200] == pytest.approx(0.8, abs=1e-3) and d[2400] == pytest.approx(0.8, abs=1e-3)    # held: no further back
    assert d[2600] == pytest.approx(0.7, abs=1e-3) and m.state()["offset"] == pytest.approx(-0.2)
    assert m.disturbances(2600, 10, "F1", random.Random(0))[0] == pytest.approx(0.7, abs=1e-3)    # the lesson sees it


def test_a14_the_ramp_climbs_back_to_its_curve_three_calm_checks_after_a_back():
    """The owner's rule of 9 December: the ramp has to climb up and climb down. A jump that goes away takes the
    ramp back by 0.2 (two checks held). Three calm checks later (600 steps in which no 200 steps cost over 1.5
    times the 200 before them) it climbs back by 0.2 and holds two checks there. One climb undoes one back, and
    the ramp never stands above its own curve."""
    m = FM.Mixer(surprise_rate=0.0)
    fresh = FM.Mixer(surprise_rate=0.0)
    got = drive(m, lines_of([(1760, 2240, 3.0)], stop=3200))
    state = {step: s for step, s, _ in got}
    assert (state[2000], state[2200], state[2400], state[2600]) == ("back", "hold", "hold", "run")
    assert (state[2800], state[3000], state[3200]) == ("climb", "hold", "hold")
    assert state[2780] == "run" and state[3180] == "hold"
    d = {step: value for step, _, value in got}
    assert m.state()["offset"] == 0.0                                            # back on its curve, not above it
    assert d[2780] == pytest.approx(fresh.d_at(2780 - 400) - 0.2, abs=1e-6)      # the clock 400 steps behind, less one back
    assert d[2800] == pytest.approx(fresh.d_at(2400), abs=1e-6)                  # the climb gives back exactly the 0.2
    assert d[3000] == pytest.approx(d[2800], abs=1e-6) and d[3200] == pytest.approx(d[2800], abs=1e-6)   # held there


def test_a15_a_wall_gives_up_nothing_climbs_until_the_cost_is_back_then_it_climbs_again():
    """A jump that stays is a wall: back, two checks held, give-up at the fifth hard check. Nothing climbs while the
    brake has given up (every lesson is drawn at d = 0). When the easy lessons bring the cost back the ramp runs
    with its offset of -0.2, and climbs back by 0.2 three calm checks later."""
    m = FM.Mixer()
    got = drive(m, lines_of([(2020, 3000, 5.0)], stop=4200))
    state = {step: s for step, s, _ in got}
    assert (state[2400], state[3000], state[3200], state[3400], state[3600]) == ("back", "gave_up", "run", "run", "run")
    assert (state[3800], state[4000], state[4200]) == ("climb", "hold", "hold")
    d = {step: value for step, _, value in got}
    assert state[3180] == "gave_up" and d[3180] == 0.0                            # no climb out of a give-up
    assert m.state()["offset"] == 0.0


def test_a16_no_climb_while_the_judges_are_flat_a_gain_lets_it_climb():
    """After a back, three flat judges in a row settle the score (plan 7.6 a): the ramp holds and does not climb,
    however calm the cost is. A judge that gains again ends the hold, and the ramp climbs back at that check."""
    rows = [(step, loss, 0.5 if step >= 3200 else 0.0) for step, loss, _ in lines_of([(1760, 2240, 3.0)], stop=3400)]
    m = FM.Mixer()
    state, offs = {}, {}
    for step, loss, gain in rows:
        state[step] = m.brake(step, loss, gain)
        if step in (3000, 3200):
            offs[step] = m.state()["offset"]
    assert (state[2000], state[2200], state[2400], state[2600], state[2800], state[3000]) == \
        ("back", "hold", "hold", "hold", "hold", "hold")
    assert offs[3000] == pytest.approx(-0.2) and state[3180] == "hold"           # calm for 600 steps: still no climb
    assert state[3200] == "climb" and offs[3200] == 0.0 and state[3400] == "hold"


def test_a17_two_backs_are_climbed_back_one_at_a_time():
    """Two walls in a row take the ramp to -0.4. It climbs back one step at a time, 0.2 each, 600 steps apart,
    and stops at its curve."""
    m = FM.Mixer()
    offs, states = {}, {}
    for step, loss, _ in lines_of([(2020, 2400, 5.0), (2840, 3400, 5.0)], stop=4800):
        states[step] = m.brake(step, loss, None)
        if step in (3800, 4200, 4800):
            offs[step] = m.state()["offset"]
    assert (states[2400], states[3200], states[4000], states[4600]) == ("back", "back", "climb", "climb")
    assert offs[3800] == pytest.approx(-0.4) and offs[4200] == pytest.approx(-0.2) and offs[4800] == 0.0
    assert max(offs.values()) <= 0.0
    # the same road through a checkpoint taken at 3,800 (two calm checks counted, the ramp at -0.4): the climb comes
    # at the same steps
    again, resumed = FM.Mixer(), FM.Mixer()
    for step, loss, _ in lines_of([(2020, 2400, 5.0), (2840, 3400, 5.0)], stop=3800):
        again.brake(step, loss, None)
    assert again.state()["calm_run"] == 2 and again.state()["offset"] == pytest.approx(-0.4)
    resumed.load(json.loads(json.dumps(again.state())))
    got = [resumed.brake(step, loss, None) for step, loss, _ in lines_of([], stop=4800) if step > 3800]
    assert got[9] == "climb" and got[39] == "climb" and resumed.state()["offset"] == 0.0     # steps 4,000 and 4,600


def test_a18_one_hard_check_starts_the_calm_count_over():
    """Three calm checks means three in a row. One hard check in between (the cost jumped, and the next check did
    not follow) starts the count over: the ramp does not climb on the heels of a jump."""
    m = FM.Mixer()
    got = drive(m, lines_of([(2020, 2400, 5.0), (2820, 3000, 3.0)], stop=3800))
    state = {step: s for step, s, _ in got}
    assert (state[2400], state[2800], state[3000], state[3200], state[3400], state[3600], state[3800]) == \
        ("back", "hold", "run", "run", "run", "climb", "hold")


def test_a12_a_flat_heldout_score_before_step_1000_never_holds():
    m = FM.Mixer()
    fresh = FM.Mixer()
    before = [m.brake(step, 1.0, 0.0) for step in range(20, 1001, 20)]   # a flat gain on all 50 lines
    assert set(before) == {"run"}
    after = [m.brake(step, 1.0, 0.0) for step in range(1020, 1601, 20)]
    assert after[-1] == "hold" and "hold" not in after[:-1]              # exactly the third check after 1,000
    frozen = m.d_at(1600)
    assert frozen == pytest.approx(0.759, abs=1e-3) and fresh.d_at(2000) == 1.0
    assert m.d_at(1700) == frozen and m.d_at(2000) == frozen               # the ramp holds: d stands still
    assert m.brake(2200, 1.0, 0.5) == "run"                               # a real gain ends the hold
    assert m.d_at(2200) == pytest.approx(frozen)                          # no jump where it stopped
    assert m.d_at(2400) == pytest.approx(0.688, abs=1e-3)                 # curve(1800): 2,400 less the 600 held


def test_a13_five_hard_checks_give_up_and_d_stays_zero_until_the_cost_is_back():
    """A jump that stays: hard 1 (nothing moves), hard 2 takes the ramp back, 3 and 4 hold, 5 gives up and d is 0.
    The give-up ends at a check where the last 200 steps cost under 1.2 times the window before the jump: 1.3 is
    not under 1.2, 1.19 is. While given up every lesson is drawn at d = 0, surprise or not."""
    m = FM.Mixer()
    rows = lines_of([(2020, 3000, 5.0), (3020, 3200, 1.3), (3220, 3400, 1.19)], stop=3400)
    want = {2200: "run", 2400: "back", 2600: "hold", 2800: "hold", 3000: "gave_up", 3200: "gave_up", 3400: "run"}
    got = drive(m, rows)
    state = {step: s for step, s, _ in got}
    assert state[1200] == "run" and all(state[step] == wanted for step, wanted in want.items())
    assert state[3020] == "gave_up" and state[3180] == "gave_up" and state[3380] == "gave_up"   # between the checks too
    assert m.losses[-11] == pytest.approx(1.3)                                  # a whole window of 1.3 was read at the 3,200 check
    d = {step: value for step, _, value in got}
    assert d[3000] == 0.0 and d[3020] == 0.0 and d[3200] == 0.0 and d[3380] == 0.0
    assert d[3400] == pytest.approx(0.8, abs=1e-3)     # the clock stood still from 2,600: curve(2,600) is cut at 1.0, less 0.2
    assert m.state()["hard_ref"] == pytest.approx(1.0)  # the window before the jump, not the lowest line
    m2 = FM.Mixer()
    for step, loss, _ in rows:
        if step < 3020:                                                       # the same history stopped after the give-up check
            m2.brake(step, loss, None)
    assert m2.state()["gave_up"] is True                       # the same history stopped after the give-up check
    assert m2.disturbances(2800, 10, "F1", random.Random(3))[0] == 0.0 and not m2.disturbances(2800, 10, "F1", random.Random(3))[1]


def test_the_brake_reads_only_after_two_whole_windows():
    m = FM.Mixer()
    for step in range(20, 400, 20):                                           # 19 lines: one short of two windows
        m.brake(step, 1.0, None)
    assert len(m.losses) == 19 and m.recent_loss() == pytest.approx(1.0)
    m.brake(400, 1.0, None)
    assert len(m.losses) == 20                                                # two windows of ten lines and no more
    for step in range(420, 1001, 20):
        m.brake(step, 2.0 if step % 40 else 1.0, None)
    assert len(m.losses) == 20 and m.recent_loss() == pytest.approx(1.5)       # the mean of the last ten lines only


def test_a_judge_step_reads_its_line_once():
    m = FM.Mixer()
    for step in range(20, 1001, 20):
        m.brake(step, 1.0, None)
    assert m.brake(1000, 9.0, 0.5) == "run"            # the trainer's second call at the same step: read once
    assert len(m.losses) == 20 and m.losses[-1] == 1.0 and m.seen_step == 1000    # two windows are kept
    assert m.recent_loss() == pytest.approx(1.0) and FM.Mixer().recent_loss() is None


def test_restart_ramp_starts_the_ramp_over_and_keeps_what_was_served():
    """The owner's word after a red line: the ramp starts over from this step. Every brake reading is forgotten;
    what the lessons were served is kept; d begins at 0 and rises again as at the start."""
    m = FM.Mixer()
    for step, loss, _ in lines_of([(2020, 3020, 5.0)], stop=3020):
        m.brake(step, loss, None)
    m._record("python", "pages", "F1")
    assert m.gave_up and m.offset < 0 and m.losses
    m.calm_run = 4
    m.restart_ramp(6620)
    s = m.state()
    assert s["gave_up"] is False and s["offset"] == 0.0 and s["losses"] == [] and s["hard_ref"] is None and s["calm_run"] == 0
    assert s["src"] == {"python|pages": 1}                             # the lessons served are kept
    assert m.d_at(6620) == 0.0 and m.d_at(6620 + 1600) == pytest.approx(1.0)    # 0 at the clean steps, 1.0 at its own step 2,000
    assert m.brake(6640, 4.0, None) == "run"                   # nothing to read before two windows
    assert m.disturbances(6640, 10, "F1", random.Random(0))[0] == pytest.approx(0.082, abs=1e-3)    # the curve's first rise, 20 steps in


def test_a_checkpoint_of_the_first_brake_loads_and_leaves_its_give_up_at_the_first_check():
    old = FM.Mixer()
    for step, loss, _ in lines_of([(2020, 3020, 5.0)], stop=3020):
        old.brake(step, loss, None)
    saved = old.state()
    for key in ("losses", "hard_ref", "seen_step", "calm_run"):            # what the first night's checkpoint holds
        del saved[key]
    m = FM.Mixer()
    m.load(saved)
    assert m.calm_run == 0                                                 # a count it never had starts at zero
    assert m.gave_up and m.losses == [] and m.hard_ref is None and m.d_at(3020) == 0.0
    assert m.brake(3040, 4.0, None) == "gave_up"                       # the brake reads at checks only
    assert m.brake(3200, 4.0, None) == "run"                           # no reference: out at once, whatever the loss
    assert m.d_at(3200) == pytest.approx(0.8, abs=1e-3)


# the 331 update lines of the first night (runs/writer_v1/train.jsonl, 9 December 2026, steps 20 to 6,620)
NIGHT1 = [9.875, 10.039, 7.987, 5.748, 5.647, 6.864, 6.941, 5.776, 4.76, 5.715, 4.123, 7.17, 5.386, 5.331, 5.406, 6.393, 5.621, 6.548, 6.435, 5.794, 5.895, 4.63, 6.63, 6.123, 6.194, 6.541, 5.544, 4.983, 6.086, 3.644, 5.151, 5.088, 5.0, 6.006, 5.953, 5.568, 5.309, 6.745, 5.716, 4.892, 5.253, 5.431, 6.224, 4.899, 5.885, 5.328, 4.471, 5.872, 4.714, 4.601, 3.857, 4.973, 5.596, 4.857, 5.434, 5.082, 6.29, 4.778, 3.398, 5.959, 5.014, 5.737, 3.986, 5.149, 5.208, 5.928, 5.221, 4.886, 4.575, 5.398, 5.812, 4.207, 5.055, 3.88, 5.708, 4.238, 5.277, 6.116, 4.409, 4.895, 5.693, 5.617, 4.962, 5.215, 4.153, 4.8, 4.965, 5.386, 4.984, 5.24, 5.563, 5.377, 4.385, 6.744, 3.632, 4.542, 5.039, 4.929, 4.827, 6.402, 4.994, 3.442, 4.826, 6.068, 4.655, 4.339, 6.119, 5.349, 4.364, 5.757, 4.243, 4.959, 6.08, 4.816, 5.185, 5.78, 3.839, 5.899, 5.302, 6.103, 4.964, 5.031, 4.95, 5.526, 4.703, 4.558, 3.549, 5.848, 5.098, 4.055, 4.065, 5.684, 4.815, 5.294, 4.166, 4.501, 3.78, 3.75, 7.349, 4.378, 4.371, 4.749, 5.028, 5.652, 5.198, 3.216, 4.502, 3.411, 4.525, 5.142, 5.663, 5.925, 5.478, 4.643, 3.899, 5.377, 5.152, 4.287, 5.485, 3.612, 4.978, 5.614, 4.563, 4.533, 4.244, 5.209, 4.992, 2.723, 3.859, 6.364, 5.108, 5.136, 5.103, 4.419, 3.446, 4.89, 4.362, 6.37, 4.926, 4.527, 3.179, 4.493, 5.085, 4.848, 4.08, 3.033, 4.946, 4.907, 4.651, 4.241, 4.715, 4.594, 4.449, 5.855, 5.146, 4.903, 4.281, 4.526, 4.12, 4.06, 4.461, 3.673, 4.143, 5.749, 4.574, 4.62, 3.947, 4.987, 4.264, 5.702, 4.432, 4.318, 5.95, 3.844, 5.029, 5.46, 5.72, 5.06, 4.308, 4.585, 3.883, 4.634, 3.812, 3.776, 4.079, 4.913, 3.201, 4.71, 3.325, 5.33, 4.271, 4.312, 4.938, 2.622, 4.655, 5.551, 4.653, 4.203, 4.751, 3.647, 3.605, 4.805, 5.184, 2.999, 4.742, 4.881, 4.67, 5.488, 4.04, 4.564, 4.478, 5.144, 4.806, 5.249, 3.79, 3.66, 3.838, 3.356, 4.263, 6.209, 5.519, 4.417, 4.324, 5.015, 1.136, 5.122, 4.579, 6.2, 5.166, 5.577, 4.836, 5.457, 5.239, 5.596, 3.13, 5.135, 3.944, 3.869, 3.067, 4.714, 3.711, 2.421, 4.785, 4.24, 4.238, 4.973, 2.853, 4.481, 5.659, 5.584, 3.708, 5.158, 4.518, 4.366, 3.389, 5.501, 4.402, 3.99, 2.948, 5.034, 3.777, 4.542, 5.426, 5.05, 3.97, 4.416, 4.141, 4.668, 3.649, 4.762, 4.363, 5.46, 3.903, 4.707, 5.34, 5.326, 4.744, 4.199, 4.984, 3.158, 5.479, 4.144, 3.106, 2.363, 5.467, 4.376, 5.63, 4.069, 4.161, 4.335, 3.672]


def test_the_first_nights_own_lines_are_one_healthy_run_and_a_collapse_still_stops_the_ramp():
    """The record of 9 December. The first brake read each line against the lowest line ever: 205 of these 331
    lines were "too hard", d was pushed to 0 by step 3,600, and the run stopped on RL-4 at step 6,620 while its
    judges were still climbing. Against the 200 steps before them the same lines are one healthy run. The same
    lines with a collapse (every loss doubled from step 4,000) give up 1,000 steps later and never recover; a
    rise of 30 percent is not a collapse."""
    def run(factor: float, from_step: int):
        m = FM.Mixer(surprise_rate=0.0)
        out = [m.brake(20 * (i + 1), x * (factor if 20 * (i + 1) >= from_step else 1.0), None) for i, x in enumerate(NIGHT1)]
        return m, out
    m, states = run(1.0, 0)
    assert len(NIGHT1) == 331 and set(states) == {"run"} and m.state()["offset"] == 0.0 and m.checks == 28
    assert m.d_at(6600) == pytest.approx(FM.d_formula(6600)) and m.d_at(6600) >= 0.5     # on its curve, not pushed to 0
    m, states = run(2.0, 4000)
    assert states.count("back") == 1 and m.state()["offset"] == pytest.approx(-0.2)
    assert (states.index("gave_up") + 1) * 20 == 5000                    # gave up 1,000 steps after the collapse began
    assert m.d_at(6600) == 0.0 and m.gave_up                               # the cost never came back
    m, states = run(1.3, 4000)
    assert set(states) == {"run"}





# -- R1 and R1b: the shares ------------------------------------------------------------------------------------


def test_stock_rule_hand_values():
    langs = FM.stock_rule({"rust": 6, "python": 150, "c": 150}, {"rust": THIRD, "python": THIRD, "c": THIRD})
    assert langs == pytest.approx({"rust": 0.019608, "python": 0.490196, "c": 0.490196}, abs=1e-6)  # 6/306, the rest split
    src = FM.dry_rule({"pages": 2000, "synthetic": 1000, "real": 0}, FM.SOURCE_SHARE)
    assert src == pytest.approx({"pages": 2 / 3, "synthetic": 1 / 3, "real": 0.0}, abs=1e-9)        # real's quarter by stock 2:1
    assert FM.dry_rule({"pages": 0, "synthetic": 0, "real": 0}, FM.SOURCE_SHARE) == FM.SOURCE_SHARE
    # a source with rows left keeps its share whatever its stock: only a dry one yields (R1b, not R1's cap)
    assert FM.dry_rule({"pages": 5, "synthetic": 900, "real": 95}, FM.SOURCE_SHARE) == pytest.approx(FM.SOURCE_SHARE)
    assert FM.dry_rule({"pages": 100, "synthetic": 0, "real": 300}, FM.SOURCE_SHARE) == pytest.approx(
        {"pages": 0.5625, "synthetic": 0.0, "real": 0.4375}, abs=1e-9)                                 # synthetic's quarter by stock 1:3


def test_r1_shares_follow_the_stock_by_at_most_two_points_a_reclock_and_sum_to_one():
    m = FM.Mixer()
    for _ in range(2000):
        shares = m.lang_shares(all_stock(100), {})
    assert shares == pytest.approx({lang: THIRD for lang in FT.LANGS}, abs=1e-9)
    # Rust's stock falls to 6 rows against 150 each for the others: by hand Rust can fill 6/306 = 1.96 % and the
    # others (1 - 0.0196) / 2 = 49.0 % each; it may take the shares 16 reclocks of 2 points to get there
    stock = {(lang, source): (2 if lang == "rust" else 50) for lang in FT.LANGS for source in FT.SOURCES}
    seen = [dict(shares)]
    for _ in range(1999):
        m.lang_shares(stock, {})
    assert m.share_calls == 3999 and m.shares == pytest.approx(seen[0], abs=1e-12)  # no reclock, no move
    m.lang_shares(stock, {})                                                     # the 4,000th lesson reclocks
    seen.append(dict(m.shares))
    for _ in range(40 * 2000):
        m.lang_shares(stock, {})
        if m.share_calls % 2000 == 0:
            seen.append(dict(m.shares))
    assert len(seen) == 42
    for before, after in zip(seen, seen[1:]):
        assert all(abs(after[lang] - before[lang]) <= 0.02 + 1e-9 for lang in FT.LANGS)
        assert sum(after.values()) == pytest.approx(1.0, abs=1e-9)
    last = seen[-1]
    assert abs(last["rust"] - 0.0196) < 0.0005                                  # about 2 %
    assert abs(last["python"] - 0.4902) < 0.0005 and abs(last["c"] - 0.4902) < 0.0005


def test_r1b_a_dry_source_yields_to_the_same_language_s_other_sources_only():
    stock = all_stock(1000)
    stock[("rust", "real")] = 0
    stock[("rust", "pages")] = 2000                                             # Rust keeps 3,000 rows
    m = FM.Mixer(seed=2)
    rng = random.Random(2)
    picks = [m.choose(always_ready, stock, {}, rng) for _ in range(6000)]
    assert [p for p in picks if p[:2] == ("rust", "real")] == []                 # a dry source never serves
    rust = Counter(p[1] for p in picks if p[0] == "rust")
    # by hand real's quarter goes to pages and synthetic by their stock, 2,000 and 1,000: pages 2/3, synthetic 1/3
    assert abs(rust["pages"] / sum(rust.values()) - 2 / 3) < 0.02
    assert abs(rust["synthetic"] / sum(rust.values()) - 1 / 3) < 0.02
    assert m.shares == pytest.approx({lang: THIRD for lang in FT.LANGS}, abs=1e-9)  # Python's share did not move
    # synthetic not ready either: Rust's lessons are F1 or F2 only, and Rust keeps its third of the lessons
    m2 = FM.Mixer(seed=2)
    rng2 = random.Random(2)
    have = lambda lang, source: not (lang == "rust" and source != "pages")  # noqa: E731
    picks2 = [m2.choose(have, stock, {}, rng2) for _ in range(3000)]
    rust2 = [p for p in picks2 if p[0] == "rust"]
    assert rust2 and {p[2] for p in rust2} <= {"F1", "F2"}
    assert abs(len(rust2) / 3000 - THIRD) < 0.01
    assert m2.shares["python"] == pytest.approx(THIRD, abs=1e-9)
    others = Counter(p[1] for p in picks2 if p[0] == "python")
    assert abs(others["real"] / sum(others.values()) - 0.25) < 0.02                 # Python's own mix is untouched


# -- choose: R1, R1b, R4 and A6 -------------------------------------------------------------------------------


def test_choose_never_three_in_a_row_and_within_one_lesson_of_a_third_with_every_source_ready():
    m = FM.Mixer(seed=4)
    rng = random.Random(4)
    picks = [m.choose(always_ready, all_stock(10 ** 6), {}, rng) for _ in range(5000)]
    langs = [p[0] for p in picks]
    assert not any(langs[i] == langs[i + 1] == langs[i + 2] for i in range(len(langs) - 2))
    served = Counter()
    for n, lang in enumerate(langs, 1):
        served[lang] += 1
        assert max(abs(c - n * THIRD) for c in served.values()) <= 1
    assert sum(m.state()["src"].values()) == 5000
    src = Counter(p[1] for p in picks)
    assert abs(src["pages"] / 5000 - 0.5) < 0.01
    assert abs(src["synthetic"] / 5000 - 0.25) < 0.01 and abs(src["real"] / 5000 - 0.25) < 0.01
    forms = Counter(p[2] for p in picks)
    assert all(abs(forms[f] / 5000 - 0.25) < 0.01 for f in FT.FORMS)
    assert {p[2] for p in picks if p[1] == "pages"} == {"F1", "F2"}
    assert {p[2] for p in picks if p[1] != "pages"} == {"F3", "F4"}


def test_choose_never_a_third_lesson_in_a_row_even_when_that_language_is_furthest_behind():
    m = FM.Mixer(seed=8)
    rng = random.Random(8)
    shares = {"rust": 0.9, "python": 0.05, "c": 0.05}
    saved = m.state()
    saved["shares"] = dict(shares)                                           # a checkpoint with Rust far behind
    m.load(saved)
    langs = [m.choose(always_ready, all_stock(10 ** 6), {}, rng)[0] for _ in range(300)]
    assert not any(langs[i] == langs[i + 1] == langs[i + 2] for i in range(298))
    # the test's own record: every time another language served right after two Rust lessons, Rust was by hand
    # the most behind its share (share minus served fraction), and the rule, not the deficit, made way
    served = Counter()
    guarded = 0
    for i, lang in enumerate(langs):
        if i >= 2 and lang != "rust" and langs[i - 1] == langs[i - 2] == "rust":
            behind = {other: shares[other] - served[other] / i for other in shares}
            assert max(behind, key=behind.get) == "rust"
            guarded += 1
        served[lang] += 1
    assert guarded >= 20 and langs[0] == "rust"
    assert langs.count("rust") >= 150                                           # it still catches up, two at a time


def test_a6_rust_at_one_row_a_second_holds_the_quota_with_zero_impatient_at_a_tenth_it_is_honest():
    m, served, worst = run_speed_world(rate=1.0, start_rows=1.0)              # the reader started before lesson 1
    assert worst <= 1.0
    assert m.state()["impatient"] == 0
    assert all(abs(c - 1000) <= 1 for c in served.values())
    m2, served2, _ = run_speed_world(rate=0.1, start_rows=0.0)
    assert m2.state()["impatient"] > 0                                          # honest, not hidden
    assert served2["rust"] < 999
    assert abs(served2["python"] - served2["c"]) <= 1                           # the others share Rust's lessons


def test_choose_answers_none_when_nothing_is_ready():
    m = FM.Mixer(seed=1)
    assert m.choose(lambda lang, source: False, all_stock(10), {}, random.Random(1)) is None
    assert m.choose(always_ready, {}, {}, random.Random(1)) is None                # stock 0 everywhere is dry
    assert m.state()["impatient"] == 0 and sum(m.state()["src"].values()) == 0


# -- state and resume ------------------------------------------------------------------------------------------


def test_state_round_trip_gives_the_same_next_ten_decisions_and_is_plain_python():
    a = FM.Mixer(seed=7)
    b = FM.Mixer(seed=7)
    rng = random.Random(7)
    stock = all_stock(1000)
    stock[("c", "real")] = 0
    for step in range(20, 1500, 20):
        a.brake(step, 1.0 if step < 1200 else 3.0, None)                      # a back at 1,400, holding since
    for _ in range(1000):
        a.level(rng)
        a.hole(rng)
        a.choose(always_ready, stock, {}, rng)
    saved = json.loads(json.dumps(a.state()))
    assert_plain(saved)
    b.load(saved)
    assert b.state() == saved

    def ten(m, seed):
        r = random.Random(seed)
        out = []
        for i in range(10):
            step = 1500 + 20 * i
            out.append((m.level(r), m.hole(r), m.choose(always_ready, stock, {}, r),
                        m.disturbances(step, 20, "F2", r), m.brake(step, 2.0, None)))
        return out

    assert ten(a, 11) == ten(b, 11)
    assert ten(a, 11) == ten(b, 11)                                           # and the decisions are the run's own


# -- D1 to D4 ----------------------------------------------------------------------------------------------------


def test_d1_to_d4_nothing_at_zero_the_rates_at_half_and_at_one():
    rng = random.Random(1)
    clean = FM.Mixer()
    for step in range(0, 401):
        assert clean.disturbances(step, 48, "F2", rng) == (0.0, False, (), False, False, 0.0)
    half = FM.Mixer(plateau=0.5, wave_height=0.0, surprise_rate=0.0)       # d = 0.5 exactly from step 2,000
    draws = [half.disturbances(3000, 48, "F2", rng) for _ in range(2000)]
    assert all(x[0] == 0.5 for x in draws)
    assert abs(sum(len(x[2]) for x in draws) / (2000 * 47) - 0.25) <= 0.02     # D1: d / 2 a level
    assert abs(sum(x[3] for x in draws) / 2000 - 0.5) <= 0.03                   # D2: probability d
    assert abs(sum(x[4] for x in draws) / 2000 - 0.5) <= 0.03                   # D3 (F2): probability d
    assert all(x[5] == 0.1 for x in draws)                                      # D4: 0.2 x d
    assert abs(sum(x[3] and x[4] for x in draws) / 2000 - 0.25) <= 0.04         # each drawn on its own
    full = FM.Mixer(plateau=1.0, wave_height=0.0, surprise_rate=0.0)       # d = 1 exactly
    draws = [full.disturbances(3000, 48, "F1", rng) for _ in range(2000)]
    assert all(x[0] == 1.0 and x[3] and not x[4] and x[5] == 0.2 for x in draws)
    assert abs(sum(len(x[2]) for x in draws) / (2000 * 47) - 0.5) <= 0.05      # about half the levels
    assert set(k for x in draws for k in x[2]) == set(range(1, 48))            # every level before k is a candidate
    assert full.disturbances(3000, 1, "F1", rng)[2] == ()                       # level 1 has nothing given before it
    assert set(full.disturbances(3000, 5, "F1", rng)[2]) <= {1, 2, 3, 4}
    vague = [full.disturbances(3000, 48, "F2", rng) for _ in range(200)]
    assert all(x[4] and x[0] == 1.0 for x in vague)                             # F2 at d = 1 is always vague, answer clean
    assert all(len(x) == 6 for x in vague)
    assert pytest.approx(FM.Mixer().d_at(2000)) == 1.0


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_same_seed_same_lessons(seed):
    """The same seed gives the same lessons: two mixers, two equal rngs, the same 200 decisions."""
    def run():
        m = FM.Mixer(seed=seed)
        r = random.Random(seed)
        return [(m.level(r), m.hole(r), m.choose(always_ready, all_stock(50), {}, r)) for _ in range(200)]
    assert run() == run()


def test_a_dropped_lesson_is_taken_back_so_the_shares_count_lessons_taught():
    """The card run of S8: C rows drop far more often than Python's; with decisions counted C had 25 percent of the
    lessons taught. Here every C row is dropped: C must keep being asked until its lessons equal the others'."""
    m = FM.Mixer(seed=1, levels=(28,))
    stock = {(lang, source): 10 ** 6 for lang in FT.LANGS for source in FT.SOURCES}
    taught = {lang: 0 for lang in FT.LANGS}
    decided = 0
    for i in range(300):
        lang, source, form = m.choose(lambda l, s: True, stock, {}, random.Random(i))
        decided += 1
        if lang == "c":
            m.unrecord(lang, source, form)
        else:
            taught[lang] += 1
    c = sum(v for k, v in m.src.items() if k.startswith("c|"))
    assert c == 0 and decided == 300                                  # nothing of C is kept
    assert taught["python"] >= 40 and abs(taught["python"] - taught["rust"]) <= 2     # the other two alternate
    m.unrecord("python", "pages", "F1")
    assert sum(v for k, v in m.src.items() if k.startswith("python|")) == taught["python"] - 1   # never below what was taught
