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


def test_a11_one_spike_does_not_move_the_ramp_two_in_a_row_back_it_and_hold_two_checks():
    m = FM.Mixer(surprise_rate=0.0)
    fresh = FM.Mixer(surprise_rate=0.0)
    rows = [(step, 1.0, None) for step in range(20, 1001, 20)]          # the best loss settles at 1.0, asleep
    rows += [(1020, 1.0, None), (1180, 1.0, None), (1200, 1.0, None),    # check: easy
             (1400, 3.0, None),                                           # check: ONE spike, three times the best
             (1420, 1.0, None), (1600, 1.0, None),                        # check: easy, the spike is forgotten
             (1800, 3.0, None),                                           # check: hard 1
             (2000, 3.0, None),                                           # check: hard 2 -> back by 0.2
             (2020, 1.0, None),                                           # holding
             (2200, 3.0, None),                                           # check: hard 3, held
             (2400, 3.0, None),                                           # check: hard 4, held
             (2420, 1.0, None),                                           # the hold is over
             (2600, 1.0, None),                                           # check: easy
             (2800, 3.0, None),                                           # check: hard 1
             (3000, 3.0, None)]                                           # check: hard 2 -> back again
    want = {1400: "run", 2000: "back", 2020: "hold", 2200: "hold", 2400: "hold", 2420: "run",
            2600: "run", 2800: "run", 3000: "back"}
    got = drive(m, rows)
    assert all(state == want.get(step, "run") for step, state, _ in got)
    d = {step: value for step, _, value in got}
    assert d[1400] == pytest.approx(0.788, abs=1e-3) == fresh.d_at(1400)   # the spike moved nothing
    assert d[2000] == pytest.approx(0.8, abs=1e-3) and d[2000] == pytest.approx(fresh.d_at(2000) - 0.2)
    assert d[2200] == pytest.approx(0.8, abs=1e-3) and d[2400] == pytest.approx(0.8, abs=1e-3)  # held: no further back
    assert d[2600] == pytest.approx(0.7, abs=1e-3)                           # the clock resumed 400 steps behind
    assert d[3000] == pytest.approx(0.6, abs=1e-3)                           # the second back: curve(2,600) = 1.000, less 0.4
    assert m.disturbances(3000, 10, "F1", random.Random(0))[0] == pytest.approx(0.6, abs=1e-3)  # the lesson sees it
    assert m.state()["offset"] == pytest.approx(-0.4)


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


def test_a13_five_hard_checks_give_up_and_d_stays_zero_until_the_loss_is_back():
    m = FM.Mixer()
    rows = [(step, 1.0, None) for step in range(20, 1001, 20)]
    rows += [(1020, 5.0, None), (1200, 5.0, None),    # hard 1
             (1400, 5.0, None),                       # hard 2 -> back, holds two checks
             (1600, 5.0, None), (1800, 5.0, None),    # hard 3 and 4: held
             (2000, 5.0, None),                       # hard 5 -> gave up
             (2020, 5.0, None), (2400, 5.0, None),
             (2420, 1.3, None), (2600, 1.3, None),    # 1.3 is not back under 1.2 x the best
             (2620, 1.19, None),                      # under 1.2, but the brake reads at checks only
             (2800, 1.19, None)]                      # check: back under 1.2 x 1.0 -> run
    want = {1200: "run", 1400: "back", 1600: "hold", 1800: "hold", 2000: "gave_up", 2020: "gave_up",
            2400: "gave_up", 2420: "gave_up", 2600: "gave_up", 2620: "gave_up", 2800: "run"}
    got = drive(m, rows)
    assert all(state == want.get(step, "run") for step, state, _ in got)
    d = {step: value for step, _, value in got}
    assert d[2000] == 0.0 and d[2400] == 0.0 and d[2600] == 0.0 and d[2620] == 0.0
    # the ramp ran again for 200 steps between the end of the hold (1,800) and the give-up (2,000), so it gave
    # up at 1,600 on its own clock: curve(1,600) = 0.759, less the 0.2 it went back, 0.559
    assert d[2800] == pytest.approx(0.559, abs=1e-3)
    # while given up every lesson is drawn at d = 0, surprise or not: the same history stopped before the recovery
    m2 = FM.Mixer()
    for step, loss, _ in rows:
        if step < 2800:
            m2.brake(step, loss, None)
    assert m2.state()["gave_up"] is True
    rng = random.Random(0)
    assert all(m2.disturbances(step, 10, "F1", rng)[0] == 0.0 for step in range(2000, 2800))
    assert m2.disturbances(2600, 48, "F2", rng)[2] == ()                    # at d = 0 no level is swapped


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
