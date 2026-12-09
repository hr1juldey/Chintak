"""The mixer of the write-side feeding pipeline: stage S3 (plan v2, 8 December 2026; the night run of 9 December).

Pure logic: no threads, no files, no torch. Every random draw comes from the random.Random handed in, so the
same seed gives the same lessons, and everything the mixer remembers is plain Python in `Mixer.state()`, so a
resume in the middle of anything decides exactly as an uninterrupted run (A8; the night run's section 5.3).

WHERE THE RULES COME FROM (docs/design/WRITE_FEED_PLAN_2026-12-08.md):
  section 4   R1 language shares by remaining stock, R1b sources inside a language, R2 the level bag,
              R3 the hole bag, R4 the form
  section 7   d(step): clean to step 400, a smooth rise to 0.9 by step 2,000, a wave of 0.2, one lesson in
              twenty a surprise at d = 1, cut to [0, 1]; the three brakes (hold, back by 0.2, give up)
  section 6   D1 to D4, each drawn on its own, nothing at d = 0
The contract of the run is docs/design/WRITER_NIGHT_RUN_2026-12-09.md (its sections 3 and 5).

WHAT THE MIXER DOES NOT DO: it never touches a row. `have(lang, source)` tells it whether a row waits in that
reservoir; `stock` and `served` are the feeder's numbers. It answers, and it counts what it decided.
"""
from __future__ import annotations

import math

from scripts.writer_exp import feed_types as FT

BACK_BY = 0.2                      # plan 7.6 b: the ramp goes back by 0.2 ...
BACK_AFTER, HOLD_CHECKS = 2, 2     # ... after two "too hard" checks in a row, and holds for two checks
GIVE_UP_AFTER = 5                  # plan 7.6 c: five "too hard" checks in a row
HARD_FACTOR, BACK_FACTOR = 1.5, 1.2  # 200 steps costing over 1.5 x the 200 before them is too hard; under 1.2 x again resumes
WINDOW = 10                         # the brake reads means over 10 lines (200 steps): one line's loss moves with the levels it drew
SETTLED_AFTER = 3                  # plan 7.6 a: three checks in a row gaining less than epsilon
CLIMB_AFTER = 3                    # the owner's rule of 9 December: the ramp has to climb up and climb down. Below its curve,
                                   # after three calm checks in a row (600 steps with no 200 costing over HARD_FACTOR times the
                                   # 200 before), it climbs back by one BACK_BY and holds for HOLD_CHECKS: one climb undoes one back
SOURCE_SHARE = {"pages": 0.5, "synthetic": 0.25, "real": 0.25}                   # plan R1b
FORMS_OF = {"pages": ("F1", "F2"), "synthetic": ("F3", "F4"), "real": ("F3", "F4")}  # plan section 5.1
STATE_VERSION = 1


def _cut(x: float) -> float:
    """Keep a difficulty inside [0, 1] (plan 7.5)."""
    return min(1.0, max(0.0, x))


def _smooth(t: float) -> float:
    """The smooth step 3t² - 2t³ with t capped to [0, 1]: 0 at 0, 1 at 1, no corner at either end."""
    t = min(1.0, max(0.0, t))
    return t * t * (3.0 - 2.0 * t)


def d_formula(step: int, clean_steps: int = 400, ramp_end: int = 2000, plateau: float = 0.9,
              wave_period: float = 300.0, wave_height: float = 0.2) -> float:
    """d(step) of plan section 7, pure: 0 up to clean_steps; then plateau x the smooth rise over the ramp plus
    wave_height x sin(2 pi (step - clean_steps) / wave_period); cut to [0, 1].
    Step 400 gives 0.000; 1,200 0.277; 2,000 1.000; 2,050 0.900; 2,075 0.800 (the plan's own numbers, A10)."""
    if step <= clean_steps:
        return 0.0
    rise = _smooth((step - clean_steps) / max(1, ramp_end - clean_steps))
    wave = wave_height * math.sin(2.0 * math.pi * (step - clean_steps) / wave_period)
    return _cut(plateau * rise + wave)


def stock_rule(stock: dict, base: dict) -> dict:
    """R1 for the languages. Every language starts at its base share (a third). A language's share is the smaller
    of its base and what its remaining stock can fill (its stock over the stock of all languages); the freed
    share goes to the other languages in proportion to their own remaining stock. The shares sum to 1."""
    total = sum(stock.get(k, 0) for k in base)
    if total <= 0:
        return dict(base)
    raw = {k: min(base[k], stock.get(k, 0) / total) for k in base}
    return _redistribute(raw, base, stock)


def dry_rule(stock: dict, base: dict) -> dict:
    """R1b for the sources inside a language (pages 50, synthetic 25, real 25). Only a source that ran dry
    (stock 0) yields, and it yields to the same language's other sources by their remaining stock; a source with
    rows left keeps its share whatever its stock. The shares sum to 1."""
    raw = {k: (0.0 if stock.get(k, 0) <= 0 else base[k]) for k in base}
    return _redistribute(raw, base, stock)


def _redistribute(raw: dict, base: dict, stock: dict) -> dict:
    """The freed share (the base minus what the keys keep) goes to the keys still at their base, in proportion
    to their own remaining stock. Nothing freed keeps the base exactly."""
    freed = 1.0 - sum(raw.values())
    if freed <= 1e-12:
        return dict(base)
    weight = {k: (stock.get(k, 0) if raw[k] >= base[k] else 0) for k in base}
    open_stock = sum(weight.values())
    if open_stock <= 0:
        return dict(base)
    return {k: raw[k] + freed * weight[k] / open_stock for k in base}


def _move_toward(now: dict, target: dict, step: float) -> dict:
    """R1: a share moves by at most `step` (2 points) at one reclock. Every move is scaled by the largest one,
    so the shares keep summing to 1: a share never takes more than the others give."""
    biggest = max(abs(target[k] - now[k]) for k in now)
    if biggest <= step:
        return dict(target)
    scale = step / biggest
    return {k: now[k] + scale * (target[k] - now[k]) for k in now}


def _deficits(shares: dict, counts: dict) -> dict:
    """How far behind its share each key is: the share minus the served fraction (the share itself, before
    anything was served). The most behind serves next (R1, R1b, R4)."""
    total = sum(counts.get(k, 0) for k in shares)
    if total <= 0:
        return dict(shares)
    return {k: shares[k] - counts.get(k, 0) / total for k in shares}


def _rows_left(stock: dict, lang: str) -> int:
    """A language's remaining stock: the sum over its sources."""
    return sum(stock.get((lang, s), 0) for s in FT.SOURCES)


def _count_of(counts: dict, lang: str) -> int:
    """A language's decided lessons: the sum of its per-source counts (keys "lang|source")."""
    return sum(counts.get(f"{lang}|{s}", 0) for s in FT.SOURCES)


def _pick_best(candidates, score, rng):
    """The candidate with the highest score; a tie is broken by the rng, so the same seed gives the same lesson."""
    scores = {c: score(c) for c in candidates}
    best = max(scores.values())
    return rng.choice([c for c in candidates if scores[c] == best])


def _swaps(level: int, d: float, rng) -> tuple:
    """D1 code swap: the levels before `level` whose GIVEN codes the lesson maker replaces by random ones.

    THE RATE IS COPIED FROM THE AUTHORS' CODE, not from memory (plan section 6.1). What reference/ncm holds:
      reference/ncm/config/eval/lm1b-small.yaml:118-124 (the same block at the same lines in lm1b-medium.yaml
      and lm1b-large.yaml):
          code_corruption: enabled: true / mode: uniform / random_rate: true / low: 0.0 / high: 1.0 /
          skip_level0: true
      Nothing else in reference/ncm reads `code_corruption`: there is no train* script and no `.backward(` in
      any of its .py files, so the trainer that consumes the block is not in the repo
      (docs/research/lit/ncm_repo_read.md, section 4). The only corruption the released code performs is the
      tokenizer's fine_drop (reference/ncm/models/quant.py:264-270, 459-464, 529-533): with one flat
      probability the latent is cut at a random level, which is not a per-level replacement of given codes.
    So the authors' code has NO per-level schedule: the config says one uniform rate a sample in [0, 1] and
    level 0 never corrupted. By the build order's rule we use a flat probability of d / 2 for every level
    before k (mean rate d / 2 a level, the plan's table), and no level at d = 0. The answer stays clean."""
    if d <= 0.0 or level <= 1:
        return ()
    return tuple(k for k in range(1, level) if rng.random() < d / 2.0)


class Mixer:
    """The feeder's decisions (R1 to R4), the difficulty and its brakes (plan section 7) and the draws of D1 to
    D4. Everything it remembers is in state(); every draw comes from the rng handed in."""

    def __init__(self, seed: int = 0, levels=FT.LEVELS, holes=FT.HOLES, langs=FT.LANGS, clean_steps: int = 400,
                 ramp_end: int = 2000, plateau: float = 0.9, wave_period: float = 300, wave_height: float = 0.2,
                 surprise_rate: float = 0.05, share_reclock: int = 2000, share_step: float = 0.02,
                 brake_every: int = 200, brake_after: int = 1000, epsilon: float = 0.02):
        """`seed` is kept for the record only: the draws come from the rng handed to level, hole, choose and
        disturbances. The curve, share and brake parameters are plan section 7 and section 4's numbers."""
        self.seed = seed
        self.levels, self.holes, self.langs = tuple(levels), tuple(holes), tuple(langs)
        self.curve = dict(clean_steps=int(clean_steps), ramp_end=int(ramp_end), plateau=float(plateau),
                          wave_period=float(wave_period), wave_height=float(wave_height))
        self.surprise_rate, self.epsilon = surprise_rate, epsilon
        self.share_reclock, self.share_step = share_reclock, share_step
        self.brake_every, self.brake_after = brake_every, brake_after
        self.level_bag, self.level_pos = [], 0
        self.hole_bag, self.hole_pos = [], 0
        self.shares = {lang: 1.0 / len(self.langs) for lang in self.langs}
        self.share_calls, self.reclocks = 0, 0
        self.src, self.forms = {}, {}
        self.last_lang, self.last_run, self.impatient = None, 0, 0
        self.best, self.hard_run, self.settle_run, self.calm_run = None, 0, 0, 0
        self.losses, self.hard_ref, self.seen_step = [], None, None     # the brake's two windows, its reference, the last line read
        self.offset, self.hold_left = 0.0, 0
        self.gave_up, self.holding = False, False
        self.hold_from, self.held_steps = 0, 0
        self.ramp, self.checks = "run", 0

    # -- the bags: R2 and R3 ----------------------------------------------------------------------------

    def level(self, rng) -> int:
        """R2: a shuffled bag of all the levels, one a lesson, refilled when empty: every level exactly once in
        every len(levels) lessons. The bag and its position are in state(), so a resume keeps the rule (A8)."""
        if self.level_pos >= len(self.level_bag):
            self.level_bag, self.level_pos = list(self.levels), 0
            rng.shuffle(self.level_bag)
        level = self.level_bag[self.level_pos]
        self.level_pos += 1
        return level

    def hole(self, rng) -> int:
        """R3: a shuffled bag of the holes (64, 128, 256, 512), refilled when empty: each once in every four
        lessons. The bag and its position are in state()."""
        if self.hole_pos >= len(self.hole_bag):
            self.hole_bag, self.hole_pos = list(self.holes), 0
            rng.shuffle(self.hole_bag)
        hole = self.hole_bag[self.hole_pos]
        self.hole_pos += 1
        return hole

    # -- R1: the language shares -------------------------------------------------------------------------

    def lang_shares(self, stock: dict, served: dict) -> dict:
        """R1: the language shares as they stand. Recomputed from `stock` every share_reclock calls (one call a
        lesson; choose() makes it) and moved by at most share_step a reclock. `served` is the feeder's record;
        the targets read the stock only."""
        self.share_calls += 1
        if self.share_calls % self.share_reclock == 0:
            self._reclock(stock)
        return dict(self.shares)

    def _reclock(self, stock: dict) -> None:
        """One reclock: the stock rule over each language's remaining rows, then the step limit."""
        rows = {lang: _rows_left(stock, lang) for lang in self.langs}
        self.shares = _move_toward(self.shares, stock_rule(rows, self._base()), self.share_step)
        self.reclocks += 1

    def _base(self) -> dict:
        """Every language starts at one third (one over the number of languages)."""
        return {lang: 1.0 / len(self.langs) for lang in self.langs}

    # -- the decision: R1, R1b and R4 ----------------------------------------------------------------------

    def choose(self, have, stock: dict, served: dict, rng):
        """The next lesson's (lang, source, form), or None when nothing is ready anywhere (or the only ready
        language would run a third lesson in a row; the feeder waits). `have(lang, source)` says whether a row
        waits in that reservoir; a source with stock 0 is dry whatever have() says. Counts one lang_shares call."""
        shares = self.lang_shares(stock, served)
        ready = {lang: self._ready_sources(lang, have, stock) for lang in self.langs}
        lang = self._pick_lang(shares, ready, rng)
        if lang is None:
            return None
        source = self._pick_source(lang, ready[lang], stock, rng)
        form = self._pick_form(source, rng)
        self._record(lang, source, form)
        return lang, source, form

    def _ready_sources(self, lang: str, have, stock: dict) -> tuple:
        """The sources of a language with a row waiting and rows left."""
        return tuple(s for s in FT.SOURCES if have(lang, s) and stock.get((lang, s), 0) > 0)

    def _lang_counts(self) -> dict:
        """Lessons decided per language, from the mixer's own per-source counts."""
        return {lang: _count_of(self.src, lang) for lang in self.langs}

    def _pick_lang(self, shares: dict, ready: dict, rng):
        """The language most behind its share that can serve now (a ready source, not a third lesson in a row);
        None when nothing can serve. `impatient` is counted when no most-behind language is ready and another
        language serves (A6: honest, not hidden)."""
        behind = _deficits(shares, self._lang_counts())
        order = sorted(self.langs, key=lambda lang: (-behind[lang], rng.random()))
        can = [lang for lang in order if ready[lang] and not self._third_in_a_row(lang)]
        if not can:
            return None
        top = max(behind.values())
        if not any(ready[lang] for lang in self.langs if behind[lang] == top):
            self.impatient += 1
        return can[0]

    def _third_in_a_row(self, lang: str) -> bool:
        """R1: never more than two lessons of one language in a row."""
        return self.last_lang == lang and self.last_run >= 2

    def _pick_source(self, lang: str, sources: tuple, stock: dict, rng) -> str:
        """R1b: inside a language pages 50, synthetic 25, real 25; a dry source (stock 0) yields its share to the
        same language's other sources by their remaining stock; among the ready sources the most behind serves."""
        rows = {s: stock.get((lang, s), 0) for s in FT.SOURCES}
        counts = {s: self.src.get(f"{lang}|{s}", 0) for s in FT.SOURCES}
        behind = _deficits(dry_rule(rows, SOURCE_SHARE), counts)
        return _pick_best(sources, lambda s: behind[s], rng)

    def _pick_form(self, source: str, rng) -> str:
        """R4: from pages F1 or F2, from edit rows F3 or F4, half each: the one less served goes next."""
        return _pick_best(FORMS_OF[source], lambda f: -self.forms.get(f, 0), rng)

    def _record(self, lang: str, source: str, form: str) -> None:
        """Count the decision: per source, per form, and the run of the last language."""
        key = f"{lang}|{source}"
        self.src[key] = self.src.get(key, 0) + 1
        self.forms[form] = self.forms.get(form, 0) + 1
        self.last_run = self.last_run + 1 if lang == self.last_lang else 1
        self.last_lang = lang

    def unrecord(self, lang: str, source: str, form: str) -> None:
        """Take a decision back: the row it chose could not be made into a lesson, so it counts toward no share.
        (The card run of S8: C rows drop far more often than Python's; with decisions counted, C had 25 percent
        of the lessons taught against Python's 38, while the log showed thirds.)"""
        key = f"{lang}|{source}"
        self.src[key] = max(0, self.src.get(key, 0) - 1)
        self.forms[form] = max(0, self.forms.get(form, 0) - 1)
        # the run of the last language stays: a dropped row is still a turn of that language, so the rule
        # "never more than two in a row" keeps the other languages served while one keeps failing

    # -- the difficulty: d(step) and the three brakes ------------------------------------------------------

    def d_formula(self, step: int) -> float:
        """The curve alone with this mixer's parameters (no brake offset)."""
        return d_formula(step, **self.curve)

    def d_at(self, step: int) -> float:
        """The difficulty given at `step`: the curve at the ramp's own clock plus the brake offset, cut to
        [0, 1]; 0 while the brake has given up. The clock stands still while the ramp holds and resumes where
        it stopped, so d never jumps when a hold ends."""
        if self.gave_up:
            return 0.0
        clock = self.hold_from if self.holding else step - self.held_steps
        return _cut(self.d_formula(clock) + self.offset)

    @property
    def settled(self) -> bool:
        """Plan 7.6 a: three checks in a row gained less than epsilon (and nothing better came since)."""
        return self.settle_run >= SETTLED_AFTER

    def brake(self, step: int, train_loss, heldout_gain) -> str:
        """Plan 7.6: the three brakes, read every brake_every steps once step is past brake_after; asleep before.
        The trainer calls it at every log line with the mean training loss of the line, and at judge steps also
        with the held-out gain (nats) of the taught band; heldout_gain is None elsewhere. Returns the ramp state
        after the call: "run", "hold", "back" (this call took the ramp back by 0.2), "climb" (this call climbed back by
        0.2) or "gave_up"."""
        if step != self.seen_step:               # a judge step calls twice: a line's loss is read once
            self._see(train_loss)
            self.seen_step = step
        self.ramp = self._ramp_state()
        if step % self.brake_every == 0 and step > self.brake_after:
            self.ramp = self._check(train_loss, heldout_gain, step)
        return self.ramp

    def _see(self, loss) -> None:
        """Every line's loss, awake or not: the last two windows are what the brake reads; the smallest ever seen
        is kept for the record only. (The first night compared each line with that smallest: 205 of its 331 lines
        were "too hard", the ramp was pushed to 0 by step 3,600, and RL-4 stopped the run at step 6,620 while its
        judges were still climbing. A line's loss moves with the levels it drew, so a line is compared with no
        line: 200 steps are compared with the 200 steps before them.)"""
        if loss is None:
            return
        self.best = loss if self.best is None else min(self.best, loss)
        self.losses = (self.losses + [float(loss)])[-2 * WINDOW:]

    def recent_loss(self) -> float | None:
        """The mean loss of the last lines, at most one window: what the trainer's judges record as the
        training loss before them (one line's loss moves with the levels it drew; ten lines hold every level)."""
        return self._recent() if self.losses else None

    def _recent(self) -> float:
        """The mean loss of the last lines, at most one window."""
        return sum(self.losses[-WINDOW:]) / len(self.losses[-WINDOW:])

    def _check(self, loss, gain, step: int) -> str:
        """One brake check; returns the ramp state it leaves."""
        self.checks += 1
        hard = self._too_hard(loss)
        if hard is not None:
            self.hard_run = self.hard_run + 1 if hard else 0
            self.calm_run = 0 if hard else self.calm_run + 1      # calm checks in a row; one hard check starts the count over
        if gain is not None:
            self.settle_run = self.settle_run + 1 if gain < self.epsilon else 0
        state = self._brakes(step, loss)
        self._set_holding(step, self.gave_up or self.hold_left > 0 or self.settled)
        return state

    def _too_hard(self, loss):
        """Plan 7.6 b, read again on 9 December: the mean loss of the last 10 lines (200 steps) over 1.5 times
        the mean of the 10 lines before them. A reading that is not hard starts the next one from the window
        before it; while a reading stays hard (and after a give-up) the reference stands where that reading
        began, so a jump is still a jump when the window has moved into it. None before two whole windows."""
        if len(self.losses) < 2 * WINDOW:
            return None
        if self.hard_run == 0 and not self.gave_up:
            self.hard_ref = sum(self.losses[:WINDOW]) / WINDOW
        ref = self.hard_ref if self.hard_ref is not None else self._recent()
        return self._recent() > HARD_FACTOR * ref

    def _brakes(self, step: int, loss) -> str:
        """The three brakes in order of urgency: give up, hold, back."""
        if self.gave_up:
            return self._recover(step, loss)
        if self.hard_run >= GIVE_UP_AFTER:
            self._give_up()
            return "gave_up"
        if self.hold_left > 0:
            self.hold_left -= 1
            return "hold"
        return self._back()

    def _back(self) -> str:
        """Two hard checks in a row: the ramp goes back by 0.2 and holds for two checks. Otherwise, below its curve
        (a back it has not undone) and after three calm checks in a row, it climbs back by 0.2, never above its
        curve, and holds for two checks there. The ramp holds when the score settled, and runs."""
        if self.hard_run >= BACK_AFTER:
            self.offset -= BACK_BY
            self.hold_left = HOLD_CHECKS
            return "back"
        if self.settled:
            return "hold"
        if self.offset < 0 and self.calm_run >= CLIMB_AFTER:
            self.offset = min(0.0, self.offset + BACK_BY)
            self.hold_left = HOLD_CHECKS
            return "climb"
        return "run"

    def _give_up(self) -> None:
        """Five hard checks in a row: d is 0 until the loss is back under 1.2 times the window before the jump
        (plan 7.6 c, read again on 9 December)."""
        self.gave_up, self.hold_left, self.hard_run = True, 0, 0      # calm_run is already 0: the fifth hard check set it

    def _recover(self, step: int, loss) -> str:
        """Out of a give-up when the last lines cost under 1.2 times the window before the jump; the offset stays
        where it was, and climbs back as after any back (three calm checks). A state saved by the first brake (no
        reference) leaves the give-up at once."""
        if self.hard_ref is not None and self.losses and self._recent() >= BACK_FACTOR * self.hard_ref:
            return "gave_up"
        self.gave_up, self.hard_run, self.calm_run = False, 0, 0
        return "hold" if self.settled else "run"

    def _ramp_state(self) -> str:
        """The state between checks: gave_up; hold (a hold runs or the score settled); run."""
        if self.gave_up:
            return "gave_up"
        if self.hold_left > 0 or self.settled:
            return "hold"
        return "run"

    def _set_holding(self, step: int, want: bool) -> None:
        """The ramp's clock: it stands still while the ramp holds (a hold or a give-up) and resumes where it
        stopped. hold_from is the clock reading when the hold began; held_steps what it lost by the end."""
        if want == self.holding:
            return
        if want:
            self.hold_from, self.holding = step - self.held_steps, True
            return
        self.held_steps, self.holding = step - self.hold_from, False

    def restart_ramp(self, step: int) -> None:
        """Start the ramp over at `step`, by the owner's word after a red line: every brake reading is forgotten
        (the give-up, the hard run, the holds, the offset, the losses) and the ramp's clock is set so that d
        begins at 0 and rises again as it did at the start. What the lessons were served is kept."""
        self.losses, self.hard_ref, self.seen_step = [], None, None
        self.best, self.hard_run, self.settle_run, self.calm_run = None, 0, 0, 0
        self.offset, self.hold_left, self.gave_up, self.holding = 0.0, 0, False, False
        self.hold_from, self.held_steps = 0, int(step) - int(self.clean_steps)
        self.ramp, self.checks = "run", 0

    # -- the disturbances: D1 to D4 ------------------------------------------------------------------------

    def disturbances(self, step: int, level: int, form: str, rng):
        """(d, surprise, swap_levels, instruction_noise, vague, code_noise) for one lesson, each drawn on its own
        from `rng`. d is d_at(step), or 1.0 for a surprise (after the clean steps, one lesson in twenty; never
        while the brake has given up, when d is 0 and stays 0). D1 _swaps; D2 with probability d; D3 when the form
        is F2, with probability d; D4 0.2 x d, the share of lines the lesson maker churns."""
        d = self.d_at(step)
        surprise = self._surprise(step, rng)
        if surprise:
            d = 1.0
        return (d, surprise, _swaps(level, d, rng), rng.random() < d, form == "F2" and rng.random() < d,
                0.2 * d)

    def _surprise(self, step: int, rng) -> bool:
        """One lesson in twenty after the clean steps is drawn at d = 1 (plan 7.4)."""
        return not self.gave_up and step > self.clean_steps and rng.random() < self.surprise_rate

    @property
    def clean_steps(self) -> int:
        """The last clean step (the curve's own parameter)."""
        return self.curve["clean_steps"]

    # -- state and resume ------------------------------------------------------------------------------

    def state(self) -> dict:
        """Everything the mixer remembers, plain Python only: it goes into the one checkpoint with the weights."""
        return {
            "version": STATE_VERSION, "seed": self.seed,
            "levels": list(self.levels), "holes": list(self.holes), "langs": list(self.langs),
            "curve": dict(self.curve), "surprise_rate": self.surprise_rate, "epsilon": self.epsilon,
            "share_reclock": self.share_reclock, "share_step": self.share_step,
            "brake_every": self.brake_every, "brake_after": self.brake_after,
            "level_bag": list(self.level_bag), "level_pos": self.level_pos,
            "hole_bag": list(self.hole_bag), "hole_pos": self.hole_pos,
            "shares": dict(self.shares), "share_calls": self.share_calls, "reclocks": self.reclocks,
            "src": dict(self.src), "forms": dict(self.forms),
            "last_lang": self.last_lang, "last_run": self.last_run, "impatient": self.impatient,
            "best": self.best, "hard_run": self.hard_run, "settle_run": self.settle_run, "calm_run": self.calm_run,
            "losses": list(self.losses), "hard_ref": self.hard_ref, "seen_step": self.seen_step,
            "offset": self.offset, "hold_left": self.hold_left, "gave_up": self.gave_up,
            "holding": self.holding, "hold_from": self.hold_from, "held_steps": self.held_steps,
            "ramp": self.ramp, "checks": self.checks,
        }

    def load(self, s: dict) -> None:
        """Restore a state() as it was, lists or tuples, JSON or not: the next decisions are the ones the
        uninterrupted run would have taken."""
        self.seed = s["seed"]
        self.levels, self.holes, self.langs = tuple(s["levels"]), tuple(s["holes"]), tuple(s["langs"])
        self.curve = dict(s["curve"])
        self.surprise_rate, self.epsilon = s["surprise_rate"], s["epsilon"]
        self.share_reclock, self.share_step = s["share_reclock"], s["share_step"]
        self.brake_every, self.brake_after = s["brake_every"], s["brake_after"]
        self.level_bag, self.level_pos = list(s["level_bag"]), s["level_pos"]
        self.hole_bag, self.hole_pos = list(s["hole_bag"]), s["hole_pos"]
        self.shares, self.share_calls, self.reclocks = dict(s["shares"]), s["share_calls"], s["reclocks"]
        self.src, self.forms = dict(s["src"]), dict(s["forms"])
        self.last_lang, self.last_run, self.impatient = s["last_lang"], s["last_run"], s["impatient"]
        self.best, self.hard_run, self.settle_run = s["best"], s["hard_run"], s["settle_run"]
        self.calm_run = s.get("calm_run", 0)                # a checkpoint of the first brake (9 December, morning) has none
        # a checkpoint of the first brake (before 9 December) has no windows and no reference
        self.losses, self.hard_ref, self.seen_step = list(s.get("losses", [])), s.get("hard_ref"), s.get("seen_step")
        self.offset, self.hold_left = s["offset"], s["hold_left"]
        self.gave_up, self.holding = s["gave_up"], s["holding"]
        self.hold_from, self.held_steps = s["hold_from"], s["held_steps"]
        self.ramp, self.checks = s["ramp"], s["checks"]
