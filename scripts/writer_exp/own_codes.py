"""Check 7, OWN: the writer's own codes in its lessons (docs/design/OWN_CODES_PLAN_2026-12-11.md).

A lesson gives the body the codes below the level it teaches. Before Check 7 they were always the teacher's. At
inference the body stands on its own. Here, in a share of the lessons, levels 28 to k - 1 are the body's OWN
codes, each read over the ones below it by the judge's own reading (`Run.score_level`, the calls of
`free_write`), in eval mode, without gradient, in the hole's units only. The labels stay the teacher's.

The reward (the owner, 11 December: the teacher's codes as the target AND a reward on how the whole page reads):
from the lesson's own scores the body's codes at level k are sampled; the page is finished greedily to level 40;
the hole's tokens right are r; the term is -(r - base) times the mean log-probability the body gave its samples.

Kinds: the walk is REUSED (`run.score_level`, not rebuilt). The share, the hook, the reward, the trust, the
ceiling row and the calibration are NEW. This module imports no trainer.
"""
from __future__ import annotations

import contextlib
from argparse import ArgumentTypeError

import numpy as np
import torch

FIRST = 28            # the first level the writer writes; nothing of its own is below it
LAST = 40             # the last taught level
CALIB = (30, 34, 38)  # the levels the calibration teaches on the judge's pages
TRUST = 99.0          # of 100 units must be equal before the lesson's road is trusted
START = 100           # the baseline starts as the mean of this many readings


def draw() -> float:
    """One draw of torch's own generator in [0, 1). Under the share, the lesson is OWN."""
    return float(torch.rand(()))


def is_own(run) -> bool:
    """The lesson is OWN when the share is on and one draw falls under it."""
    return getattr(run, "own_frac", 0.0) > 0.0 and draw() < run.own_frac


def share(s: str) -> float:
    """The parser's type for --own-frac: a share from 0 to 1."""
    try:
        v = float(s)
    except ValueError:
        raise ArgumentTypeError(f"{s}: a share from 0 to 1") from None
    if not 0.0 <= v <= 1.0:
        raise ArgumentTypeError(f"{s}: a share from 0 to 1")
    return v


def weight(s: str) -> tuple[bool, float]:
    """The parser's type for --own-reward: a number from 0 up, or `calib` (the ratio of two gradient norms,
    measured at step 0). Returns (calibrated, the number)."""
    if s == "calib":
        return True, 0.0
    try:
        v = float(s)
    except ValueError:
        raise ArgumentTypeError(f"{s}: a number from 0 up, or calib") from None
    if not v >= 0.0:                                             # a negative, or not a number at all
        raise ArgumentTypeError(f"{s}: a number from 0 up, or calib")
    return False, v


def check_together(own_frac: float, noise: bool, one_pass: bool = False) -> None:
    """One disturbance and one lesson form at a time: the own codes do not mix with the authors' noise, and act
    only on the one-level lesson (the one-pass lesson has its own form, Check 3)."""
    if own_frac > 0.0 and noise:
        raise SystemExit("--own-frac with --noise: one disturbance at a time (recipe plan 10.2, rule 3)")
    if own_frac > 0.0 and one_pass:
        raise SystemExit("--own-frac with --one-pass: Check 7 acts on the one-level lesson only")


@contextlib.contextmanager
def quiet(run):
    """The body in eval mode while it writes for itself, and back as it was after, also when a reading raises."""
    model = run.model
    training = bool(getattr(model, "training", False))
    model.eval()
    try:
        yield
    finally:
        if training:
            model.train()


def _write(run, out: list, levels, ctx, span) -> list:
    """The judge's own reading, a level at a time. No gradient: `score_level` reads under torch.no_grad()
    itself. A level is cloned before it is changed, so no tensor of the list handed in is ever written into."""
    for lv in levels:
        own, _, u = run.score_level(out, lv, ctx, span)
        out[lv - 1] = out[lv - 1].clone()
        out[lv - 1][:, u] = own
    return out


def write_own(run, given: list, k: int, ctx, span) -> list:
    """Levels FIRST to k - 1 as the body's own codes, each read over what is below it: the judge's own reading,
    a level at a time. Eval mode, no gradient, the hole's units only. The list given is not written into.
    At k = FIRST nothing is written: the lesson is the control's."""
    out = list(given)
    if k > FIRST:
        with quiet(run):
            _write(run, out, range(FIRST, k), ctx, span)
    return out


def finish(run, given: list, k: int, ctx, span) -> list:
    """Levels k + 1 to LAST, greedily, over what is given (level k included). No gradient."""
    out = list(given)
    with quiet(run):
        _write(run, out, range(k + 1, LAST + 1), ctx, span)
    return out


def tokens_right(run, codes: list, page, span) -> float:
    """The hole's tokens right, in percent: `codes` read through the last level against the page's own tokens."""
    from scripts.writer_exp import p1_codes as P1
    from scripts.writer_exp import targets as TG
    from scripts.writer_exp.body import autocast_ctx

    with torch.no_grad(), autocast_ctx(run.dev, run.amp):
        z = P1.cum_latent(run.rel.model.vq, codes, LAST)[:, span.a:span.b]
        t = TG.readout_tokens(run.rel.model, z)
    want = torch.as_tensor(np.asarray(page[span.a:span.b], dtype=np.int64), device=run.dev)
    return 100.0 * float((t == want).float().mean())


def reward(logp: torch.Tensor, sample: torch.Tensor, r: float, base: float) -> torch.Tensor:
    """-(r - base) times the mean log-probability the body gave the codes it sampled.
    `logp` [1, units, codes]; `sample` [1, units]."""
    chosen = logp.gather(-1, sample[..., None])[..., 0]
    return -(r - base) * chosen.mean()


def new_base(base: float, n: int, r: float) -> float:
    """The running mean after the (n + 1)-th reading r."""
    return base + (r - base) / (n + 1)


def trusted(equal_pct: float) -> bool:
    """The lesson's own codes and the judge's own walk agree on TRUST of 100 units, or the road is not trusted."""
    return equal_pct >= TRUST


def median(xs: list) -> float:
    return float(np.median(xs))


def agree_levels(mine: list, walk: list, units: list) -> list:
    """A level at a time: [equal, units] for each level from FIRST on, in the hole's units."""
    rows = []
    for j, u in enumerate(units):
        a, b = mine[FIRST - 1 + j][:, u], walk[FIRST - 1 + j][:, u]
        rows.append([int((a == b).sum()), int(a.numel())])
    return rows


def agree(mine: list, walk: list, units: list) -> tuple[int, int]:
    """(equal, units): the lesson's own codes against the judge's walk, a level at a time, in the hole's units."""
    rows = agree_levels(mine, walk, units)
    return sum(r for r, _ in rows), sum(n for _, n in rows)


def plus(a: list, b: list) -> list:
    """Two lists of [equal, units] rows, a level at a time, summed. The lists must be as long as each other."""
    if len(a) != len(b):
        raise ValueError(f"rows of different lengths: {len(a)} against {len(b)}")
    return [[x + y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]


def pct(rows: list) -> float:
    """The equal units of all the rows, in percent of all their units."""
    return round(100.0 * sum(r for r, _ in rows) / max(1, sum(n for _, n in rows)), 2)


class Keeper:
    """Handed to `free_write` as its `show`: it chooses no page and judges nothing, and keeps the walk's codes."""

    def __init__(self) -> None:
        self.parts: list = []

    def choose(self, pages, langs) -> None:
        pass

    def keep(self, sl, pages, own_t, teach_t, codes) -> None:
        self.parts.append((sl, [c.clone() for c in codes]))

    def codes_of(self, i: int) -> list:
        """The walk's codes of the i-th page it read: one tensor a level, one row."""
        for sl, codes in self.parts:
            if sl.start <= i < sl.stop:
                return [c[i - sl.start:i - sl.start + 1] for c in codes]
        raise IndexError(f"page {i} was not kept")

    def codes_of_batch(self, i: int):
        """The walk's codes of the batch that holds page i, as the walk keeps them: the batch's slice and one tensor
        a level with all its rows. Raises when the page was not kept."""
        for sl, codes in self.parts:
            if sl.start <= i < sl.stop:
                return sl, codes
        raise IndexError(f"page {i} was not kept")
