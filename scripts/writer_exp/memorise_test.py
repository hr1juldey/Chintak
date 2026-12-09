"""Check 2, MEMORISE (the flag --memorise N): can the adapters and the head hold N pages?

The question (docs/design/WRITER_RECIPE_PLAN_2026-12-09.md, section 10.4): too little data, or a design that cannot
hold even a handful of pages? N training pages are taught at all 13 taught levels for PASSES passes with CLEAN lessons
(the teacher's codes below, no swapped level, no surprise), then read twice in two ways:
  (a) with the teacher's codes in front: the HARD units right at every taught level (a hard unit's true code is not
      the level's most common one), the pages pooled;
  (b) the same pages written free (its own codes from level 28 to 40): the tokens right in their holes.
Each reading is taken BEFORE the first step and after the last, so the page shows the movement.
PASS, written before any number: HARD_NEED of 100 hard units right at every taught level, and TOKENS_NEED of 100
tokens right free. A level with no hard unit on these pages cannot be read: it is named, and neither passed nor failed.
FAIL: it cannot memorise N pages. Then no amount of data will do; the head goes to debate.

The module is pure: the order of the lessons, the verdict, the machine guards, the page. The walk lives in the trainer
(`Run.memorise`, `Run.memorise_teach`, `Run.memorise_read`).
"""
from __future__ import annotations

import math
import random
import time
from pathlib import Path

PASSES = 15                                  # a pass: every page at every taught level, once
HARD_NEED, TOKENS_NEED = 95.0, 90.0          # the pass numbers (the plan, written 9 December at 18:00)
SEED = 20261209                              # the order of the lessons is a pure function of this seed
FLAT = (1, 10 ** 9)                          # --warmup 1 --horizon 1000000000: the recipe's peak learning rate, held flat
EMPTY_TRIES = 4                              # four rounds of `take_lesson` without a lesson (about two minutes) stop the check


def _pass_order(n_pages, levels, rng):
    """One pass: every page at every level, once. The page with the most lessons left comes first; a draw is broken by
    the seed. So no page comes twice in a row when there are two pages or more."""
    left = {i: rng.sample(list(levels), len(levels)) for i in range(n_pages)}     # every page's levels, shuffled by the seed
    out, last = [], None
    for _ in range(n_pages * len(levels)):
        room = [i for i in left if left[i] and i != last] or [i for i in left if left[i]]
        pick = min(room, key=lambda i: (-len(left[i]), rng.random()))
        out.append((pick, left[pick].pop()))
        last = pick
    return out


def plan(n_pages, levels, passes=PASSES, seed=SEED):
    """The order of the lessons as (page, level, pass). A pass is every page at every taught level, once. The order is a
    pure function of the seed, and never gives one page twice in a row when there are two pages or more, so a step of
    four lessons never sees one page only."""
    return [(i, k, p) for p in range(passes) for i, k in _pass_order(n_pages, levels, random.Random(seed + p))]


def verdict(hard, free, levels, hard_need=HARD_NEED, tokens_need=TOKENS_NEED):
    """The verdict by the numbers written first. `hard`: a level -> [hard units right, hard units] with the teacher's codes
    in front. `free`: [tokens right, tokens] of the same pages written free. The numbers are compared as they are printed,
    to two places."""
    pct = {k: (100.0 * r / n if n else None) for k, (r, n) in hard.items()}
    read = [k for k in levels if pct.get(k) is not None]
    short = [k for k in read if round(pct[k], 2) < hard_need]
    unread = [k for k in levels if pct.get(k) is None]
    free_pct = round(100.0 * free[0] / max(1, free[1]), 2)
    return {"pass": bool(read) and not short and free_pct >= tokens_need, "levels_short": short, "levels_unread": unread,
            "hard_pct": {k: (round(pct[k], 2) if pct.get(k) is not None else None) for k in levels},
            "free_pct": free_pct, "hard_need": hard_need, "tokens_need": tokens_need}


def machine_stop(temp_run: int, gb: float, loss: float) -> str | None:
    """The machine's red lines alone, in `red_lines`' own words: the card's heat, its memory, a loss that is not a number.
    The training red lines are not read here: RL-2 is true again on any resume by design, and this check has no judge
    history of its own."""
    if temp_run >= 3:
        return "RL-6: 83 C or more three readings in a row"
    if gb >= 11.0:
        return f"RL-6: {gb:.2f} GB allocated"
    if loss is None or not math.isfinite(float(loss)):
        return "RL-6: a loss that is not a number"
    return None


def _two(x) -> str:
    return "none" if x is None else f"{x:.2f}"


def text_page(res: dict) -> str:
    """The one page of Check 2: the question, the protocol, the verdict, both readings a level a line, the pages, the loss
    by pass. It carries no clock of its own: its file's name does."""
    v, before, after = res.get("verdict"), res.get("before"), res.get("after")
    n = res["n_pages"]
    out = ["CHECK 2, MEMORISE.",
           f"step {res['step']} (from step {res['step0']}, {res['steps']} steps on {res['taught']} lessons).",
           f"The question: can the adapters and the head hold {n} pages?",
           (f"Protocol: {n} training pages, all {len(res['groups'])} taught levels, {len(res['loss_by_pass'])} passes. "
            "Clean lessons: the teacher's codes below, no swapped level, no surprise."),
           "Learning rate: the recipe's peak, held flat. "
           + ("none was used." if not res.get("lr") else
              f"Adapters {res['lr']['adapters'][0]:.0e} to {res['lr']['adapters'][1]:.0e}; "
              f"head {res['lr']['head'][0]:.0e} to {res['lr']['head'][1]:.0e}."),
           (f"PASS, written before the numbers: {HARD_NEED:g} of 100 hard units right at every taught level with the teacher's "
            f"codes in front, and {TOKENS_NEED:g} of 100 tokens right when it writes these pages free."),
           f"Order: seed {SEED}. Seconds: {res['seconds']:g}."]
    if v is None:
        out.append(f"STOPPED: {res.get('stopped')}")
    else:
        out.append(f"VERDICT: {'PASS' if v['pass'] else 'FAIL'}")
        out.append(f"Levels short of {HARD_NEED:g}: {v['levels_short'] or 'none'}. Levels that could not be read "
                   f"(no hard unit on these pages): {v['levels_unread'] or 'none'}.")
    for name, reading in (("BEFORE, at the checkpoint's weights", before), ("AFTER, the last step", after)):
        if reading is None:
            continue
        r, t = reading["free"]
        out += ["", name, "level | groups | hard units | hard units right (of 100)"]
        out += [f"level {k} | {res['groups'][k]} | {units} | {_two(100.0 * hit / units if units else None)}"
                for k, (hit, units) in reading["hard"].items()]
        out.append(f"Tokens right, these pages written free (its own codes from 28 to 40): "
                   f"{_two(100.0 * r / t if t else None)} of 100 ({r} of {t} tokens, {n} pages).")
    if before is not None:
        out += ["", "The pages, written free:"]
        out += [f"page {p['i']}: {p['lang']}, {p['source']}, {p['form']}; hole {p['hole']} tokens; "
                f"before {_two(p['before'])}, after {_two(p.get('after'))} of 100." for p in res["pages"]]
    if res["loss_by_pass"]:
        out += ["", "The loss by pass (the mean of its lessons): " + " ".join(f"{x:g}" for x in res["loss_by_pass"])]
    return "\n".join(out) + "\n"


def write(out, step, text):
    """The page under `<out>/examples/`, named by its step and the clock. A second page in the same second gets its own
    name, so no earlier page is ever rewritten."""
    folder = Path(out) / "examples"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"memorise_step_{step}_{time.strftime('%H%M%S')}.txt"
    n = 2
    while path.exists():
        path = folder / f"memorise_step_{step}_{time.strftime('%H%M%S')}_{n}.txt"
        n += 1
    path.write_text(text)
    return path
