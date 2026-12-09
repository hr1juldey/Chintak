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

import json
import math
import random
import sys
import time
from pathlib import Path

PASSES = 15                                  # a pass: every page at every taught level, once
HARD_NEED, TOKENS_NEED = 95.0, 90.0          # the pass numbers (the plan, written 9 December at 18:00)
SEED = 20261209                              # the order of the lessons is a pure function of this seed
FLAT = (1, 10 ** 9)                          # --warmup 1 --horizon 1000000000: the recipe's peak learning rate, held flat
EMPTY_TRIES = 4                              # four rounds of `take_lesson` without a lesson (about two minutes) stop the check
BEFORE, AFTER, SHORT, MARK = "#7b8796", "#4dd08c", "#ef6a6a", "#e8ecf1"   # the picture: before, after, short of the bar, the bar
FALLING, FLOORED = 5.0, 2.0                  # the plan's rule for the loss (written 9 December at 22:32, before the numbers)
WHAT_IT_SAYS = {"still falling": "not enough teaching: the verdict stays, and an extension is the owner's decision",
                "floored": "does not fit: a true fail",
                "unclear": "between the rule's two numbers: the owner decides",
                "rising": "the loss rose: the rule does not say, the owner decides"}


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


def loss_reading(loss_by_pass, falling=FALLING, floored=FLOORED):
    """The plan's rule for the training loss of a check that teaches: the mean of its last three passes against the mean
    of the three before. `falling` percent under or more: "still falling", not enough teaching. Within `floored` percent:
    "floored", does not fit. Between: "unclear". A loss that rose: "rising". Fewer than six passes, or nothing to compare
    with: None, not read."""
    if len(loss_by_pass) < 6:
        return None
    early, late = sum(loss_by_pass[-6:-3]) / 3.0, sum(loss_by_pass[-3:]) / 3.0
    if early <= 0.0:
        return None
    under = round(100.0 * (1.0 - late / early), 1)
    reading = ("rising" if under < 0 else "still falling" if under >= falling else "floored" if under <= floored else "unclear")
    return {"early": round(early, 4), "late": round(late, 4), "under": under, "reading": reading}


SETTLED = 1.0                                 # the free reading has settled when each of its last two steps is under this many points


def midpoints(passes, every):
    """The passes (counted from 1) after which the pages are also read on the way. None when `every` is 0; never the
    last pass, which has its own reading."""
    return list(range(every, passes, every)) if every > 0 else []


def first_pass(readings):
    """The first pass count after which a reading passes both numbers; None when none does."""
    return min((r["pass"] for r in readings if r.get("verdict") and r["verdict"]["pass"]), default=None)


def proof(readings, passes, step=SETTLED):
    """What the readings prove, by the rule written in the plan before the numbers (9 December at 22:54). WORKS: a
    reading passes both numbers. DOES NOT WORK BY THIS RECIPE: none passes at the last pass and the free reading has
    settled, each of its last two steps under `step` point. NEITHER PROVEN: none passes and it is still climbing.
    NOT READ: fewer than three readings, and none passing."""
    first = first_pass(readings)
    free = [100.0 * r["free"][0] / r["free"][1] for r in readings if r.get("free") and r["free"][1]]
    moves = [round(b - a, 2) for a, b in zip(free[-3:-1], free[-2:], strict=True)] if len(free) >= 3 else []
    words = ("WORKS" if first is not None else "NOT READ" if len(free) < 3 else
             "DOES NOT WORK BY THIS RECIPE" if all(m < step for m in moves) else "NEITHER PROVEN")
    return {"proof": words, "first_pass": first, "moves": moves, "passes": passes}


def proof_line(p: dict) -> str:
    """One line: what the readings prove, in the plan's words."""
    first = p.get("first_pass")
    if first is not None:
        return f"PROOF: WORKS (the first reading that passes both numbers is after pass {first})."
    moves = p.get("moves") or []
    return (f"PROOF: {p['proof']}" + ("" if not moves else
            f" (no reading passes at pass {p.get('passes')}; the free reading moved "
            f"{' and '.join(f'{m:+.2f}' for m in moves)} over its last two steps)."))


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
    out += _reading_lines(res)
    out += _loss_lines(res["loss_by_pass"])
    return "\n".join(out) + "\n"


def _reading_lines(res: dict) -> list[str]:
    """The readings on the way, a line a reading, then the proof. Nothing when there is only one reading."""
    readings = [r for r in res.get("readings") or [] if r.get("verdict")]
    if len(readings) < 2:
        return []
    out = ["", "The readings on the way:"]
    for r in readings:
        vd = r["verdict"]
        n = len(vd["hard_pct"])
        out.append(f"after pass {r['pass']}: {n - len(vd['levels_short']) - len(vd['levels_unread'])} of {n} levels at "
                   f"{HARD_NEED:g}; free {vd['free_pct']:.2f} of 100; the pass's loss {r.get('loss') or 0.0:.4f}"
                   + (" PASS." if vd["pass"] else "."))
    return out + ([proof_line(res["proof"])] if res.get("proof") else [])


def _loss_lines(loss_by_pass) -> list[str]:
    """The loss by pass on the text page, and the plan's reading of it (nothing when no pass was taught)."""
    if not loss_by_pass:
        return []
    out = ["", "The loss by pass (the mean of its lessons): " + " ".join(f"{x:g}" for x in loss_by_pass)]
    read = loss_reading(loss_by_pass)
    if read is not None:
        moved = f"{read['under']:.1f} percent under" if read["under"] >= 0 else f"{-read['under']:.1f} percent up"
        out.append(f"The last three passes against the three before: {moved}. By the plan's rule "
                   f"({FALLING:g} percent is falling, {FLOORED:g} is floored): {read['reading']}. "
                   f"{WHAT_IT_SAYS[read['reading']]}.")
    return out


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


_STYLE = ("body{background:#14171c;color:#e8ecf1;font:20px/1.45 system-ui,sans-serif;margin:24px;max-width:1040px}"
          "h1{font-size:27px;margin:0 0 6px}h2{font-size:22px;margin:28px 0 10px}"
          ".sub,.lab,.val{color:#aab6c5}.val{text-align:right;font-variant-numeric:tabular-nums}.val b{color:#e8ecf1}"
          ".lv{display:grid;grid-template-columns:300px 1fr 1fr 190px;align-items:center;gap:12px;margin:4px 0}"
          ".track{position:relative;background:#22272f;border-radius:4px;height:17px}"
          ".bar{height:17px;border-radius:4px;min-width:1px}.mark{position:absolute;top:-3px;width:2px;height:23px}"
          ".leg{display:flex;flex-wrap:wrap;gap:10px 22px;margin:6px 0 10px;color:#aab6c5}.leg span{display:inline-flex;align-items:center;gap:8px}"
          ".sw{display:inline-block;width:24px;height:15px;border-radius:3px}"
          ".say{background:#1d222b;border-left:5px solid #6ea8fe;padding:10px 14px;margin:10px 0;border-radius:4px}"
          "svg{max-width:100%;height:auto}svg text{fill:#aab6c5;font:15px system-ui,sans-serif}")
LEGEND = (f'<div class="leg"><span><i class="sw" style="background:{BEFORE}"></i>before the lessons</span>'
          f'<span><i class="sw" style="background:{AFTER}"></i>after the lessons</span>'
          f'<span><i class="sw" style="background:{SHORT}"></i>short of the bar</span>'
          f'<span><i class="sw" style="background:{MARK};width:3px"></i>the bar to reach</span></div>')


def _pct(pair) -> float | None:
    """A reading's [right, of] as percent of 100; none when there is nothing to divide by."""
    return 100.0 * pair[0] / pair[1] if pair and pair[1] else None


def _num(x) -> str:
    return "none" if x is None else f"{x:.2f}"


def _track(x, need: float, color: str) -> str:
    """One bar on the scale of 0 to 100, and the bar to reach as a thin mark. Nothing read is a hairline, never a
    bar that looks like zero."""
    width = 0.4 if x is None else max(0.4, min(100.0, x))
    return (f'<div class="track"><div class="bar" style="width:{width:.2f}%;background:{color}"></div>'
            f'<div class="mark" style="left:{need:.0f}%;background:{MARK}"></div></div>')


def _pair(label: str, before, after, need: float) -> str:
    """A line of the picture: its name, a bar before the lessons and a bar after them, the two numbers. The bar after
    is red when it is short of the bar to reach."""
    after_color = AFTER if after is None or after >= need else SHORT
    return (f'<div class="lv"><span class="lab">{label}</span>{_track(before, need, BEFORE)}'
            f'{_track(after, need, after_color)}<span class="val">{_num(before)} to <b>{_num(after)}</b></span></div>')


def _curve(losses: list, read) -> str:
    """The loss pass by pass as one drawing: a point a pass, a line through them, and the two means of the plan's rule as
    dashed lines. A straight scale from zero to the largest loss."""
    w, h, left, top, bottom = 980, 300, 56, 18, 262
    high = max(losses) or 1.0                                                # a check that stopped before its first lesson has a zero here
    def x(i) -> float:
        return left + (w - left - 16) * i / max(1, len(losses) - 1)             # a point a pass

    def y(v) -> float:
        return bottom - (bottom - top) * v / high                               # zero at the foot
    n = len(losses)
    means = ((f"passes {n - 5} to {n - 3}", read["early"], "#a9b4c3"), (f"passes {n - 2} to {n}", read["late"], "#ff9f43")) if read else ()
    return (f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="the loss by pass">'
            + "".join(f'<text x="{x(i):.1f}" y="{h - 8}" text-anchor="middle">{i + 1}</text>' for i in range(n))
            + f'<text x="4" y="{y(losses[0]) + 5:.1f}">{losses[0]:g}</text>'
            + f'<text x="4" y="{y(losses[-1]) + 5:.1f}">{losses[-1]:g}</text>'
            + "".join(f'<line x1="{left}" y1="{y(m):.1f}" x2="{w - 16}" y2="{y(m):.1f}" stroke="{c}" stroke-dasharray="6 5"/>'
                      f'<text x="{w - 16}" y="{max(top + 14, y(m) - 7):.1f}" text-anchor="end" fill="{c}">{name}: {m:.2f}</text>'
                      for name, m, c in means)
            + '<polyline points="' + " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(losses)) + '" fill="none" stroke="#4dd08c" stroke-width="3"/>'
            + "".join(f'<circle cx="{x(i):.1f}" cy="{y(v):.1f}" r="4" fill="#4dd08c"/>' for i, v in enumerate(losses))
            + "</svg>")


def html_page(res: dict) -> str:
    """The picture of one memorise row: the verdict, a bar a level (before and after the lessons, the bar to reach), the
    pages written free, the loss by pass with the plan's reading. Plain HTML and one inline drawing: no script, no
    clock, and the same row always draws the same page."""
    v, before, after = res.get("verdict"), res.get("before"), res.get("after")
    n, losses = res["n_pages"], res.get("loss_by_pass") or []
    levels = sorted((after or before or {}).get("hard", {}), key=int)
    read = loss_reading(losses)
    said = (f'<div class="say" style="border-color:{AFTER if v["pass"] else SHORT}"><b style="font-size:26px">VERDICT: '
            f'{"PASS" if v["pass"] else "FAIL"}</b></div>') if v else f'<div class="say" style="border-color:{SHORT}"><b>STOPPED: {res.get("stopped")}</b></div>'
    short = [f"level {k} ({v['hard_pct'][k]:.2f} of 100)" for k in v["levels_short"]] if v else []
    free_b, free_a = (_pct(before["free"]) if before else None), (_pct(after["free"]) if after else None)
    lines = []
    if v:
        lines.append(f"With the teacher's codes in front, {len(levels) - len(short)} of {len(levels)} levels reach {HARD_NEED:g} of 100 hard units."
                     + (f" Short: {', '.join(short)}." if short else ""))
        lines.append(f"The same {n} pages written free, on its own codes: {_num(free_b)} of 100 tokens before, {_num(free_a)} after. "
                     f"The bar is {TOKENS_NEED:g}: {max(0, -(-int(TOKENS_NEED) * after['free'][1] // 100) - after['free'][0])} tokens short."
                     if after and after["free"][1] else "")
    lines = [s for s in lines if s]
    moved = "not read" if read is None else (
        f"{read['under']:.1f} percent under the three before" if read["under"] >= 0 else f"{-read['under']:.1f} percent up on the three before")
    loss_say = (f'<div class="say">The loss of the last three passes is {moved}. By the plan\'s rule: <b>{read["reading"]}</b>. '
                f'{WHAT_IT_SAYS[read["reading"]]}.</div>') if read else ""
    level_rows = [_pair(f"level {k}", _pct(before["hard"][k]) if before else None, _pct(after["hard"][k]) if after else None, HARD_NEED)
                  for k in levels] or ["<p>Nothing was read before the check stopped.</p>"]
    pooled = [_pair(f"all {n} pages", free_b, free_a, TOKENS_NEED)] if res.get("pages") else []
    page_rows = [_pair(f"page {p['i']}: {p['lang']}, {p['source']}, {p['form']}; hole {p['hole']} tokens", p["before"], p.get("after"), TOKENS_NEED)
                 for p in res.get("pages", [])]
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Check 2, memorise</title>'
            f'<style>{_STYLE}</style></head><body><h1>Check 2, memorise: can it hold {n} pages?</h1>'
            f'<p class="sub">From step {res["step0"]} to step {res["step"]}: {res["steps"]} steps on {res["taught"]} lessons. '
            f'{n} pages, {len(levels)} taught levels, {len(losses)} passes.</p>{said}'
            + "".join(f'<div class="say">{s}</div>' for s in lines) + LEGEND
            + "<h2>1. Hard units right, with the teacher's codes in front (of 100)</h2>"
            + "".join(level_rows)
            + "<h2>2. The same pages written free, on its own codes (tokens right, of 100)</h2>"
            + "".join(pooled + page_rows)
            + "<h2>3. The training loss, pass by pass</h2>"
            + (_curve(losses, read) if losses else "<p>No lesson was taught.</p>") + loss_say + "</body></html>")


def html_from_row(row) -> str:
    """The picture from a row as a dict, or as text (a line of judge.jsonl)."""
    return html_page(json.loads(row) if isinstance(row, str) else row)


def main(argv=None) -> int:
    """`python -m scripts.writer_exp.memorise_test JUDGE_JSONL OUT_HTML`: the last memorise row of the file, drawn again
    without the card."""
    args = sys.argv[1:] if argv is None else argv
    rows = [json.loads(line) for line in Path(args[0]).read_text().splitlines() if line.strip()]
    row = [r for r in rows if r.get("kind") == "memorise"][-1]
    Path(args[1]).write_text(html_page(row))
    print(f"the picture of the memorise row at step {row['step']}: {args[1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
