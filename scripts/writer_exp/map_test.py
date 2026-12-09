"""Check 1, THE MAP (the flag --map N): where the writing dies, and whether the body stands on its own wrong codes
better or worse than on random ones. Read-only: it trains nothing and moves no reading.

What it measures a level (28 to 40), on the judge's own pages, in percent of the HARD units right (a hard unit's
true code is not the level's most common one):
  teacher     the teacher's codes below the level
  rand_r      a share r of the codes below replaced by random codes (r = 0.25, 0.5, 1.0), code by code
  own         the body's own codes below the level, as it writes today
and beside them: the first level at which its own code leaves the teacher's, its confidence against its
correctness, the hole's tokens right when its own codes start at level j, and the raw body alone on the same holes.

The rules were written before any number was seen (docs/design/WRITER_RECIPE_PLAN_2026-12-09.md, 10.4):
  OWN LIKE RANDOM        own within NEAR points of "all random" at RULE_NEAR_LEVELS or more of the 12 levels above 28
  OWN WORSE THAN RANDOM  own more than NEAR points under "all random" at RULE_WORSE_LEVELS or more
  WHERE IT DIES          the first level whose running reading loses LOST points against the teacher's
  KILLERS                the levels whose own codes ALONE cost LOST points or more
  CONFIDENCE LIES        the first level where the confidence gap is LIE points or more
The map is VOID when its reading of the teacher's codes is more than one point from the judge's own row.
"""
from __future__ import annotations

import contextlib
import itertools
import time
from pathlib import Path

import numpy as np
import torch

RATES = (0.25, 0.5, 1.0)
NEAR, LOST, LIE = 5.0, 5.0, 15.0
RULE_NEAR_LEVELS, RULE_WORSE_LEVELS = 9, 4
EDGES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0 + 1e-9)     # the last edge is open: a probability of one is in the last bin
SEED = 20261209
NAMES = ("teacher",) + tuple(f"rand_{r}" for r in RATES) + ("own",)
COLORS = {"teacher": "#6ea8fe", "rand_0.25": "#a9b4c3", "rand_0.5": "#7b8796", "rand_1.0": "#4a5563", "own": "#ff9f43"}
WORDS = {"teacher": "the teacher's codes below", "rand_0.25": "a fourth of the codes random",
         "rand_0.5": "half of the codes random", "rand_1.0": "all the codes random", "own": "its own codes below"}
CURVES = (("teacher_read", "#6ea8fe", "the teacher's codes: the hole reads"),
          ("own_run", "#ff9f43", "its own codes from level 28: the hole reads"),
          ("own_from", "#4dd08c", "its own codes from this level up, the teacher's below"))
_STYLE = ("body{background:#14171c;color:#e8ecf1;font:20px/1.45 system-ui,sans-serif;margin:24px;max-width:1040px}"
          "h1{font-size:27px;margin:0 0 6px}h2{font-size:22px;margin:28px 0 10px}h3{font-size:20px;margin:16px 0 4px;color:#dfe6ee}"
          ".sub,.lab{color:#aab6c5}.lv{display:grid;grid-template-columns:190px 1fr 62px;align-items:center;gap:12px;margin:4px 0}"
          ".bar{height:17px;border-radius:4px;min-width:1px}.val{text-align:right;font-variant-numeric:tabular-nums}"
          ".leg{display:flex;flex-wrap:wrap;gap:10px 22px;margin:4px 0 10px}.leg span{display:inline-flex;align-items:center;gap:8px}"
          ".sw{display:inline-block;width:24px;height:15px;border-radius:3px}"
          ".say{background:#1d222b;border-left:5px solid #6ea8fe;padding:10px 14px;margin:10px 0;border-radius:4px}"
          "svg text{fill:#aab6c5;font:15px system-ui,sans-serif}")


def corrupt(codes, n_below, rate, gen, n_codes):
    """A copy of `codes` (a code tensor a level) where, on the first `n_below` levels only, a share `rate` of the codes is
    replaced by codes drawn uniformly from 0 to n_codes - 1. `gen` (a torch.Generator on the codes' device) makes the
    same draw twice. At rate 0 the copy is the original, value for value."""
    out = [c.clone() for c in codes]
    for i in range(min(n_below, len(out))):
        mask = torch.rand(out[i].shape, generator=gen, device=out[i].device) < rate
        out[i][mask] = torch.randint(0, n_codes, (int(mask.sum()),), generator=gen, device=out[i].device)
    return out


def hits(pred, tgt, conf, top):
    """What one level scored on one batch. `pred` and `tgt`: the codes at the units ([pages, units]). `conf`: the
    probability the body gave its own answer. `top`: the level's most common code; a HARD unit's true code is not it.
    Every unit is counted once. Returns counts and the confidence summed on the hard units."""
    ok, hard = pred == tgt, tgt != top
    return {"right": int(ok.sum()), "units": int(tgt.numel()), "hard_right": int(ok[hard].sum()),
            "hard_units": int(hard.sum()), "hard_conf": float(conf[hard].sum())}


def merge(rows):
    """The sums of several `hits`, over every key."""
    return {k: sum(r[k] for r in rows) for k in rows[0]} if rows else {}


def pct(a, b):
    """`a` of `b`, in percent, two places."""
    return round(100.0 * a / max(1, b), 2)


def table(conf, ok):
    """The reliability table: per confidence bin, its units, their mean confidence and how many were right (percent).
    Means over units, never over batches."""
    conf, ok = np.asarray(conf, dtype=float), np.asarray(ok, dtype=bool)
    rows = []
    for lo, hi in itertools.pairwise(EDGES):
        m = (conf >= lo) & (conf < hi)
        n = int(m.sum())
        rows.append({"lo": lo, "hi": min(hi, 1.0), "units": n,
                     "conf": round(float(conf[m].mean()), 4) if n else None,
                     "acc": round(100.0 * float(ok[m].mean()), 2) if n else None})
    return rows


def gap(rows):
    """The confidence gap in points: each bin weighted by its units, the distance between the confidence shown and
    how often the body was right (the expected calibration error, times 100)."""
    n = sum(r["units"] for r in rows)
    far = sum(r["units"] * abs(r["conf"] - r["acc"] / 100.0) for r in rows if r["units"])
    return round(100.0 * far / n, 2) if n else 0.0


def verdicts(teacher, rand_all, own, teacher_read, own_run, own_from, full, gaps_own, levels):
    """The readings, by the rules written before the numbers. `teacher`, `rand_all` and `own`: hard units right a
    level (percent). `teacher_read` and `own_run`: the hole's tokens right after each level, the teacher's codes and
    the body's own from the first level on. `own_from[j]`: tokens right with its own codes from level j upward and
    the teacher's below. `full`: the teacher's own reading after the last level."""
    above = [k for k in levels if k > levels[0]]          # at the first level its own codes ARE the teacher's
    near = [k for k in above if own[k] >= rand_all[k] - NEAR]
    worse = [k for k in above if own[k] < rand_all[k] - NEAR]
    nxt = {k: (own_from.get(k + 1, full)) for k in levels}
    alone = {k: round(nxt[k] - own_from[k], 2) for k in levels}
    return {"own_like_random": len(near) >= RULE_NEAR_LEVELS, "levels_near_random": len(near),
            "own_worse_than_random": len(worse) >= RULE_WORSE_LEVELS, "levels_worse_than_random": len(worse),
            "dies_at": next((k for k in levels if teacher_read[k] - own_run[k] >= LOST), None),
            "killers": [k for k in levels if alone[k] >= LOST], "alone": alone,
            "confidence_lies_at": next((k for k in levels if gaps_own[k] >= LIE), None)}


def text_page(step, levels, groups, rows, first_wrong, verdicts_, bar):
    """The one page of the map: a line a level, the readings, the bar. It carries no clock; its file's name does."""
    v = verdicts_
    out = [(f"CHECK 1, THE MAP. step {step}. Levels {levels[0]} to {levels[-1]}. Percent of the hard units right "
           f"(the true code is not the level's most common code)."),
           (f"Rules, written before the numbers: NEAR {NEAR} points at {RULE_NEAR_LEVELS} or more of the "
           f"{len(levels) - 1} levels above {levels[0]}; OWN WORSE: more than {NEAR} under at {RULE_WORSE_LEVELS} "
           f"or more; LOST {LOST} points; LIE {LIE} points."),
           ("level | groups | teacher's codes below | a fourth random | half random | all random | its own codes below | "
           "confidence gap teacher / own | first wrong here (pages) | the hole reads: teacher | own from the first "
           "level | own from this level | this level alone costs")]
    out += [f"level {k} | {groups[k]} | {r['teacher']} | {r['rand_0.25']} | {r['rand_0.5']} | {r['rand_1.0']} | "
            f"{r['own']} | {r['gap_teacher']} / {r['gap_own']} | {r['first_wrong']} | {r['teacher_read']} | "
            f"{r['own_run']} | {r['own_from']} | {r['alone']}" for k, r in ((k, rows[k]) for k in levels)]
    out += ["", "READINGS",
            (f"own like random: {'YES' if v['own_like_random'] else 'no'} "
            f"({v['levels_near_random']} of {len(levels) - 1} levels within {NEAR} points of all-random)"),
            (f"own worse than random: {'YES' if v['own_worse_than_random'] else 'no'} "
            f"({v['levels_worse_than_random']} levels more than {NEAR} under)"),
            (f"where the writing dies: {v['dies_at'] if v['dies_at'] is not None else 'nowhere'} "
            f"(the first level that loses {LOST} points against the teacher's reading)"),
            f"killers (a level whose own codes alone cost {LOST} points or more): {v['killers'] or 'none'}",
            (f"confidence lies at: {v['confidence_lies_at'] if v['confidence_lies_at'] is not None else 'nowhere'} "
            f"(a gap of {LIE} points or more)"),
            (f"first level its own code leaves the teacher's, in pages: "
            f"{dict(sorted(first_wrong.items(), key=lambda kv: str(kv[0])))}"),
            "harness: the map is void when its reading of the teacher's codes is more than one point from the judge's"]
    langs = ", ".join(f"{l} {x}" for l, x in (bar.get("langs") or {}).items())
    out += ["", "THE BAR (tokens right in the same holes)",
            f"raw body alone, greedy: {bar['raw']}; the body through codes: {bar['codes']}; pages {bar['pages']}"
            + (f"; {langs}" if langs else "")]
    return "\n".join(out) + "\n"


def write(out, step, text):
    """The page under `<out>/examples/`, named by its step and the clock. A second page in the same second gets its
    own name, so no earlier page is ever rewritten."""
    folder = Path(out) / "examples"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"map_step_{step}_{time.strftime('%H%M%S')}.txt"
    n = 2
    while path.exists():
        path = folder / f"map_step_{step}_{time.strftime('%H%M%S')}_{n}.txt"
        n += 1
    path.write_text(text)
    return path


def _num(x):
    """A number for the page: plain, and `none` for nothing."""
    return "none" if x is None else f"{x:g}"


def _bar_row(label, color, value):
    """One bar with its label at the left and its number at the right. A zero shows a hairline, so the row is seen."""
    return (f'<div class="lv"><div class="lab">{label}</div><div class="bar" style="width:{max(0.4, float(value)):.2f}%;'
            f'background:{color}"></div><div class="val">{_num(value)}</div></div>')


def _curves(levels, rows):
    """Three lines over the levels: where the reading of the hole stands after each level."""
    width, height, x0, bottom = 980, 340, 52, 306
    x = {k: x0 + i * (width - x0 - 16) / max(1, len(levels) - 1) for i, k in enumerate(levels)}
    y = lambda v: bottom - float(v) * (bottom - 14) / 100.0
    out = [f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="the hole reads">']
    out += [f'<line x1="{x0}" y1="{y(t)}" x2="{width - 8}" y2="{y(t)}" stroke="#2a313c"/>'
            f'<text x="8" y="{y(t) + 5}">{t}</text>' for t in (0, 25, 50, 75, 100)]
    out += [f'<text x="{x[k] - 10}" y="{height - 8}">{k}</text>' for k in levels]
    out += [f'<polyline fill="none" stroke="{c}" stroke-width="3.5" stroke-linejoin="round" points="'
            + " ".join(f"{x[k]:.1f},{y(rows[k][key]):.1f}" for k in levels) + '"/>' for key, c, _ in CURVES]
    legend = "".join(f'<span><i class="sw" style="background:{c}"></i>{name}</span>' for _, c, name in CURVES)
    return f'<div class="leg">{legend}</div>' + "".join(out) + "</svg>"


def html_page(step, levels, groups, rows, verdicts_, bar):
    """The map as one picture on a dark page: a block a level, five bars a block; under it the hole's reading after
    each level; then what one level's own codes cost alone; then the readings and the bar. Plain HTML and inline SVG,
    no script, no clock. The same input gives the same page."""
    v = verdicts_
    head = (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>The map, step {step}</title>'
            f'<style>{_STYLE}</style></head><body><h1>Check 1, the map. Step {step}.</h1>'
            '<p class="sub">Levels 28 to 40. Of 100 hard units, how many codes are right, by what stands under the '
            f'level. {bar["pages"]} pages, one seed. Hard: the true code is not the level\'s most common one.</p>'
            '<div class="leg">' + "".join(f'<span><i class="sw" style="background:{COLORS[n]}"></i>{WORDS[n]}</span>' for n in NAMES)
            + "</div>")
    blocks = "".join(f"<h3>level {k} · {groups[k]} groups</h3>"
                     + "".join(_bar_row("", COLORS[n], rows[k][n]) for n in NAMES) for k in levels)
    alone = "".join(_bar_row(f"level {k}", "#ef6a6a" if v["alone"][k] >= LOST else "#5b6675", v["alone"][k]) for k in levels)
    says = "".join(f'<div class="say">{line}</div>' for line in (
        f"<b>Where the writing dies:</b> level {_num(v['dies_at'])}.",
        f"<b>Levels whose own codes alone cost {LOST:g} points or more:</b> {', '.join(str(k) for k in v['killers']) or 'none'}.",
        f"<b>Its confidence first lies at level:</b> {_num(v['confidence_lies_at'])}.",
        (f"<b>Its own codes read like random ones:</b> {'yes' if v['own_like_random'] else 'no'} "
         f"({v['levels_near_random']} of {len(levels) - 1} levels).")))
    the_bar = (_bar_row("the raw body alone", "#6ea8fe", bar["raw"]) + _bar_row("the body through codes", "#ff9f43", bar["codes"])
               + "".join(_bar_row(l, "#7b8796", x) for l, x in (bar.get("langs") or {}).items()))
    return (head + "<h2>Codes right, by what stands under the level</h2>" + blocks
            + "<h2>The hole reads: tokens right after each level</h2>" + _curves(levels, rows)
            + "<h2>What one level costs when it carries its own codes</h2>" + alone
            + "<h2>The readings</h2>" + says + "<h2>The bar: tokens right in the same holes</h2>" + the_bar + "</body></html>\n")


def html_from_row(row):
    """The picture of a judge row as saved. JSON turns level numbers into strings; they are turned back."""
    m = row["map"]
    v = dict(m["verdicts"], alone={int(k): x for k, x in m["verdicts"]["alone"].items()})
    return html_page(row["step"], [int(k) for k in m["levels"]], {int(k): g for k, g in m["groups"].items()},
                     {int(k): r for k, r in m["rows"].items()}, v, m["bar"])


def main(argv=None):
    """`python -m scripts.writer_exp.map_test JUDGE_JSONL OUT_HTML`: the picture of the last row's map."""
    import json
    import sys

    a = sys.argv[1:] if argv is None else argv
    row = json.loads(Path(a[0]).read_text().strip().splitlines()[-1])
    Path(a[1]).write_text(html_from_row(row), encoding="utf-8")
    return 0


@contextlib.contextmanager
def raw_body(layers):
    """Every LoRA scale at zero while the block runs, so the body is the raw one. Each scale is put back after, even
    on an error. `layers`: the LoRA layers (the trainer keeps them in `self.loras`)."""
    scales = [(m, m.scale) for m in layers]
    for m, _ in scales:
        m.scale = 0.0
    try:
        yield scales
    finally:
        for m, s in scales:
            m.scale = s


def bar(raw_fill, ctxs, pages, span, langs=None):
    """The raw body alone on the judge's own holes. `raw_fill(ctx, n)` writes the n tokens of a hole greedily. Scored
    against the true tokens a page at a time, then the mean over the pages and a language at a time."""
    rows = []
    for i, page in enumerate(np.asarray(pages)):
        truth = np.asarray(page[span[0]:span[1]], dtype=np.int64)
        written = np.asarray(raw_fill(ctxs[i], len(truth))[:len(truth)], dtype=np.int64)
        rows.append({"page": i, "lang": langs[i] if langs else None,
                     "raw": round(100.0 * int((written == truth).sum()) / max(1, len(truth)), 2)})
    out = {"raw": round(float(np.mean([r["raw"] for r in rows])), 2) if rows else 0.0, "pages": rows}
    names = sorted({r["lang"] for r in rows if r["lang"]})
    out["langs"] = {n: round(float(np.mean([r["raw"] for r in rows if r["lang"] == n])), 2) for n in names}
    return out


if __name__ == "__main__":
    raise SystemExit(main())
