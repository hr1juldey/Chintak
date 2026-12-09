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
