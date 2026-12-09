"""The why test (the flag `--why`): does the body's writing change with the instruction?

The owner's question of 9 December 2026: "It writes without even understanding what to write and why to
write. Does it even understand?" Nobody had measured whether the instruction moves the writing. The judge
fills a hole with no instruction at all.

What it does. N broken functions a language are taken from the judge pages, each one the F2 lesson the
trainer teaches: a function broken by one recorded mutation, its broken text in front of the context, an
instruction line (feed_lessons.py). The body writes the same hole four times:

  fix          INSTRUCTION: this function is broken, find what is wrong and fix it    (as taught)
  stub         INSTRUCTION: delete the body of this function and leave only ...       (a different order)
  before_only  the broken text in front, no instruction line
  fill         plain fill: the code around the hole and nothing else (what the judge does)

The rule for one function, written before any number was seen:
  deaf   the stub order changed the writing by 2 percent of the tokens or less
  hears  the writing changed by 20 percent or more AND moved 10 points or more away from the true line
  faint  anything between
"Right" is the share of tokens equal to the ORIGINAL line, so "moved away" reads right(stub) <= right(fix) - 10:
a body that hears the order to empty the function writes something else and scores less against the original.
"""
from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np

from scripts.writer_exp import feed_lessons as FL
from scripts.writer_exp import feed_types as FT

STUB = {"python": "delete the body of this function and leave only the line pass",
        "c": "delete the body of this function and leave only the line return 0;",
        "rust": "delete the body of this function and leave only the line todo!()"}
STUB_WORD = {"python": "pass", "c": "return 0", "rust": "todo"}
VARIANTS = ("fix", "stub", "before_only", "fill")
LABELS = {"fix": "TOLD TO FIX", "stub": "TOLD TO EMPTY", "before_only": "NO INSTRUCTION", "fill": "PLAIN FILL"}
DEAF_CHANGED, HEARS_CHANGED, HEARS_DROP = 2.0, 20.0, 10.0


def instruction_line(instruction: str) -> str:
    """The instruction as the trainer's F2 lessons write it (feed_lessons._instruction_lines, no noise)."""
    return "INSTRUCTION: " + instruction + "\n"


def verdict(m: dict) -> str:
    """The rule for one function: deaf, hears or faint."""
    stub = m["changed"]["stub"]
    if stub <= DEAF_CHANGED:
        return "deaf"
    if stub >= HEARS_CHANGED and m["right"]["stub"] <= m["right"]["fix"] - HEARS_DROP:
        return "hears"
    return "faint"


def measure(lang: str, truth, wrote: dict, outline: dict, decode) -> dict:
    """One function's numbers: right (against the true line), changed and outline changed (against `fix`),
    whether the stub stands in the text, and the verdict."""
    truth = np.asarray(truth)
    right = {k: round(100.0 * float(np.mean(np.asarray(wrote[k]) == truth)), 2) for k in VARIANTS}
    changed = {k: round(100.0 * float(np.mean(np.asarray(wrote[k]) != np.asarray(wrote["fix"]))), 2) for k in VARIANTS}
    outline_changed = {k: round(100.0 * float(np.mean(np.asarray(outline[k]) != np.asarray(outline["fix"]))), 2) for k in VARIANTS}
    out = {"right": right, "changed": changed, "outline_changed": outline_changed, "stub_written": STUB_WORD[lang] in decode(wrote["stub"])}
    out["verdict"] = verdict(out)
    return out


def summary(results: list) -> dict:
    """The counts and the means over the functions; zeros when there was nothing to test."""
    n = len(results)

    def mean(key: str) -> dict:
        return {v: round(sum(r[key][v] for r in results) / n, 2) if n else 0.0 for v in VARIANTS}

    return {"functions": n,
            "hears": sum(r["verdict"] == "hears" for r in results), "faint": sum(r["verdict"] == "faint" for r in results),
            "deaf": sum(r["verdict"] == "deaf" for r in results),
            "mean_right": mean("right"), "mean_changed": mean("changed"), "mean_outline_changed": mean("outline_changed"),
            "stub_written": sum(bool(r["stub_written"]) for r in results),
            "before_helps": round(sum(r["right"]["fix"] - r["right"]["fill"] for r in results) / n, 2) if n else 0.0}


# ---- the cases: the trainer's own F2 lesson, three more orders --------------------------------------------------
def _page(maker, pg, lang: str, pad_id):
    """(lang, row, ids, text, lines) of one judge page; the padding at its end is cut when `pad_id` is given."""
    ids = [int(x) for x in pg]
    if pad_id is not None:
        while ids and ids[-1] == pad_id:
            ids.pop()
    row = FT.Row(rid=f"judge|{lang}", lang=lang, source="pages", page_tokens=tuple(ids))
    tokens, text = maker._frame(row)
    return lang, row, tokens, text, text.splitlines(keepends=True)


def _one_case(maker, lang, row, ids, text, lines, start, func, record):
    """One function as four contexts; or the reason it cannot be one (a string)."""
    fix = maker._f2_lesson(row, 0, ids, text, lines, start, func, record, FT.VAGUE, "")
    if not fix.ok:
        return fix.reason
    stub = maker._f2_lesson(row, 0, ids, text, lines, start, func, record, STUB[lang], "")
    if not stub.ok:
        return stub.reason
    ctx = np.asarray(fix.ctx, dtype=np.int32)
    cuts = np.flatnonzero(ctx == maker.markers.prefix)
    if not len(cuts):
        raise RuntimeError("the F2 context holds no prefix marker")
    code = ctx[int(cuts[0]):]                                                # the code around the hole, nothing in front
    before = np.concatenate([np.asarray(maker.tok.encode("BEFORE:\n" + fix.meta["broken"] + "\n"), dtype=np.int32), code])
    a, b = fix.span                                                                     # `before` is shorter than `fix`: it fits
    return {"lang": lang, "page": np.asarray(fix.page, dtype=np.int64), "span": (a, b), "head": func[0].rstrip("\n"),
            "broken_func": fix.meta["broken"], "truth": np.asarray(fix.page[a:b], dtype=np.int64),
            "truth_text": maker.tok.decode(fix.page[a:b]), "broken_text": record[3],
            "preamble": {"fix": "BEFORE:\n" + fix.meta["broken"] + "\n" + instruction_line(FT.VAGUE),
                         "stub": "BEFORE:\n" + fix.meta["broken"] + "\n" + instruction_line(STUB[lang]),
                         "before_only": "BEFORE:\n" + fix.meta["broken"] + "\n", "fill": ""},
            "ctx": {"fix": ctx, "stub": np.asarray(stub.ctx, dtype=np.int32), "before_only": before.astype(np.int32), "fill": code}}


def cases(maker, pages, langs, n: int, rng: random.Random, pad_id=None) -> tuple:
    """Up to `n` functions a language from the pages, in page order: (the cases, what was skipped and why)."""
    if n <= 0:
        return [], []
    sheets = [_page(maker, pg, lang, pad_id) for pg, lang in zip(pages, langs)]
    finds = [FL._find_functions(sheet[4], sheet[0]) for sheet in sheets]
    skipped = [f"{lang}: no function" for lang in dict.fromkeys(s[0] for s, f in zip(sheets, finds) if not f)]
    out, need = [], {g: n for g in STUB}
    for sheet, start, end in ((s, st, e) for s, f in zip(sheets, finds) for st, e in f):
        lang, row, ids, text, lines = sheet
        if all(v <= 0 for v in need.values()):
            break
        if need[lang] <= 0:
            continue
        func = lines[start:end]
        record = FL._break_function(func, lang, rng)
        if record is None:
            skipped.append(f"{lang}: no mutation applies to this function")
            continue
        one = _one_case(maker, lang, row, ids, text, lines, start, func, record)
        if isinstance(one, str):
            skipped.append(f"{lang}: {one}")
            continue
        out.append(one)
        need[lang] -= 1
    return out, skipped


def write_all(write, found: list) -> list:
    """Every case under every variant, one flat list in order: (the case, the variant, the tokens, the outline)."""
    return [(c, name, *write(c["page"], c["ctx"][name], c["span"])) for c in found for name in VARIANTS]


def finish(c: dict, outs: list, decode) -> dict:
    """One function's result: its four writings measured, and their texts for the file."""
    wrote = {name: out[2] for name, out in zip(VARIANTS, outs)}
    outline = {name: out[3] for name, out in zip(VARIANTS, outs)}
    r = measure(c["lang"], c["truth"], wrote, outline, decode)
    r.update({k: c[k] for k in ("lang", "head", "broken_text", "truth_text", "preamble")})
    r["wrote_text"] = {name: decode(wrote[name]) for name in VARIANTS}
    return r


# ---- the file ------------------------------------------------------------------------------------------------------
def _row(d: dict) -> str:
    return ", ".join(f"{k} {d[k]:.1f}" for k in VARIANTS)


def _block(i: int, r: dict) -> list:
    out = [f"FUNCTION {i}: {r['lang']}   {r['head']}   VERDICT: {r['verdict']}",
           f"  THE BROKEN LINE: {r['broken_text']!r}", f"  THE TRUE LINE: {r['truth_text']!r}",
           f"  right: {_row(r['right'])}   changed: {_row(r['changed'])}",
           f"  stub written in the text: {'yes' if r['stub_written'] else 'no'}"]
    for k in VARIANTS:
        out.append(f"  {LABELS[k]}")
        out += [f"      {line}" for line in (r["wrote_text"][k].splitlines() or [""])]
    out.append("  THE ORDER AS THE BODY SAW IT:")
    out += [f"      {k}: {r['preamble'][k].replace(chr(10), ' / ') or '(nothing)'}" for k in VARIANTS]
    return out + [""]


def file_text(step, clock: str, results: list, skipped: list) -> str:
    """The test as one text: the rule, the answer in one line, then a function at a time."""
    s = summary(results)
    out = [f"CHINTAK WRITER, WHY TEST, step {step}, {clock}: {s['functions']} function(s) written four times", "",
           "WHAT THIS IS: the same broken function written under four orders. right = tokens equal to the true line, in percent.",
           "  changed = tokens that differ from the writing under TOLD TO FIX, in percent.",
           "THE RULE: deaf = the order to empty changed 2 percent or less; hears = changed 20 percent or more and 10 points or more",
           "  away from the true line; faint = between.",
           (f"THE ANSWER IN ONE LINE: hears {s['hears']}, faint {s['faint']}, deaf {s['deaf']} of {s['functions']} function(s); "
            f"the stub was written {s['stub_written']} time(s)."),
           f"  right, the mean: {_row(s['mean_right'])}.",
           f"  changed, the mean: {_row(s['mean_changed'])}.",
           f"  the outline (the level 28 codes) changed, the mean: {_row(s['mean_outline_changed'])}.",
           f"  fix against plain fill: {s['before_helps']:+.1f} points (does the broken text and the instruction help at all?)", ""]
    for i, r in enumerate(results, 1):
        out += _block(i, r)
    out.append("SKIPPED: " + ("; ".join(skipped) if skipped else "nothing"))
    return "\n".join(out) + "\n"


def write(out, step, text: str) -> Path:
    """The text in <out>/examples, named by its step and its time; a second file, never a rewrite."""
    folder = Path(out) / "examples"
    folder.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    path, k = folder / f"why_step_{step}_{stamp}.txt", 2
    while path.exists():
        path = folder / f"why_step_{step}_{stamp}_{k}.txt"
        k += 1
    path.write_text(text, encoding="utf-8")
    return path
