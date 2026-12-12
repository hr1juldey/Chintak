"""The morning report of the predictor ladder, from the rungs' own summary files: nothing typed by hand.

    uv run python scripts/writer_exp/predictor_report.py --runs r1,r1g,r1b,r2          (the lines)
    uv run python scripts/writer_exp/predictor_report.py --runs r1,r1g,r1b,r2 --json   (the numbers, for a reader)
    uv run python scripts/writer_exp/predictor_report.py --runs r1,r1g,r1b,r2 --markdown (the tables, for the research page)

Every number comes from runs/predictor/<name>/summary.json. A rung with no file is said missing, never skipped
in silence."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs" / "predictor"
WRITER_ROW = ROOT / "runs" / "checks" / "kinds1100" / "judge.jsonl"   # the writer's own judge row, step 11,000
sys.path.insert(0, str(ROOT))
from scripts.writer_exp import predictor_train as PT


def f(x, digits: int = 3) -> str:
    """A number for a line: None says so, a number keeps `digits`, no trailing zeros to mislead."""
    return "none" if x is None else f"{float(x):.{digits}f}"


def spread_text(s: dict | None) -> str:
    """'mean (low, high)' of a spread, in its own units."""
    return "none" if not s else f"{f(s['mean'])} (low {f(s['low'])}, high {f(s['high'])}, n {s['n']})"


def gain_text(g) -> str:
    """A gain as a summary file keeps it: a spread (mean, low, high), or one mean with no spread."""
    return spread_text(g) if isinstance(g, dict) else f"{f(g)} (one mean, no spread kept)"


def rung_lines(name: str, s: dict, writer: dict) -> list[str]:
    """One rung's marks, the writer's beside each."""
    spec, exam = s["spec"], s["exam48"]
    out = [(f"{name}: width {spec['width']}, {spec['layers']} layers, {s['parameters']:,} parameters, {s['steps_run']} steps, "
            f"{f(s['pace_s_per_step'], 2)} s a step"),
           f"  gain {spread_text(exam['gain'])} nats; the writer's is {writer['gain']}",
           (f"  level 32 {spread_text(exam['l32'])} percent of codes right; the writer's is {writer['level32']}, the floor "
            f"{exam['row']['floor32']}")]
    free = s.get("free")
    out.append(f"  free writing: own codes {spread_text(free)} percent of tokens right; the writer's is {writer['free']}; "
               f"the teacher's codes read {f(free['teacher']['mean']) if free else 'none'}"
               if free else "  free writing: not measured in this rung")
    out.append(f"  against the writer, by the bounds: codes {place(exam['l32'], writer['level32'])}, "
               f"gain {place(exam['gain'], writer['gain'])}"
               + (f", free writing {place(free, writer['free'])}" if free else ""))
    out.append("  by language, level 32 percent: " + ", ".join(f"{k} {f(v.get('level32_pct') if isinstance(v, dict) else v)} ({v.get('pages', '?')} pages)" for k, v in exam["by_lang"].items()))
    held, seen = s.get("held240"), s.get("train240")
    out.append(f"  held-out gain {gain_text(held['gain']) if held else 'none'}; the same count of training pages "
               f"{gain_text(seen['gain']) if seen else 'none'}; a held-out page costs {f(s.get('memorise_gap'))} nats more")
    verdict = s.get("verdict") or ["none of the plan's readings"]
    out.append(f"  reading: {verdict}; the last training loss {f(s.get('last_train_loss'))}")
    return out


def writer_row() -> dict | None:
    """The writer's own judge row (its level by level table), or None when the file is away."""
    if not WRITER_ROW.exists():
        return None
    rows = [json.loads(line) for line in WRITER_ROW.read_text().splitlines() if line.strip()]
    return next((r for r in rows if r.get("kind") == "judge"), rows[0] if rows else None)


def _level_line(k: int, key: str, spec: str, rest: list[str], order: list[str], summaries: dict, w: dict) -> str:
    """One level's line: the writer first, then every rung under its rung's short name."""
    cells = [f"  writer {format(w[key][k - 1], spec)}"]
    for n, name in zip(rest, order, strict=True):
        cells.append(f"  {n:>3} {format(summaries[name]['exam48']['row'][key][k - 1], spec)}")
    return "  " + f"{k:<3d}" + "".join(cells)


def level_blocks(order: list[str], summaries: dict, w: dict) -> list[str]:
    """The taught band a level a line, the writer first: the gain in nats, then the codes right in percent.
    Narrow on purpose (68 characters with four rungs): the owner reads this in a terminal."""
    rest = [name[1:] if name[1:] in PT.RUNGS else name for name in order]
    band = range(PT.TAUGHT[0], PT.TAUGHT[-1] + 1)
    head = "  lvl  writer" + "".join(f"  {n:>3}" for n in rest)
    gains = [_level_line(k, "level_gain", "+.3f", rest, order, summaries, w) for k in band]
    pcts = [_level_line(k, "level_pct", "5.1f", rest, order, summaries, w) for k in band]
    return ["the band level by level, gain in nats over the reference entropy:", head] + gains + \
           ["the band level by level, codes right in percent:", head] + pcts


def _pair(s: dict) -> str:
    """'mean (low, high)' for a table cell."""
    return f"{f(s['mean'])} ({f(s['low'])}, {f(s['high'])})"


def _md_row(k: int, key: str, spec: str, leads: list[str], order: list[str], summaries: dict) -> str:
    """One level's table row: the lead cells (the floor, the writer), then every rung."""
    cells = leads + [format(summaries[name]["exam48"]["row"][key][k - 1], spec) for name in order]
    return "| " + f"{k} | " + " | ".join(cells) + " |"


def _lang_row(name: str, s: dict) -> str:
    """One rung's row: level 32 codes right, a language."""
    return f"| {name} | " + " | ".join(f"{v['level32_pct']:.2f}" for v in s["exam48"]["by_lang"].values()) + " |"


def _curve_row(name: str, s: dict) -> str:
    """One rung's curve: the exam steps, then the gain and the level 32 at those steps."""
    c = s["curve"]
    steps = ", ".join(str(p["step"]) for p in c)
    gains = ", ".join(f"{p['gain']:+.3f}" for p in c)
    pcts = ", ".join(f"{p['level32_pct']:.2f}" for p in c)
    return f"| {name} | {steps} | {gains} | {pcts} |"


def _split_row(name: str, gains: list) -> str:
    """Where a model's band gain sits: summed over levels 28 to 36, over 37 to 40, and the band's mean."""
    a, b = sum(gains[PT.TAUGHT[0] - 1:36]), sum(gains[36:PT.TAUGHT[-1]])
    return f"| {name} | {a:+.3f} | {b:+.3f} | {(a + b) / len(PT.TAUGHT):+.3f} |"


def markdown_tables(order: list[str], summaries: dict[str, dict], w: dict | None = None) -> str:
    """The same reading as markdown tables, for the research page: made from the files again, never typed by hand."""
    first = next(iter(summaries.values()))
    floor, band = first["baseline"]["floor_pct"], range(PT.TAUGHT[0], PT.TAUGHT[-1] + 1)
    marks = ["| run | parameters | steps | minutes | gain (low, high) | level 32 (low, high) | free writing (low, high) | held-out gain | memorise gap | levels above 0 |",
             "|" + "---|" * 10]
    for name in order:
        s, e = summaries[name], summaries[name]["exam48"]
        marks.append(f"| {name} | {s['parameters']:,} | {s['steps_run']} | {f(s['seconds'] / 60, 1)} | {_pair(e['gain'])} | {_pair(e['l32'])} | "
                     f"{_pair(s['free'])} | {f(s['held240']['gain']['mean'])} | {f(s['memorise_gap'])} | {e['row']['above']} |")
    cols = ["writer", *order]
    gains = ["| level | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    gains += [_md_row(k, "level_gain", "+.3f", [f"{w['level_gain'][k - 1]:+.3f}" if w else "none"], order, summaries) for k in band]
    pcols = ["the floor", *cols]
    pcts = ["| level | " + " | ".join(pcols) + " |", "|" + "---|" * (len(pcols) + 1)]
    pcts += [_md_row(k, "level_pct", ".1f", [f"{floor[k - 1]:.1f}", f"{w['level_pct'][k - 1]:.1f}" if w else "none"], order, summaries) for k in band]
    where = ["| model | levels 28 to 36, gain summed | levels 37 to 40, gain summed | band mean |", "|" + "---|" * 4,
             _split_row("writer", w["level_gain"]) if w else "| writer | none | none | none |"]
    where += [_split_row(name, summaries[name]["exam48"]["row"]["level_gain"]) for name in order]
    langs = ["| run | " + " | ".join(first["exam48"]["by_lang"]) + " |", "|" + "---|" * (len(first["exam48"]["by_lang"]) + 1)]
    langs += [_lang_row(name, summaries[name]) for name in order]
    curves = ["| run | exam steps | gain at those steps | level 32 at those steps |", "|" + "---|" * 4]
    curves += [_curve_row(name, summaries[name]) for name in order]
    titles = ("The marks (judge pages; low and high bound the mean over pages)", "The band level by level: gain in nats over the reference entropy",
              "The band level by level: codes right in percent", "Where the band's gain sits",
              "By language (level 32, codes right, judge pages a language)", "The curves")
    blocks = [marks, gains, pcts, where, langs, curves]
    return "\n\n".join(t + "\n\n" + "\n".join(b) for t, b in zip(titles, blocks, strict=True)) + "\n"


def report_lines(order: list[str], summaries: dict[str, dict], w: dict | None = None) -> list[str]:
    """The whole ladder, short numbered lines. `order` are display names; `summaries` the parsed files;
    `w` the writer's judge row (level_blocks), when there is one."""
    first = next(iter(summaries.values()))
    writer = first["writer"]
    floor = first["rung0"]
    out = [(f"yardstick: the writer's own judge pages and floor. The writer: gain {writer['gain']} nats, level 32 {writer['level32']} "
            f"percent, free writing {writer['free']} percent (its teacher {writer['teacher_free']})."),
           (f"the floor, a frequency-only head, measured: gain {f(floor['gain'])}; the banks alone say {f(floor['expected']['gain'])}, "
            f"of which {f(floor['expected']['unseen_cost'])} is the cost of codes the reference pages never showed."),
           "so a gain here is nats over the reference pages' entropy; guessing itself sits about 0.23 under that line."]
    for name in order:
        out += rung_lines(name, summaries[name], writer)
    if "1" in {str(summaries[n]["rung"]) for n in summaries} and "2" in {str(summaries[n]["rung"]) for n in summaries}:
        one = next(summaries[n] for n in summaries if str(summaries[n]["rung"]) == "1")
        two = next(summaries[n] for n in summaries if str(summaries[n]["rung"]) == "2")
        out.append(f"the ladder, rung 1 against rung 2 on the codes alone: {ladder_reading(one['exam48'], two['exam48'])}")
    if w is not None:
        out += level_blocks(order, summaries, w)
    return [f"{i}. {line}" if not line.startswith("  ") else line for i, line in enumerate(out, 1)]


def place(spread: dict, writer: float) -> str:
    """Where a mark sits against the writer's, by the bounds of its spread: above, below, or at it (inside)."""
    if spread["low"] > writer:
        return "above"
    return "below" if spread["high"] < writer else "at"


def ladder_reading(one: dict, two: dict) -> str:
    """The plan's (b) and (c) by their letter, from two exams. (b): rung 1 sits at the writer and rung 2 is above it.
    (c): both sit at the writer, inside the spread. A rung that is above the writer by less than the plan's margin
    is none of the two: said so. It is never bent into (c)."""
    where = [place(one["l32"], PT.WRITER["level32"]), place(two["l32"], PT.WRITER["level32"])]
    if where == ["at", "above"]:
        return "(b): rung 1 sits at the writer, rung 2 is clearly above it on codes"
    if where == ["at", "at"]:
        return "(c): both rungs sit at the writer on codes, inside the spread"
    return f"no reading (b) or (c) by the letter: on codes rung 1 sits {where[0]} the writer, rung 2 {where[1]}"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", required=True, help="comma separated run names under runs/predictor/")
    p.add_argument("--json", action="store_true", help="the numbers as JSON instead of the lines")
    p.add_argument("--markdown", action="store_true", help="the reading as markdown tables, for the research page")
    a = p.parse_args(argv)
    order, summaries, missing = [], {}, []
    for name in a.runs.split(","):
        file = RUNS / name / "summary.json"
        if not file.exists():
            missing.append(name)
            continue
        order.append(name)
        summaries[name] = json.loads(file.read_text())
    if missing:
        print("MISSING, no summary: " + ", ".join(missing), file=sys.stderr)
        return 2
    if a.markdown:
        print(markdown_tables(order, summaries, writer_row()), end="")
        return 0
    if a.json:
        print(json.dumps({n: {k: summaries[n].get(k) for k in ("rung", "spec", "parameters", "steps_run", "pace_s_per_step", "exam48",
                                                               "free", "held240", "memorise_gap", "verdict", "rung0")} for n in order}, indent=1))
        return 0
    print("\n".join(report_lines(order, summaries, writer_row())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
