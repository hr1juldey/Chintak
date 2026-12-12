"""The morning report of the predictor ladder, from the rungs' own summary files: nothing typed by hand.

    uv run python scripts/writer_exp/predictor_report.py --runs r1,r1g,r1b,r2          (the lines)
    uv run python scripts/writer_exp/predictor_report.py --runs r1,r1g,r1b,r2 --json   (the numbers, for a reader)

Every number comes from runs/predictor/<name>/summary.json. A rung with no file is said missing, never skipped
in silence."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs" / "predictor"
sys.path.insert(0, str(ROOT))
from scripts.writer_exp import predictor_train as PT


def f(x, digits: int = 3) -> str:
    """A number for a line: None says so, a number keeps `digits`, no trailing zeros to mislead."""
    return "none" if x is None else f"{float(x):.{digits}f}"


def spread_text(s: dict | None) -> str:
    """'mean (low, high)' of a spread, in its own units."""
    return "none" if not s else f"{f(s['mean'])} (low {f(s['low'])}, high {f(s['high'])}, n {s['n']})"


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
    out.append("  by language, level 32 percent: " + ", ".join(f"{k} {f(v.get('mean') if isinstance(v, dict) else v)}" for k, v in exam["by_lang"].items()))
    held, seen = s.get("held240"), s.get("train240")
    out.append(f"  held-out gain {spread_text(held['gain']) if held else 'none'}; the same count of training pages "
               f"{spread_text(seen['gain']) if seen else 'none'}; the memorise gap {f(s.get('memorise_gap'))} nats")
    verdict = s.get("verdict") or ["none of the plan's readings"]
    out.append(f"  reading: {verdict}; the last training loss {f(s.get('last_train_loss'))}")
    return out


def report_lines(order: list[str], summaries: dict[str, dict]) -> list[str]:
    """The whole ladder, short numbered lines. `order` are display names; `summaries` the parsed files."""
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
    return [f"{i}. {line}" if not line.startswith("  ") else line for i, line in enumerate(out, 1)]


def ladder_reading(one: dict, two: dict) -> str:
    """The plan's (b) and (c) from two exams, each with its l32 spread: (b) only the big rung beats, (c) neither.
    Beating is predictor_train.codes_beat, the one definition."""
    a, b = PT.codes_beat(one), PT.codes_beat(two)
    if not a and b:
        return "(b): the small rung does not beat the writer on codes, the big one does"
    if not a and not b:
        return "(c): neither rung beats the writer on codes: the body is not the missing part"
    return "no reading (b) or (c): the small rung itself beats the writer on codes"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", required=True, help="comma separated run names under runs/predictor/")
    p.add_argument("--json", action="store_true", help="the numbers as JSON instead of the lines")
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
    if a.json:
        print(json.dumps({n: {k: summaries[n].get(k) for k in ("rung", "spec", "parameters", "steps_run", "pace_s_per_step", "exam48",
                                                               "free", "held240", "memorise_gap", "verdict", "rung0")} for n in order}, indent=1))
        return 0
    print("\n".join(report_lines(order, summaries)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
