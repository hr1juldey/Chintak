"""Check 5, THE PLAN (the sketch levels): the reading and the page, from a run's judge rows.

The question (docs/design/WRITER_RECIPE_PLAN_2026-12-09.md, section 10.4): can the body learn to write the four sketch
levels, 24 to 27, in 1,000 steps? The run is the trainer's own loop with the switch --teach-levels 24-27: a lesson's
level is drawn from those four only.

The rule was written in the plan before any of its numbers was seen: at the last judge (LAST steps since the run's
start) the gain over frequency is NEED nats or more at COUNT of the four levels. The gain is teacher-forced: the
teacher's codes below the level are in front. Free writing (levels 28 to 40) is shown beside, as information only.

Usage: uv run python scripts/writer_exp/early_test.py <run>/judge.jsonl <page.txt> [<control>/judge.jsonl]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from scripts.writer_exp.control_test import frees, judges_of

SKETCH = (24, 25, 26, 27)   # the four coarsest levels with enough units in a hole (214 to 419 a page)
NEED = 0.5                  # the gain over frequency a level must reach, in nats
COUNT = 3                   # at this many of the four levels
LAST = 1000                 # at the last judge, in steps since the run's start
TITLE = "CHECK 5, THE SKETCH LEVELS."
QUESTION = ("The question: can the body learn to write the four sketch levels, 24 to 27, in 1,000 steps? "
            "(the switch --teach-levels 24-27)")


def by_level(rows: list[dict], key: str) -> dict:
    """{level: {step since the run's start: value}} for one list the judge keeps by level."""
    judges = judges_of(rows)
    if not judges:
        return {}
    step0 = int(judges[0]["step"])
    out: dict = {}
    for r, lv in [(r, lv) for r in judges for lv in SKETCH]:
        values = r.get(key) or []
        if len(values) >= lv and values[lv - 1] is not None:
            out.setdefault(lv, {})[int(r["step"]) - step0] = values[lv - 1]
    return out


def verdict(gain: dict) -> dict:
    """PASS, FAIL or NOT READ by the rule written first. `reaching` names the levels that reach NEED at LAST."""
    missing = [lv for lv in SKETCH if lv not in gain or LAST not in gain[lv]]
    if missing:
        return {"verdict": "NOT READ", "missing": missing, "reaching": []}
    reaching = [lv for lv in SKETCH if round(float(gain[lv][LAST]), 3) >= NEED]
    return {"verdict": "PASS" if len(reaching) >= COUNT else "FAIL", "missing": [], "reaching": reaching}


def _said(v) -> str:
    return "not read" if v is None else f"{v:.2f}"


def text_page(rows: list[dict], v: dict, control: list[dict] | None = None) -> str:
    """One short page: the question, the rule, the verdict, each level's gain at every judge, free writing, the control."""
    judges = judges_of(rows)
    steps = sorted({int(r["step"]) - int(judges[0]["step"]) for r in judges}) if judges else []
    gain, hard = by_level(rows, "level_gain"), by_level(rows, "hard_pct")
    n, said = len(v["reaching"]), ", ".join(map(str, v["reaching"])) or "none"
    out = [TITLE, QUESTION,
           (f"RULE, written before the numbers: at step {LAST}, the gain over frequency is {NEED:g} nats or more at "
            f"{COUNT} of the {len(SKETCH)} levels {SKETCH[0]} to {SKETCH[-1]}. The gain is read with the teacher's codes "
            f"below the level in front.")]
    if v["verdict"] == "PASS":
        out.append("VERDICT: PASS")
    elif v["verdict"] == "FAIL":
        out.append(f"VERDICT: FAIL ({n} of the 4 levels reach {NEED:g} nats or more)")
    else:
        out.append(f"VERDICT: NOT READ (no reading at step {LAST} for level "
                   f"{', '.join(map(str, v['missing']))})")
    out.append(f"{n} of the 4 levels reach {NEED:g} nats or more: {said}.")
    first = steps[0] if steps else 0
    for lv in SKETCH:
        g, h = gain.get(lv, {}), hard.get(lv, {})
        line = "; ".join([f"{_said(g.get(first))} at step {first}"] + [f"{_said(g.get(s))} at {s}" for s in steps[1:]])
        out.append(f"level {lv}: gain {line}; hard units right {_said(h.get(steps[-1])) if steps else 'not read'} of 100.")
    free = frees(rows)
    out += ["", "Free writing (levels 28 to 40, information here): "
            + "; ".join(f"step {s}: {free[s]:.2f}" for s in sorted(free)) + " of 100 tokens."]
    cf = frees(control or [])
    if control is not None:
        out.append("The control read: " + "; ".join(f"step {s}: {cf[s]:.2f}" for s in sorted(cf))
                   + " of 100 tokens free.")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    judge, out = Path(argv[0]), Path(argv[1])
    control = None
    if len(argv) > 2:
        control = [json.loads(line) for line in Path(argv[2]).read_text().splitlines() if line.strip()]
    rows = [json.loads(line) for line in judge.read_text().splitlines() if line.strip()]
    v = verdict(by_level(rows, "level_gain"))
    out.write_text(text_page(rows, v, control))
    print(f"CHECK 5, the sketch levels: VERDICT: {v['verdict']}; reaching {v['reaching']}; {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
