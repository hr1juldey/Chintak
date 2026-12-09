"""Check 0, THE CONTROL: does today's recipe, unchanged, stay flat over 3,000 steps from the checkpoint?

The question (docs/design/WRITER_RECIPE_PLAN_2026-12-09.md, section 10.4): a training check is read against today's
recipe run for the same card time from the same checkpoint. That run is the control. The night run's free writing
stood at 21 of 100 tokens at step 10,000, where it was stopped.

The run is the trainer's own loop, nothing added to it (a copy of the checkpoint, its own folder, the switch
--red-lines machine, --steps set to 3,000 past the checkpoint). This module only reads the run's judge rows and
writes the page. The numbers were written in the plan before any of them was seen:
  FLAT: free writing within BAND points of FREE_AT at each of the deciding judges (STEPS, counted from the run's
        start). Then a training check can be read against it.
  MOVED: a deciding judge outside the band. Then no training check can be read, and the control is reported first.
  NOT READ: a deciding judge is missing (the run stopped, or is not finished).

Usage: uv run python scripts/writer_exp/control_test.py <run>/judge.jsonl <page.txt>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

FREE_AT = 21.0                 # the night run's free writing at step 10,000 on the judge's own pages (21.29)
BAND = 3.0                     # a reading within this many points of it is flat
STEPS = (1000, 2000, 3000)     # the judges that decide, in steps since the run's start
KINDS = ("judge", "judge_only")   # a judge-only pass at the start is the reading at step 0


def judges_of(rows: list[dict]) -> list[dict]:
    """The judge rows, in the file's order; a row without a free reading is not one."""
    return [r for r in rows if r.get("kind") in KINDS and (r.get("free") or {}).get("own_tokens_right") is not None]


def frees(rows: list[dict]) -> dict:
    """Free writing (tokens right, of 100) by step since the run's first judge row."""
    judges = judges_of(rows)
    if not judges:
        return {}
    step0 = int(judges[0]["step"])
    return {int(r["step"]) - step0: float(r["free"]["own_tokens_right"]) for r in judges}


def verdict(by_step: dict, need: float = FREE_AT, band: float = BAND, steps=STEPS) -> dict:
    """FLAT, MOVED or NOT READ, by the rule written first. `missing` and `moved` name the deciding steps."""
    missing = [s for s in steps if s not in by_step]
    moved = [s for s in steps if s in by_step and abs(by_step[s] - need) > band]
    words = "NOT READ" if missing else "MOVED" if moved else "FLAT"
    return {"verdict": words, "missing": missing, "moved": moved, "low": need - band, "high": need + band}


def text_page(rows: list[dict], by_step: dict, v: dict) -> str:
    """One short page: the question, the number, the readings, the verdict."""
    moved = f" at steps {', '.join(map(str, v['moved']))}" if v["moved"] else ""
    absent = f"; not read at steps {', '.join(map(str, v['missing']))}" if v["missing"] else ""
    out = ["CHECK 0, THE CONTROL.",
           "The question: does today's recipe, unchanged, stay flat over 3,000 steps from the checkpoint?",
           (f"FLAT, written before the numbers: free writing within {BAND:g} points of {FREE_AT:g} at steps "
            f"{', '.join(map(str, STEPS))} ({v['low']:.2f} to {v['high']:.2f})."),
           f"VERDICT: {v['verdict']}{moved}{absent}",
           "",
           "The judges (steps since the run's start; free: tokens right of 100 when it writes on its own codes):"]
    judges = judges_of(rows)
    step0 = int(judges[0]["step"]) if judges else 0
    for r in judges:
        rel = int(r["step"]) - step0
        out.append(f"step {rel}: {float(r['free']['own_tokens_right']):.2f} of 100 tokens free; "
                   f"gain {r.get('gain')} nats; {r.get('above')} of 13 taught levels above 0; "
                   f"level 32 {r.get('level32_pct')} against its floor {r.get('floor32')}.")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    judge, out = Path(argv[0]), Path(argv[1])
    rows = [json.loads(line) for line in judge.read_text().splitlines() if line.strip()]
    by_step, v = frees(rows), verdict(frees(rows))
    out.write_text(text_page(rows, by_step, v))
    said = "; ".join(f"step {s}: {by_step[s]:.2f} of 100 tokens free" for s in sorted(by_step))
    print(f"CHECK 0, the control: VERDICT: {v['verdict']}; {said}; {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
