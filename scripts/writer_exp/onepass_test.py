"""Check 3, ONE PASS: the gate and the page, read from a run's judge rows.

The question (docs/design/WRITER_RECIPE_PLAN_2026-12-09.md, section 10.4): does a lesson that teaches all 13 levels of
a hole from one pass of the body (the switch --one-pass) move free writing, where the control's lesson (one level a
lesson) leaves it where it stands?

The run is the trainer's own loop with that one switch. This module only reads the run's judge rows and writes the
page. The gate was written in the plan before any of its numbers was seen:
  free writing up UP points or more from step 0 to the last of STEPS;
  each of the three judges (STEPS, counted from the run's start) above the one before;
  the teacher-forced gain at the last judge not more than GAIN_LOSS nats under its start.
PASS when all three hold. FAIL when the readings are there and one does not. NOT READ when a reading is missing.
Step 0 is the judge-only pass the run takes on the checkpoint's own weights before its first step.

Usage: uv run python scripts/writer_exp/onepass_test.py <run>/judge.jsonl <page.txt> [<control>/judge.jsonl]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from scripts.writer_exp.control_test import frees, judges_of

UP = 8.0                 # free writing must rise this many points of 100 from step 0 to the last judge
GAIN_LOSS = 0.10         # the teacher-forced gain may fall this many nats under its start, no more
STEPS = (1000, 2000, 3000)   # the three judges that decide, in steps since the run's start
COARSE = (28, 32)        # the first levels written: one body pass reads the sketch and answers these
FINE = (33, 40)          # the finer levels, written on the model's own codes below
TITLE = "CHECK 3, ONE PASS."
QUESTION = ("The question: does a lesson that teaches all 13 levels of a hole from one pass of the body move free "
            "writing, where the control's lesson (one level a lesson) leaves it?")
WHY = {"up": "the free writing did not rise 8", "rising": "a judge was not above the one before",
       "gain": "the gain fell more than 0.10 under its start"}


def gains(rows: list[dict]) -> dict:
    """The teacher-forced gain (nats) by step since the run's first judge row."""
    judges = judges_of(rows)
    if not judges:
        return {}
    step0 = int(judges[0]["step"])
    return {int(r["step"]) - step0: float(r["gain"]) for r in judges if r.get("gain") is not None}


def band(rows: list[dict], which: str) -> dict:
    """The body's own codes equal to the teacher's (of 100) over one band of levels, by step since the run's first judge
    row. Empty for a run whose judge rows do not carry the counts by level."""
    first, last = COARSE if which == "coarse" else FINE
    judges = judges_of(rows)
    if not judges:
        return {}
    step0 = int(judges[0]["step"])
    out = {}
    for r in judges:
        free = r.get("free") or {}
        pct = free.get("level_codes_right_pct")
        if pct:
            mine = [p for k, p in zip(free["levels"], pct) if first <= k <= last]
            out[int(r["step"]) - step0] = round(sum(mine) / len(mine), 2)
    return out


def _said(x) -> str:
    return "not read" if x is None else f"{x:.2f}"


def verdict(free: dict, gain: dict, up: float = UP, loss: float = GAIN_LOSS, steps=STEPS) -> dict:
    """PASS, FAIL or NOT READ by the gate written first. `holds` says which of the three hold; `missing` names
    the steps that have no reading."""
    missing = sorted({s for s in (0, *steps) if s not in free} | {s for s in (0, steps[-1]) if s not in gain})
    if missing:
        return {"verdict": "NOT READ", "missing": missing, "holds": {}, "rise": None, "gain_move": None}
    f = [free[s] for s in steps]
    holds = {"up": round(f[-1] - free[0], 2) >= up, "rising": f[0] < f[1] < f[2],
             "gain": round(gain[0] - gain[steps[-1]], 3) <= loss}
    return {"verdict": "PASS" if all(holds.values()) else "FAIL", "missing": [], "holds": holds,
            "rise": round(f[-1] - free[0], 2), "gain_move": round(gain[steps[-1]] - gain[0], 3)}


def _line(r: dict, step0: int) -> str:
    return (f"step {int(r['step']) - step0}: {float(r['free']['own_tokens_right']):.2f} of 100 tokens free; "
            f"gain {r.get('gain')} nats; {r.get('above')} of 13 taught levels above 0; "
            f"level 32 {r.get('level32_pct')} against its floor {r.get('floor32')}.")


def text_page(rows: list[dict], v: dict, control: list[dict] | None = None, title: str = TITLE,
              question: str = QUESTION) -> str:
    """One short page: the question, the gate, the verdict, the judges, and the control's readings beside. Other checks
    lend it with their own title and question."""
    out = [title, question,
           (f"GATE, written before the numbers: free writing up {UP:g} points or more from step 0 to step {STEPS[-1]}, "
            f"each judge ({', '.join(map(str, STEPS))}) above the one before, and the teacher-forced gain at "
            f"{STEPS[-1]} not more than {GAIN_LOSS:g} nats under its start.")]
    if v["verdict"] == "PASS":
        out.append("VERDICT: PASS")
    elif v["verdict"] == "FAIL":
        out.append(f"VERDICT: FAIL ({'; '.join(WHY[k] for k in ('up', 'rising', 'gain') if not v['holds'][k])}).")
    else:
        out.append(f"VERDICT: NOT READ (no reading at step {', '.join(map(str, v['missing']))}).")
    rise = "not read" if v["rise"] is None else f"{v['rise']:.2f}"
    moved = "not read" if v["gain_move"] is None else f"{v['gain_move']:+.3f}"
    judges = judges_of(rows)
    step0 = int(judges[0]["step"]) if judges else 0
    out += [f"Free writing rose {rise} of 100 tokens from step 0 to step {STEPS[-1]}; the gain moved {moved} nats.",
            "", "The judges (steps since the run's start):", *(_line(r, step0) for r in judges)]
    coarse, fine = band(rows, "coarse"), band(rows, "fine")
    if 0 in coarse:
        out += ["", "The body's own codes equal to the teacher's, of 100, by band:"]
        out += [f"  step {s}: coarse {_said(coarse.get(s))}; fine {_said(fine.get(s))}" for s in (0, STEPS[-1])]
    cf = frees(control or [])
    if control is not None:
        said = "; ".join(f"step {s}: {cf[s]:.2f}" for s in sorted(cf))
        out += ["", f"The control read: {said} of 100 tokens free."]
    if control is not None and 0 in cf and STEPS[-1] in cf and v["rise"] is not None:
        free = frees(rows)
        out.append(f"One pass against the control at {STEPS[-1]} steps: {free[STEPS[-1]]:.2f} against "
                   f"{cf[STEPS[-1]]:.2f}, {free[STEPS[-1]] - cf[STEPS[-1]]:.2f} between them.")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    judge, out = Path(argv[0]), Path(argv[1])
    control = None
    if len(argv) > 2:
        control = [json.loads(line) for line in Path(argv[2]).read_text().splitlines() if line.strip()]
    rows = [json.loads(line) for line in judge.read_text().splitlines() if line.strip()]
    v = verdict(frees(rows), gains(rows))
    out.write_text(text_page(rows, v, control))
    print(f"CHECK 3, one pass: VERDICT: {v['verdict']}; rose {v['rise']}; the gain moved {v['gain_move']}; {out}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
