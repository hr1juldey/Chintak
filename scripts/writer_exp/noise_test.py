"""Check 4, NOISE: the page and the gate, read from a run's judge rows.

The question (docs/design/WRITER_RECIPE_PLAN_2026-12-09.md, section 10.4): does the authors' conditioning corruption
(single random codes below the taught level, a share that falls from the coarse levels to the fine: the switch
--noise, on the control's own lesson) move free writing, where the night run's whole-level swaps leave it?

The gate is Check 3's, word for word, and the page is Check 3's page with this check's own question. See
scripts/writer_exp/onepass_test.py for the gate's three conditions and their reading.

Usage: uv run python scripts/writer_exp/noise_test.py <run>/judge.jsonl <page.txt> [<control>/judge.jsonl]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from scripts.writer_exp.control_test import frees
from scripts.writer_exp.onepass_test import gains, text_page, verdict

TITLE = "CHECK 4, NOISE."
QUESTION = ("The question: does the authors' conditioning corruption (single random codes below the taught level, "
            "a share that falls from the coarse levels to the fine) move free writing, where the night run's "
            "whole-level swaps leave it?")


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    judge, out = Path(argv[0]), Path(argv[1])
    control = None
    if len(argv) > 2:
        control = [json.loads(line) for line in Path(argv[2]).read_text().splitlines() if line.strip()]
    rows = [json.loads(line) for line in judge.read_text().splitlines() if line.strip()]
    v = verdict(frees(rows), gains(rows))
    out.write_text(text_page(rows, v, control, title=TITLE, question=QUESTION))
    print(f"CHECK 4, noise: VERDICT: {v['verdict']}; rose {v['rise']}; the gain moved {v['gain_move']}; {out}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
