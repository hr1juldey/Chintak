# 018 — the nineteen were batch shape, and the leg ran blind

## 2026-12-11, 13:15 – 16:55 IST

An afternoon of Check 7, the writer's own codes in its lessons. The first
smoke crashed and was fixed. The trust rule failed at 81 of 100 and stopped
training, as it was written to do. The owner's word split the 19: they were
codes whose choice flips between a batch of four pages and a batch of one,
not disagreements. The leg to step 10,500 then ran, clean, and gave no
reading: its launch line carried no judge setting. The reading was taken
afterwards, by a judge-only pass on a copy of the saved weights. It is weak:
free writing 23.19 against 21.29, one point nine up, where three would have
made it alive. At ten to four the owner stopped the building: the next thing
to engineer is to come from two papers, read first.

| | at 13:15 on 11 December | at 16:55 on 11 December |
|---|---|---|
| the trust rule (99 of 100, written first) | a reading not yet taken | failed at 81.09; the owner chose to measure the split, then to run |
| the 19 of 100 | unexplained | batch shape: the same road on the walk's batch agrees 100 of 100; the single road repeats itself 100 of 100 |
| the leg (own lessons, share 0.125, measured weight) | not launched | ran 10,000 to 10,500, exit 0; read after a second pass: free 23.19, gain 0.772, level 32 50.33, codes 5.778 percent |
| the control at the same steps | 21.29 at 10,000 | 19.78 at 11,000 (gain 0.507, level 32 42.76) |
| what comes next | the seventh check | the owner's word: the literature says what to engineer; no coding |

## The order of the afternoon

- **13:14:56.** The first smoke of Check 7 crashed (exit 134,
  `runs/checks/own_smoke_crash1`, code 73c19a0): a numpy slice handed to
  `read_pct` in the ceiling row put a tensor on the processor beside the
  card's. Fixed in da96449 with a spy test; the same commit moved the
  calibration to the top of the training loop (`Run.own_start`), because a
  run resuming at 10,000 would otherwise reward nothing for 1,000 steps.
- **13:38.** The owner, twice: "wait cool down for a while we have 81% usage
  done so be carefull in speanding tokens". At 13:40: "run something fuitfull
  for 1 to 2 hours which won't eat your tokens".
- **13:40:55 – 14:01:57.** The first chain: the judge-only smoke on a fresh
  verified copy. It read trust 81.09 against the rule of 99, ceiling 99.02,
  and the calibration over 144 lessons: g_teacher 8.572135, g_reward
  73.221382, weight 0.117071, R_mean 21.44, free 21.29. The gate said NOGO;
  nothing was trained. The rule was not moved by me (7244f7f).
- **14:12.** I explained the 81 wrongly. Corrected at 15:00: the
  tokens-versus-raw-sum mismatch is real, but it lives in the lesson's own
  forward (`teach_one`), not in the trust reading.
- **14:55.** The owner: "B plus we have budget to run now". B was: split the
  19 by level first, then run.
- **15:20:16.** The roads block built tests-first (6d89b93): the break-tests
  caught 29 of 29 in the module, 33 of 33 in the trainer, 7 of 7 in the
  sketch tables.
- **15:20:44 – 15:43:57.** The second chain, stage one: the smoke with the
  roads. Trust 81.09; walk against the single road 81.09; the walk against
  the same road on the walk's batch 100.0; the single road against itself
  100.0; the single road's own page 21.18; weight 0.117058. The gate said GO.
- **15:44:50 – 16:32:56.** Stage two: the leg, to step 10,500, on a second
  fresh copy, share 0.125, weight from the measurement. The calibration at
  step 10,000, before any update: lessons 144, g_teacher 8.571938, g_reward
  73.232277, R_mean 21.44, weight 0.117051. Its last line: "finished the
  planned steps; step 10500; 42110 lessons taught, 1414 dropped".
- **15:45.** The owner had lost the thread of Check 7; the story was told in
  plain words: where the model stands, what the check is, what it proves,
  what happens on a pass and on a fail, the reading rule (three points up at
  500 steps makes it alive), and three roads if it fails.
- **15:55.** The owner: "that is over-engineering on a small scale without
  knowing what to engineer ... You are not reading the literature properly."
  Two papers were given (arXiv 2612.00514 and 2601.03220): read at least
  four times each, serially; reading budget, no coding budget.
- **16:03 – 16:40.** The LFM3 technical report read: once straight through
  (notes pinned to line numbers per slice), once to verify and to pull the
  recipe out in order (one correction: in its main table Terminal-Bench 13.48
  belongs to Qwen3.5-4B; Qwen3.5-9B is 17.98), and nine pages from print for
  the equations and tables. At 16:40 the owner sent the pages through the
  GLM vision tool; it misread 2 of 11 small-print cells in one table, so
  every number it reads is checked against the text layer.
- **16:36.** The leg's folder held no judge file. The launch line was
  `--steps 10500 --own-frac 0.125 --own-reward calib --red-lines machine
  --no-mlflow`: no judge setting, and the trainer's own judge stops (250,
  500, 1,000, then every 1,000) leave the whole leg between two stops.
- **16:47:36 – 16:54:54.** The reading taken afterwards: a judge-only pass on
  a verified copy of the leg's saved weights (sha256 f37119146d734384), no
  training. Gain 0.772 nats, 11 of 13 taught levels above zero; level 32
  50.33 against a floor of 1.28; free writing 23.19 against the teacher's
  99.22; own codes equal to the teacher's on 5.778 percent.

## The reading, against the rules written first

- The rule told at 15:45: three points or more at 500 steps (24.3) makes the
  leg alive; one to three is weak; flat or down stops it. Free writing moved
  21.29 to 23.19, one point nine. **Weak.**
- The plan's own counts (OWN_CODES_PLAN section 6): the gain over frequency
  must not fall more than 0.10 nats under its start (0.745): it reads 0.772.
  Each judge must stand above the one before: so far it does. The pass itself
  needs eight points at the last judge (29.29): not reached, not tested.
- Against the control's path: at 11,000 the control read 19.78, gain 0.507,
  level 32 42.76. At the half step the leg reads above all three.
- My prediction, written before the run: fail, two chances in three. It
  stands unbroken.
- A resume re-measures the weight and the baseline at the step it starts
  from (0.117071 and 0.117051 in the two smokes): the weight is not saved in
  the checkpoint.

## Lessons

- The launch line is part of the experiment. A leg whose judge stops fall
  outside it trains for 48 minutes and reads nothing. Write down which judge
  stops fall inside the leg before it is launched.
- A saved checkpoint gives the reading back: judge-only on a verified copy,
  seven minutes from launch to row.
- Near ties are not disagreements. The same call in a different batch shape
  flipped 19 codes of 100; measured, the writer's own codes are the judge's.
- Keep two extractions of a paper. The text layer decides numbers (it lists
  a wide table column by column); the printed page decides the table.
- A page-reading tool is a second reader, not an oracle: two digits wrong in
  eleven small-print cells.
- The order of work is the owner's: the literature says what to engineer
  before anything more is built.
