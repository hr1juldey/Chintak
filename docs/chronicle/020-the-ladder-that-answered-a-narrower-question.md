# 020 — The Ladder That Answered a Narrower Question

## 2026-12-12, 09:05 – 11:30 IST

A morning of four small runs and one question from the owner that the
runs could not answer. The plan was written the night before, with its
reading rule and four predictions, before any test. The code was built
tests-first and broken on purpose forty-eight times. Then four
code-only networks, the smallest 3.5M parameters, were trained in 115
minutes of card and judged on the writer's own 48 pages.

The result is plain and was not expected. A network with no words,
thirty minutes old, names the hole's codes at level 32 better than the
writer: 55.45 against 50.89. It fills the hole on its own better than
the writer: 26.69 percent of words right against 21.19. On probability
quality it is under the writer, and the writer's whole lead there sits
in four levels where the writer itself does no better than guessing the
most frequent code.

No reading of the plan's rule fires. All four predictions missed. And
the exam, copied from the writer's own so the comparison would be fair,
hands every model the true coarse codes. Nobody has yet asked a model to
write a hole from nothing.

| | what the plan believed on 11 Dec | what the 48 pages said on 12 Dec |
|---|---|---|
| the small rung's codes at level 32 | above 70 | 47.83 at 2,000 steps, 55.45 at 4,000 |
| the small rung's free writing | above 50 | 25.34 and 26.69 |
| the reading | (a), with moderate confidence | none, by the rule's own words |
| the hardest levels | 28 to 31, as for the writer | 37 to 40: 0.6 to 7.3 codes right |
| the costliest language | Python | Python is every predictor's best |
| what the exam asks | write a hole's codes | write levels 28 to 40, given levels 1 to 27 |

## The night: built, and not launched

- **22:20, 11 Dec.** The plan committed: the yardstick, the rungs, the
  four readings and the predictions, all before a line of code.
- **The build.** The predictor, its card script and their tests, tests
  first and seen red. The pace was measured before the shape was
  chosen: 1.20 s a step in full precision, 0.49 in half, with the head
  cut to the hole's units.
- **Four faults caught before any run.** Thirteen levels kept alive
  asked for 10 GB. A gradient wipe: the optimizer was cleared after the
  loss that fills it, so every step would have taught nothing behind a
  calm loss. Marks kept as fractions, so no reading could ever fire. A
  crash in the exam when no majority code is handed in.
- **The breaks.** 48 planted faults on a scratch copy: 44 caught at
  once. Three were deaf checks in the tests, repaired and each caught
  on a second run. One survivor is equivalent by reasoning.
- **01:13.** The agent ran out of tool calls before the card was
  touched. No job was armed and nothing woke it. The card sat idle
  until the owner said go at 09:04. That empty night is the agent's
  omission, not the machine's.

## The morning: four runs, 115 minutes of card

- **09:04:58.** Launched as one chain, a time budget a rung, stopping
  at the first failure. None failed.
- **09:20:44.** r1, the small network, 2,000 steps in 15.7 minutes:
  gain -0.623, level 32 47.83, free writing 25.34.
- **09:36:01.** r1g, the other inner part, 15.2 minutes: -0.766, 47.71,
  26.24. The inner part is not the lever.
- **10:05:53.** r1b, the same network trained twice as long, 29.8
  minutes: gain 0.138, level 32 55.45, free writing 26.69. Above the
  writer on codes by the low bound of its spread, 53.72 against 50.89.
- **11:00:13.** r2, seven times bigger, 2,000 steps in 54.3 minutes:
  gain -0.164, level 32 57.31, free writing 26.69.

## What was read from it

1. Length moves the small network: +7.63 points of codes and +0.761
   nats for twice the steps. Size moves it at equal steps: +9.48 points
   and +0.459 nats for seven times the parameters, at three and a half
   times the minutes.
2. The writer's whole lead on probability quality sits in levels 37 to
   40. There the frequency-only guess and the writer print the same
   numbers to the first decimal. On levels 28 to 36 the long small run
   leads the writer by 0.339 nats a level.
3. Nothing much was memorised: held-out pages read within 0.01 nats of
   trained pages in the small runs, 0.033 in the big one.
4. On its own codes, in the walk, the best runs name 17 to 22 of 100
   right at levels 28 to 31. The writer names 9 to 17.

## A line that bent the result

At 11:00 the report tool printed the ladder's reading as "(c): neither
rung beats the writer on codes: the body is not the missing part." The
rule's (c) asks for both rungs sitting at the writer. Two of the four
runs sit above it. The tool had been written as "whenever neither rung
is 15 points past the writer, call it (c)". That is not the rule's
letter, and the sentence after the colon was never measured. The tool
was corrected at 11:05 to read (b) and (c) by their own words and to
say when no reading fires. Nothing was built on the wrong line.

## The question the runs could not answer

At about 11:00 the owner asked: you are handing the coarser codes to
it. Did you build a system that can write the coarse codes, or is that
already solved?

Neither. In every test, the true codes of levels 1 to 27 are handed to
the model. In the one-step test the true coarser codes of the band are
handed too. The writer's exam has had this shape since 9 December. It
was kept unchanged so that two models could be compared fairly. The
fairness is real. It also means the ladder answers only: given the
true coarse codes, can a small network do the writer's job? Whether any
model can write a hole from nothing, coarse levels first, has never
been asked on this project.

The lesson: an exam copied for fairness carries the blind spot of the
thing it was copied from. What the exam hands for free belongs in the
plan, in its own list, before the first run.

## Where it is written

- Results, every table made by the report tool:
  `docs/research/PREDICTOR_LADDER_RESULTS_2026-12-12.md`.
- The plan and what came of it: `docs/design/PREDICTOR_LADDER_PLAN_2026-12-11.md`,
  sections 12 and 13.
- Commits on main: 5cd083d (the code), 1bf2020, 55e95b2, a3a8023,
  a137f4c, 25a0ba8 (the record and the corrected reading).
- Runs: `runs/predictor/r1`, `r1g`, `r1b`, `r2`; MLflow experiment
  `chintak.predictor`.
- Reproduce: `uv run python scripts/writer_exp/predictor_report.py --runs r1,r1g,r1b,r2 --markdown`
