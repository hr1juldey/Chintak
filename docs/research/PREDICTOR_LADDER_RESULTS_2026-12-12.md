# The predictor ladder: four small runs beside the writer

Written 2026-12-12 between 10:05 and 11:30 IST. The runs went from 09:05 to 11:00 IST on one
RTX 3060. The plan and its reading rule were fixed the day before, before any test:
`docs/design/PREDICTOR_LADDER_PLAN_2026-12-11.md`. Code: `scripts/writer_exp/predictor.py`,
`predictor_train.py`, `predictor_report.py` (commits 5cd083d, 55e95b2 and the two that carry
this page). Each run keeps its numbers in `runs/predictor/<run>/summary.json` and a run in the
MLflow experiment `chintak.predictor`.

How each number is known: **measured** (read from a run's own file or from the writer's own
judge row), **computed** (a sum or a difference of measured numbers, made by a tool),
**hypothesis** (not tested here).

## 1. The question and the measurement

The plan's question in one line: can any model write our codebook's codes for a hole? If a
small fresh model can, the writer's training is at fault. If none can, the codebook is.

The measurement, in four steps:

1. A page of code has a hole in its middle, 256 tokens. The frozen codebook (release v2.0,
   `b5020b273f24`) has turned the page into codes at 48 levels, coarse to fine. Levels 28 to
   40, thirteen levels, are the taught band.
2. At each level of the band the model sees the page as it stands after the level before, and
   names the code of every piece of the hole at that level.
3. It is judged on 48 pages it never trained on, 16 a language, at the writer's own hole.
4. Three marks, all the writer's own. Gain: nats over the reference pages' entropy, a mean
   over the thirteen levels. Level 32: percent of codes right at level 32. Free writing: percent
   of tokens right when the hole is filled level by level on the model's own codes.

The bar is the writer's own judge row (`runs/checks/kinds1100/judge.jsonl`, step 11,000): gain
0.774, level 32 50.89, free writing 21.19. The writer is the 1.5B trunk, frozen, with its
trained add-on.

What every model is handed, in every test (measured from the code, `predictor.walk`, and the
plan's section 3):

1. The true codes of levels 1 to 27. No model writes them.
2. In the one-step test, the true codes of every level before the one it names.
3. The visible part of the page outside the hole.

What a model writes itself: in the one-step test, one level's codes in the hole. In free
writing, levels 28 to 40 in the hole, each level on its own codes.

A frequency-only head, a guess that knows only how often each code occurs, reads gain -0.232.
So a gain is nats over the reference pages' entropy, and that guess sits 0.23 under the line.
Every model here shares the line.

## 2. What ran

1. r1: the small network. Width 256, 4 layers, 3,545,648 parameters, 2,000 steps of 8 pages.
2. r1g: the same, with the other inner part (gelu instead of swiglu).
3. r1b: the same as r1, a fresh run twice as long, 4,000 steps.
4. r2: seven times bigger. Width 512, 8 layers, 25,822,256 parameters, 2,000 steps.

## 3. What the numbers say

1. By the plan's own rule no reading fires (computed against the plan's section 5). (a) asks
   for codes 15 points and free writing 10 points past the writer: the best run is 6.42 and
   5.50 past. (b) asks for rung 1 at the writer: rung 1 sits below it on codes, by 3.06. (c)
   asks for both rungs at the writer, inside the spread: the long rung 1 and rung 2 both sit
   above it. (d) asks for codes high in every rung and gives no number for high; on any
   reading a rung below the writer is not high.
2. Until 11:05 the report tool printed "(c), the body is not the missing part" for this
   result. The numbers do not support that sentence. The tool was written too coarse. It is
   corrected: it now says that no reading fires. Nothing was built on the wrong line.
3. Size moves it at equal steps (measured). r2 against r1, both at 2,000 steps: level 32
   +9.48 points, gain +0.459 nats, free writing +1.35 points. It took 54.3 minutes against 15.7.
4. Length moves it on the small network (measured). r1b against r1: level 32 +7.63 points,
   gain +0.761 nats, free writing +1.35 points.
5. Big against long (measured). r2 against r1b: level 32 +1.86 points, gain -0.302 nats.
6. Every run is above the writer on free writing and under it on gain, by the bounds of its
   spread (measured). On codes, r1 and r1g sit below the writer; r1b and r2 sit above.
7. The writer's whole lead on gain sits in four levels (computed). Over levels 28 to 36 r1b
   leads the writer by 3.051 nats summed (0.339 a level) and r2 by 1.342 (0.149 a level).
   Over levels 37 to 40 r1b trails by 11.318 (2.830 a level) and r2 by 13.537 (3.384 a level).
8. In those four levels the writer is the blind guess (measured). The frequency-only head and
   the writer print the same codes right to the first decimal: 48.1, 50.2, 49.5, 55.0. The
   predictors read 0.6 to 7.3 there and lose 2.5 to 3.7 nats a level.
9. On its own codes, in the walk, every predictor names more right than the writer at levels
   28 to 36, and every one is far under it at levels 37 to 40 (measured, each summary's free
   block). At levels 28 to 31: r1b 16.67 to 21.66 of 100, r2 17.30 to 21.88, the writer 9.45
   to 16.93.
10. Little was memorised (measured). Held-out pages against trained pages: within 0.01 nats in
    the three small runs; 0.033 nats in r2 (0.105 against 0.138).
11. Rust is the hardest language in every run (measured). r2 at level 32: Python 62.33, C
    57.47, Rust 52.12.
12. Every run stopped by its plan, not by a flat curve (measured). Gain over each run's last
    500 steps: r2 +0.113, r1 +0.084, r1b +0.034 at 4,000 steps.

## 4. What the numbers do not say

1. Whether any model can write a hole from nothing. No test in this project has asked a model
   to write levels 1 to 27: they were handed. The one-step test hands the true coarser codes
   of the band as well. The owner put this question at about 11:00 on 12 Dec. The ladder does
   not answer it.
2. Why the four finest levels lag: more training, or the head's shape. Not tested. The
   hypothesis and its literature standing are in section 8.
3. The comparison is not at equal training. The writer had 11,000 steps on a 1.5B trunk. The
   ladder asks whether a small network can reach the bar cheaply, not which is better at one
   budget.
4. One seed a run. The bounds are over pages, not over seeds.
5. What more steps would give. Every run stopped at its planned step count.

## 5. The predictions on record against what came

The plan's four predictions, in its words, and what came. All four missed.

| the prediction, written 11 Dec | what came, 12 Dec |
|---|---|
| "Rung 1 reaches L above 70 and F above 50. I expect reading (a)." | 47.83 and 25.34 at 2,000 steps; 55.45 and 26.69 at 4,000. No reading fires. |
| "Rung 2 adds less than rung 1's lead over the writer." | Rung 1 has no lead on codes: 3.06 under. Rung 2 is 6.42 past. |
| "Levels 28 to 31 stay the hardest. The writer has 10 to 17 there." | The writer has 10.1 to 16.5 there. The predictors' hardest levels are 37 to 40: 0.6 to 7.3. |
| "Python costs most, as it does for the writer." | Python is every predictor's best language. r2: 62.33, C 57.47, Rust 52.12. |

## 6. Reproduce

    uv run python scripts/writer_exp/predictor_report.py --runs r1,r1g,r1b,r2            (the lines)
    uv run python scripts/writer_exp/predictor_report.py --runs r1,r1g,r1b,r2 --markdown   (the tables)

## 7. The tables, as the report tool prints them

Every table line below is the tool's own output. Nothing in them is typed by hand.

The marks (judge pages; low and high bound the mean over pages)

| run | parameters | steps | minutes | gain (low, high) | level 32 (low, high) | free writing (low, high) | held-out gain | memorise gap | levels above 0 |
|---|---|---|---|---|---|---|---|---|---|
| r1 | 3,545,648 | 2000 | 15.7 | -0.623 (-0.676, -0.568) | 47.827 (46.094, 49.455) | 25.342 (23.893, 26.904) | -0.435 | -0.009 | 6 |
| r1g | 3,553,840 | 2000 | 15.2 | -0.766 (-0.811, -0.718) | 47.705 (46.126, 49.121) | 26.237 (24.740, 27.670) | -0.619 | -0.008 | 5 |
| r1b | 3,545,648 | 4000 | 29.8 | 0.138 (0.071, 0.210) | 55.453 (53.718, 57.202) | 26.693 (25.097, 28.271) | 0.394 | 0.002 | 8 |
| r2 | 25,822,256 | 2000 | 54.3 | -0.164 (-0.230, -0.088) | 57.308 (55.403, 59.237) | 26.693 (24.756, 28.418) | 0.105 | 0.033 | 6 |

The band level by level: gain in nats over the reference entropy

| level | writer | r1 | r1g | r1b | r2 |
|---|---|---|---|---|---|
| 28 | +0.866 | +1.607 | +1.620 | +1.851 | +1.929 |
| 29 | +1.116 | +1.762 | +1.785 | +2.056 | +2.161 |
| 30 | +1.277 | +1.686 | +1.703 | +2.013 | +2.062 |
| 31 | +1.606 | +1.520 | +1.533 | +1.921 | +2.075 |
| 32 | +3.399 | +2.072 | +1.995 | +3.230 | +3.049 |
| 33 | +1.096 | +0.124 | -0.394 | +1.310 | +0.989 |
| 34 | +0.342 | -0.819 | -1.250 | +0.454 | -0.064 |
| 35 | -0.143 | -1.388 | -1.786 | +0.024 | -0.521 |
| 36 | +0.097 | -1.202 | -1.490 | -0.152 | -0.682 |
| 37 | -0.038 | -3.215 | -3.271 | -2.507 | -3.108 |
| 38 | +0.183 | -3.292 | -3.322 | -2.664 | -3.223 |
| 39 | +0.220 | -3.313 | -3.394 | -2.669 | -3.221 |
| 40 | +0.044 | -3.642 | -3.688 | -3.069 | -3.576 |

The band level by level: codes right in percent

| level | the floor | writer | r1 | r1g | r1b | r2 |
|---|---|---|---|---|---|---|
| 28 | 0.0 | 10.1 | 15.6 | 15.9 | 17.1 | 18.9 |
| 29 | 1.7 | 14.0 | 19.1 | 19.0 | 20.7 | 22.9 |
| 30 | 0.0 | 12.6 | 20.2 | 20.1 | 22.4 | 23.8 |
| 31 | 0.6 | 16.5 | 24.5 | 24.5 | 26.9 | 30.6 |
| 32 | 1.3 | 50.9 | 47.8 | 47.7 | 55.5 | 57.3 |
| 33 | 1.5 | 13.2 | 13.5 | 10.0 | 21.4 | 20.9 |
| 34 | 2.7 | 8.0 | 15.1 | 8.6 | 23.2 | 23.4 |
| 35 | 5.7 | 6.4 | 21.4 | 13.4 | 29.8 | 29.6 |
| 36 | 7.3 | 9.1 | 16.4 | 12.8 | 21.0 | 22.0 |
| 37 | 48.1 | 48.1 | 4.3 | 2.1 | 7.0 | 7.3 |
| 38 | 50.2 | 50.2 | 2.4 | 1.7 | 3.6 | 3.9 |
| 39 | 49.5 | 49.5 | 4.1 | 2.4 | 6.5 | 6.4 |
| 40 | 55.0 | 55.0 | 1.7 | 0.6 | 3.4 | 3.4 |

Where the band's gain sits

| model | levels 28 to 36, gain summed | levels 37 to 40, gain summed | band mean |
|---|---|---|---|
| writer | +9.656 | +0.409 | +0.774 |
| r1 | +5.362 | -13.462 | -0.623 |
| r1g | +3.716 | -13.675 | -0.766 |
| r1b | +12.707 | -10.909 | +0.138 |
| r2 | +10.998 | -13.128 | -0.164 |

By language (level 32, codes right, judge pages a language)

| run | c | python | rust |
|---|---|---|---|
| r1 | 49.24 | 51.76 | 42.48 |
| r1g | 50.39 | 50.15 | 42.58 |
| r1b | 55.44 | 59.84 | 51.07 |
| r2 | 57.47 | 62.33 | 52.12 |

The curves

| run | exam steps | gain at those steps | level 32 at those steps |
|---|---|---|---|
| r1 | 0, 500, 1000, 1500, 2000 | -2.296, -1.441, -0.948, -0.707, -0.623 | 2.41, 41.96, 44.88, 47.09, 47.83 |
| r1g | 0, 500, 1000, 1500, 2000 | -2.314, -1.437, -1.053, -0.846, -0.766 | 1.03, 42.47, 45.16, 47.19, 47.71 |
| r1b | 0, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000 | -2.296, -1.430, -0.850, -0.465, -0.219, -0.058, +0.047, +0.104, +0.138 | 2.41, 42.04, 45.01, 50.33, 52.21, 53.65, 54.57, 55.04, 55.45 |
| r2 | 0, 500, 1000, 1500, 2000 | -2.267, -1.210, -0.578, -0.277, -0.164 | 26.94, 45.21, 52.34, 56.10, 57.31 |

## 8. The literature standing of the hypothesis in section 4, point 2

Read on 12 Dec 2026 between 10:15 and 10:25 IST. How far each source was read is stated.

1. Andrej Karpathy, "A Recipe for Training Neural Networks", 2019,
   karpathy.github.io/2019/04/25/recipe/. Full text read. Engineering practice, no numbers
   attached. Three of its points bear on this ladder. Initialise the last layer so the model
   predicts the class frequencies at step 0: "Setting these correctly will speed up
   convergence and eliminate 'hockey stick' loss curves where in the first few iteration your
   network is basically just learning the bias." Check the loss at step 0. Train an
   input-independent baseline, which "should perform worse than when you actually plug in
   your data". Our floor is that baseline. Every run's first reading is about gain -2.3. The
   floor reads -0.232.
2. Aditya Krishna Menon, Sadeep Jayasumana, Ankit Singh Rawat, Himanshu Jain, Andreas Veit,
   Sanjiv Kumar, "Long-Tail Learning via Logit Adjustment", 2021, arXiv:2007.07314.
   Abstract read only. The log of the label frequencies is added to the logits, after
   training or inside the loss, for labels with a long-tailed distribution. Proven by them at
   image classification scale, not at ours.
3. Doyup Lee, Chiheon Kim, Saehoon Kim, Minsu Cho, Wook-Shin Han, "Autoregressive Image
   Generation using Residual Quantization", CVPR 2022, arXiv:2203.01941. Abstract read only.
   A transformer of its own predicts the next stack of residual codes: a published case of a
   separate network writing residual codes. Image scale. Not read for its sizes or its tricks.
4. Jade Copet and others, "Simple and Controllable Music Generation" (MusicGen), 2023,
   arXiv:2306.05284. Abstract read only. One language model generates several streams of
   residual codes with an interleaving pattern.

What follows for us, marked as inference: sources 1 and 2 support starting the head at the
code frequencies instead of at zero. None of the four was run on our data. The hypothesis in
section 4 stays a hypothesis until a run tests it.

## 9. A fact found after the numbers (12 Dec, 15:28 IST)

Measured on the files these four runs were fed. Nothing above is changed by hand; this section
says what the numbers describe.

1. The pool pages were Python only. `runs/predictor/cache/pages_6240.npz`: 60 pages decoded, a
   spread over the file; 52 read as Python, 1 as C, none as Rust, 7 undecided (a keyword reading).
   Cause: the shared cutter (`data.py`, `stack_pages`) took every block of the first Python shard
   before C's or Rust's turn, while its own description promised a page of each language in turn.
2. The judge pages were right. `eval_v2.npz`, 40 sampled a language: 34 Python, 31 C and 23 Rust
   pages read as their own language (the others undecided or read as a neighbour).
3. What it changes: the predictors were taught on Python pages and judged on all three languages.
   The comparison between the small and the large predictor stands, because every arm read the
   same pages. The absolute numbers (gain, level 32) describe a predictor taught Python only.
4. The writer of record is not touched by point 1: its page lessons come from the codebook's eval
   file (`writer_train.py`, `load`, the eval pages), not from that cutter.
5. A second fault did touch it: the feed served every row of a synthetic file under the file's
   name, and the file pinned as Python holds three languages (63,520 rows: about 26,090 Python,
   19,194 Rust, the rest other). Its feed had the synthetic source on. How many of its lessons
   were cut from a row of another language is not counted. Fixed in the feed (commit `cda537e`).
6. The fix on the page side: `stack_pages` is the woven cut now (the same as `stack_pages_mixed`).
   The ladder's page cache is named `pages_woven_{n}.npz`, so the Python-only file is never read
   again by mistake; it is kept as the record of what these four runs were fed.
7. Not done: the four runs were not repeated on mixed pages.
