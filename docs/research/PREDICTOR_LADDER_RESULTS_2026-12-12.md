# The predictor ladder, part 1: three small runs beside the writer

Written 2026-12-12, 10:05 to 10:25 IST, after the runs r1, r1g and r1b finished on the
RTX 3060, with rung 2 (r2) still training. Its section follows when it ends. The plan and
the rule were fixed the day before: `docs/design/PREDICTOR_LADDER_PLAN_2026-12-11.md`.
Code: `scripts/writer_exp/predictor.py`, `predictor_train.py`, `predictor_report.py`
(commits 5cd083d and 55e95b2). Each run's numbers are in `runs/predictor/<run>/summary.json`.

How each number is known: **measured** (read from a run's own file or from the writer's own
judge row), **computed** (a sum of measured numbers, made by the report tool), **hypothesis**
(not tested here).

## 1. The question and the measurement

The plan's question in one line: can any model write our codebook's codes for a hole? If a
small fresh model can, the writer's training is at fault. If none can, the codebook is.

The measurement, in four steps:

1. A page of code has a hole in its middle, 256 tokens. The frozen codebook (release v2.0,
   `b5020b273f24`) has turned the page into codes at 48 levels, coarse to fine. The hole's
   codes at levels 28 to 40, thirteen levels, are what a model must write.
2. The model sees the page with the hole and the codes of every level before the one it is
   writing. For every unit of the hole it gives a probability over that level's codes.
3. It is judged on 48 pages it never trained on, 16 a language, at the writer's own hole.
4. Three marks, all the writer's own. Gain: nats over the reference pages' entropy, a mean
   over the thirteen levels. Level 32: percent of codes right at level 32. Free writing:
   percent of tokens right when the hole is filled step by step on the model's own codes.

The bar is the writer's own judge row (`runs/checks/kinds1100/judge.jsonl`): gain 0.774,
level 32 50.89, free writing 21.19. A frequency-only head, a blind guess, reads gain -0.232.
So a gain is nats over the reference pages' entropy, and guessing itself sits 0.23 under that
line. Every model here shares that line.

## 2. What ran

1. r1: the small network. Width 256, 4 layers, 3,545,648 parameters, 2,000 steps of 8 pages.
2. r1g: the same, with the other inner part (gelu instead of swiglu).
3. r1b: the same as r1, trained twice as long. A fresh 4,000-step run, not r1 continued.

## 3. What the numbers say

1. Training length moves this network (measured). Twice the steps: level 32 47.83 to 55.45,
   gain -0.623 to 0.138, free writing 25.34 to 26.69. The curve has not flattened at 4,000
   steps: gain rose from 0.104 to 0.138 over the last 500.
2. The inner part barely moves it (measured, one run each). Level 32 47.71 against 47.83 and
   free writing 26.24 against 25.34, inside each other's bounds. Gain -0.766 against -0.623:
   the bounds separate there (-0.718 against -0.676), a small difference on one seed, next
   to nothing beside the 0.76 nats that length moved.
3. After 4,000 steps the small network is above the writer on codes and under it on gain,
   both by the bounds and not the means (measured). Level 32, low bound 53.72 against 50.89.
   Free writing, low bound 25.10 against 21.19. Gain, high bound 0.210 against 0.774.
4. The writer's whole lead on gain sits in four levels (computed, the table "Where the band's
   gain sits"). Over levels 28 to 36 the small network leads by 3.051 nats summed (12.707
   against 9.656, 0.339 a level). Over levels 37 to 40 it trails by 11.318 summed (-10.909
   against 0.409, 2.830 a level).
5. In those four levels the writer is the blind guess (measured). The frequency-only head and
   the writer print the same codes right to the first decimal: 48.1, 50.2, 49.5, 55.0. One
   code dominates each of these levels. The writer says that code and nothing more. The
   small network has not learned to say it: 3.4 to 7.0 codes right, 2.5 to 3.1 nats a level
   under the reference entropy.
6. Nothing was memorised (measured). In every run the 240 held-out pages read within 0.01
   nats of the same number of trained pages.
7. Rust is the hardest language for the small network (measured). Level 32: Python 59.84,
   C 55.44, Rust 51.07.
8. The prediction written the day before missed. The plan said: "Rung 1 reaches L above 70
   and F above 50. I expect reading (a). Moderate confidence." It reached 55.45 and 26.69.
   No reading of the plan fires from these three runs. Readings (b) and (c) wait for rung 2.

## 4. What the numbers do not say

1. Rung 2, seven times the parameters at 2,000 steps, was still training. Reading (b) or (c)
   is not decided by this page.
2. Why the four finest levels lag: more training, or the head's shape. Not tested. A guess,
   marked as a hypothesis: the part of the head that reads the page shouts over the part that
   only counts how often a code occurs, and a head that starts from the code frequencies, or
   can shut its page-reading part at one level, would close those levels sooner.
3. The comparison is not at equal training. The writer had 11,000 steps on a 1.5B trunk. The
   ladder asks whether a small network can reach the bar cheaply, not which is better at one
   budget.
4. One seed a run. The low and high bounds are over pages, not over seeds.

## 5. Reproduce

    uv run python scripts/writer_exp/predictor_report.py --runs r1,r1g,r1b            (the lines)
    uv run python scripts/writer_exp/predictor_report.py --runs r1,r1g,r1b --markdown   (these tables)

## 6. The tables, as the report tool prints them

Every table line below is the tool's own output. Nothing in them is typed by hand.

The marks (judge pages; low and high bound the mean over pages)

| run | parameters | steps | minutes | gain (low, high) | level 32 (low, high) | free writing (low, high) | held-out gain | memorise gap | levels above 0 |
|---|---|---|---|---|---|---|---|---|---|
| r1 | 3,545,648 | 2000 | 15.7 | -0.623 (-0.676, -0.568) | 47.827 (46.094, 49.455) | 25.342 (23.893, 26.904) | -0.435 | -0.009 | 6 |
| r1g | 3,553,840 | 2000 | 15.2 | -0.766 (-0.811, -0.718) | 47.705 (46.126, 49.121) | 26.237 (24.740, 27.670) | -0.619 | -0.008 | 5 |
| r1b | 3,545,648 | 4000 | 29.8 | 0.138 (0.071, 0.210) | 55.453 (53.718, 57.202) | 26.693 (25.097, 28.271) | 0.394 | 0.002 | 8 |

The band level by level: gain in nats over the reference entropy

| level | writer | r1 | r1g | r1b |
|---|---|---|---|---|
| 28 | +0.866 | +1.607 | +1.620 | +1.851 |
| 29 | +1.116 | +1.762 | +1.785 | +2.056 |
| 30 | +1.277 | +1.686 | +1.703 | +2.013 |
| 31 | +1.606 | +1.520 | +1.533 | +1.921 |
| 32 | +3.399 | +2.072 | +1.995 | +3.230 |
| 33 | +1.096 | +0.124 | -0.394 | +1.310 |
| 34 | +0.342 | -0.819 | -1.250 | +0.454 |
| 35 | -0.143 | -1.388 | -1.786 | +0.024 |
| 36 | +0.097 | -1.202 | -1.490 | -0.152 |
| 37 | -0.038 | -3.215 | -3.271 | -2.507 |
| 38 | +0.183 | -3.292 | -3.322 | -2.664 |
| 39 | +0.220 | -3.313 | -3.394 | -2.669 |
| 40 | +0.044 | -3.642 | -3.688 | -3.069 |

The band level by level: codes right in percent

| level | the floor | writer | r1 | r1g | r1b |
|---|---|---|---|---|---|
| 28 | 0.0 | 10.1 | 15.6 | 15.9 | 17.1 |
| 29 | 1.7 | 14.0 | 19.1 | 19.0 | 20.7 |
| 30 | 0.0 | 12.6 | 20.2 | 20.1 | 22.4 |
| 31 | 0.6 | 16.5 | 24.5 | 24.5 | 26.9 |
| 32 | 1.3 | 50.9 | 47.8 | 47.7 | 55.5 |
| 33 | 1.5 | 13.2 | 13.5 | 10.0 | 21.4 |
| 34 | 2.7 | 8.0 | 15.1 | 8.6 | 23.2 |
| 35 | 5.7 | 6.4 | 21.4 | 13.4 | 29.8 |
| 36 | 7.3 | 9.1 | 16.4 | 12.8 | 21.0 |
| 37 | 48.1 | 48.1 | 4.3 | 2.1 | 7.0 |
| 38 | 50.2 | 50.2 | 2.4 | 1.7 | 3.6 |
| 39 | 49.5 | 49.5 | 4.1 | 2.4 | 6.5 |
| 40 | 55.0 | 55.0 | 1.7 | 0.6 | 3.4 |

Where the band's gain sits

| model | levels 28 to 36, gain summed | levels 37 to 40, gain summed | band mean |
|---|---|---|---|
| writer | +9.656 | +0.409 | +0.774 |
| r1 | +5.362 | -13.462 | -0.623 |
| r1g | +3.716 | -13.675 | -0.766 |
| r1b | +12.707 | -10.909 | +0.138 |

By language (level 32, codes right, judge pages a language)

| run | c | python | rust |
|---|---|---|---|---|
| r1 | 49.24 | 51.76 | 42.48 |
| r1g | 50.39 | 50.15 | 42.58 |
| r1b | 55.44 | 59.84 | 51.07 |

The curves

| run | exam steps | gain at those steps | level 32 at those steps |
|---|---|---|---|
| r1 | 0, 500, 1000, 1500, 2000 | -2.296, -1.441, -0.948, -0.707, -0.623 | 2.41, 41.96, 44.88, 47.09, 47.83 |
| r1g | 0, 500, 1000, 1500, 2000 | -2.314, -1.437, -1.053, -0.846, -0.766 | 1.03, 42.47, 45.16, 47.19, 47.71 |
| r1b | 0, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000 | -2.296, -1.430, -0.850, -0.465, -0.219, -0.058, +0.047, +0.104, +0.138 | 2.41, 42.04, 45.01, 50.33, 52.21, 53.65, 54.57, 55.04, 55.45 |

## 7. The literature standing of the hypothesis in section 4, point 2

Read on 12 Dec 2026 between 10:15 and 10:25 IST. How far each source was read is stated.

1. Andrej Karpathy, "A Recipe for Training Neural Networks", 2019,
   karpathy.github.io/2019/04/25/recipe/. Full text read. Engineering practice, no numbers
   attached. Three of its points bear on this ladder. Initialise the last layer so the model
   predicts the class frequencies at step 0: "Setting these correctly will speed up
   convergence and eliminate 'hockey stick' loss curves where in the first few iteration your
   network is basically just learning the bias." Check the loss at step 0. Train an
   input-independent baseline, which "should perform worse than when you actually plug in
   your data". Our floor is that baseline. The predictor's first reading is gain -2.296. The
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
