# The writer's first night, the result (9 December 2026)

Plain words, one idea a line. Numbers come from the run's own files,
read with `scripts/codec_v2_progress.py --writer --hours 0`, the judge
file `runs/writer_v1/judge.jsonl`, and the show file under
`runs/writer_show/` (a debugging copy, not a run).

## 1. What happened, in order

1. Launched 01:48:17 on 9 December.
2. Ran clean through the small hours. The brake held, backed and
   climbed as designed. It gave up for a while at 06:39 (the ramp's
   own "gave up" state, steps 5,600 to 6,620).
3. Stopped by itself 07:30:42 on red line RL-4 at step 6,620.
   That was the brake's reading, not the model's. The brake was read
   again the same morning (commit 4d7cb49).
4. Resumed 08:50:33 by the owner's word, the ramp started over.
5. Stopped by hand 09:23:27, resumed 09:23:45 on the two-way ramp
   (the ramp climbs back after a step down; commit 93fa1e6).
6. Stopped by itself 11:55:44 on red line RL-2 at step 10,000.
   Training loss fell 0.672 (mean of 200 steps) between judge 9,000
   and judge 10,000, and the gain did not go up (0.747 then 0.745).
7. It has not run since. The owner ruled at about 11:20:
   "Leave it as it is and chill."
8. Two read-only passes ran later from a copy of the checkpoint:
   the --show sample at 12:07 and the --why pass at 16:47. Both live
   in `runs/writer_show/`, a debugging folder. The live run was never
   touched after 11:55.

## 2. The judges, step by step

The judge: 48 pages never served. Gain is in nats over knowing only
how often each code occurs. Level 32 is a percent against a floor of
1.28 (a floor of 1.28 means a coin that knows nothing gets 1.28).

1. Step 250: gain -0.181. 1 of 13 levels above 0. Level 32: 9.00.
   Free writing 12.60 (teacher 99.22).
2. Step 500: gain -0.011. 3 of 13. Level 32: 23.55. Free 15.69.
3. Step 1000: gain +0.220. 9 of 13. Level 32: 31.99. Free 19.79.
4. Step 2000: gain +0.332. 8 of 13. Level 32: 34.68. Free 19.56.
5. Step 3000: gain +0.461. 10 of 13. Level 32: 36.08. Free 20.48.
6. Step 4000: gain +0.520. 9 of 13. Level 32: 39.73. Free 19.91.
7. Step 5000: gain +0.568. 10 of 13. Level 32: 39.89. Free 19.53.
8. Step 6000: gain +0.644. 10 of 13. Level 32: 44.86. Free 20.67.
9. Step 7000: gain +0.704. 11 of 13. Level 32: 46.79. Free 21.57.
10. Step 8000: gain +0.704 (flat). 11 of 13. Level 32: 48.57. Free 20.77.
11. Step 9000: gain +0.747. 11 of 13. Level 32: 49.81. Free 22.15.
12. Step 10000: gain +0.745. 11 of 13. Level 32: 49.40. Free 21.29.

Where the gain sits, per level, at the last judge (levels 28 to 40):
28: +0.90, 29: +1.18, 30: +1.30, 31: +1.58, 32: +3.36, 33: +0.95,
34: +0.26, 35: -0.21, 36: +0.06, 37: -0.07, 38: +0.15, 39: +0.21,
40: +0.03.

In words: the six coarse levels (28 to 33) carry everything. Level 32
alone is +3.36. The fine levels (35 to 40) sit at zero.

## 3. Success at dawn, as written before the run

1. "Not stopped by RL-1 to RL-4." NOT MET. It was stopped by RL-4 at
   07:30 (resumed) and by RL-2 at 11:55 (final).
2. "The taught band's gain above +0.10 nats, 8 or more of 13 levels
   above 0." MET, wide. Gain +0.745, eleven levels above 0.
3. "T4 reported with its baseline beside it, whatever it is."
   REPORTED. Free writing 21.29 percent against the teacher's 99.22.
   A small true number: free writing has been flat near 21 since
   step 1,000.

## 4. Data truth (from the last update line)

1. Served twice: 0. (Must be 0. It is.)
2. Readers died: 0. Skipped as seen: 8,259. Net failures: 0.
3. From buffer: 0. Dry sources: none.
4. Language shares of taught lessons: python 33.35, c 33.35,
   rust 33.29.
5. Sources: pages 50, synthetic 25, real 25. Forms F1 to F4: 25 each.

## 5. What the curve says (a reading, not a promise)

From the tool's fitted curves, each judged to the end of the run's
clock (RL-7 would have ended near 00:04 on 10 December, step 15,281):

1. GAIN: the log curve fits best (typical miss 0.019). At the end of
   the clock it reads 0.873, give or take 0.019. Fairly sure.
   It would reach 1.000 around step 25,185 (10 December, 10:00 if
   the run went on) — a long read past the judges, weak.
2. LEVEL 32: the log curve says 54.0 give or take 2.8 at the end;
   the bend curve says 48.4. The two disagree, so this one is shaky.
   On the log curve it would reach 75 percent around step 128,936
   (four more days of running) — far past the judges.
3. FREE WRITING: the bend curve says it settles near 20.71 give or
   take 1.08; the log curve says 22.87. Shaky, but both agree on the
   shape: it has stopped rising. It reaches 30 or 50 never on either
   curve.

## 6. What the body actually wrote (the --show sample)

The file: `runs/writer_show/examples/show_step_10000_20261209T121502.txt`.
It was made at 12:15 from a copy of the checkpoint at step 10,000,
which is the run's last step — the file and the run agree. It was
opened in the owner's Firefox at 12:16:14.

Three pages, each a judge page never served:

1. PYTHON. Tokens right: body 22.27 percent, teacher's codes 100.
   The truth: `self.conv1 = SpectralNorm(nn.Conv2d(...`.
   The body wrote: `if   self self = = =(` and lines of
   `self ... = ...` and `)`.
2. C. Tokens right: body 27.34, teacher 100.
   The truth: `CLI_MOD_DESC_HDR_VERSION_ERROR = 8863,`.
   The body wrote: `_MAJOR  DED = = 8863,` — the first number is
   right, the name is not.
3. RUST. Tokens right: body 17.97, teacher 100.
   The truth: `use byteorder::{ByteOrder, LittleEndian};`.
   The body wrote: `useuse;` `::::;` and comment words (`TODO`,
   `prelude`) in the right places.

What the pages say, in plain words:

1. The body has the SHAPE and not the NAMES. Indentation, line
   pattern (`name = number,`), brackets, topic words: right.
   The names themselves: wrong.
2. The shape is there by level 32. In the "picture developing"
   section the skeleton is already on every page after level 32.
3. The fine levels (33 to 40) do not sharpen it. They swap one wrong
   name for another.
4. This agrees with the judge table: the gain lives in levels 28 to
   33; levels 35 to 40 sit at zero.

## 7. What it means for the looping design

The owner's design: loop with new information each turn, stop early
when confident.

1. Today a loop with an early stop on confidence would stop near
   level 32. The picture would be no worse and no better than the
   full 40 levels.
2. What is missing is the fine levels conditioned on the BODY'S OWN
   coarse codes, not on the teacher's. The judge shows the body's own
   codes match the teacher's on only 5.5 percent of positions —
   flat since step 1,000. That is the own-codes gap.
3. So the loop's turns have no new information in the fine levels:
   they add noise to a coarse picture that is already half right.

## 8. The one line that does not move

Free writing: 12.6 at the start, 21 to 22 since step 1,000, 21.29 at
the end, while the teacher sits at 99.22. It has not moved in 9,000
steps and both fitted curves say it settles here.

## 9. A note on RL-3

1. The contract says three flat judges in a row stop the run.
2. As coded, RL-3 compares every judge since the first positive one,
   so it cannot fire on this run (the gains after step 250 are all
   positive, so the mean keeps rising).
3. The owner ruled on 9 December at about 11:20: leave it as it is.
   Nothing was changed.

## 10. The next decision for the owner

The run is stopped and will stop again at once if resumed as-is:
RL-2 reads the last two judges (9,000: 0.747, 10,000: 0.745), a
resume carries them along, and the first update line fires the same
red line. This was measured by replaying the trainer's own rule on
the checkpoint's own record.

So the choice is:

1. STAY STOPPED and read the sample work already on disk (the recipe
   plan commits 7527125 and 9e096fb are the road to the next run), or
2. RESUME FOR REAL, which needs a rule change (RL-2's window or its
   comparison) by the owner's word first — then the run has 5.30
   hours left on RL-7 and the curve reads gain about 0.87 at the end.

No code was changed for this document. The run, the nurse and every
tool were left exactly as the owner left them.
