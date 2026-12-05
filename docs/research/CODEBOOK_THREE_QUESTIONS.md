# Codebook: three questions

Research note, Saturday 5 December 2026, 20:10 IST, on the owner's three questions. Nothing here is
built and the live run is not touched. Measured facts carry their source. Estimates say so.

1. How can the codebook training be made faster, and climb more?
2. How much accuracy does the codebook actually need to be usable?
3. Given some accuracy, how much must the rest of the system work for the end goal?

Tables in sections 2 and 3 are the output of `two_legs_math.py`, from three measurements made today:
names are 60.9 of every 100 tokens, 9 of 10 wrong tokens are names, and the teacher's real edits were
49 tokens at the median and 171 at the ninetieth percentile.

## 1. Faster, and climbing more

### 1a. Faster: tokens a second

Measured on this card for this model (205M parameters): 10,300 to 11,200 tokens a second live; 10,796
at micro-batch 8 (7.36 GB); 10,551 at micro-batch 12; 6,217 with the Liger fused loss; 8,402 with the
plain loss at batch 2. That is about 12 TFLOP/s of the card's 25, roughly half. The forward pass is
about 364 MFLOP a token, of which the 151,936-way output layer is 117, or 32 percent.

| Option | Expected | Cost and what it needs | Status |
|---|---|---|---|
| Score only the target plus about 1,024 negatives in training, full vocabulary kept for the exam | up to about 1.5x, from shapes | code, one stop, changes the objective slightly | estimate, unmeasured |
| Compile the model with torch.compile | 1.1 to 1.4x is typical for this size | a stop window to try it; risk of long compiles | estimate, unmeasured |
| Larger micro-batch | none: 10,551 against 10,796 | | measured, worse |
| Liger fused loss | none: 6,217 | | measured, worse |
| A second card | no speed-up of this run | | doubles what can be tried beside it |

Verdict: this card is within about 1.5x of its ceiling for this model. There is no free doubling.

### 1b. Climbing more: accuracy per token

Measured today: +3.3 to +5.0 points for each e-fold (2.72 times) of time, fit quality 0.95 to 0.995.
All three languages still rise. 95.6 percent of the codes are in use. The energy left over after the
last level is still falling. The learning rate is one over the square root of the update number, with
no floor: 1.26e-4 now, about 7e-5 on Monday.

| Lever | Prior | Cost | What it needs | Risk |
|---|---|---|---|---|
| Keep training | measured: +3.3 to +5.0 an e-fold | each e-fold takes 2.72 times longer: 2.1B tokens by Mon 05:00, 5.6B by Wed 14:00, 15B by 16 Dec | nothing | none |
| Cooldown at the snapshot: constant rate, then decay over 10 to 20 percent of steps in a one-minus-square-root shape | strong for language-model pretraining (Hägele et al. 2024): scales like cosine, longer helps, that shape beats linear, checkpoints can be reused and warm-booted | 2 to 4 hours on a copy, once | a decay path in the code, and the planned pause | untested on codebooks |
| Weight averaging for the evaluated weights (average of recent checkpoints, or a running average) | consistent small gains, largest early in training (Hägele et al. 2024; arXiv 2502.06761; Kaddour 2022) | none in training; 0.8 GB of memory for a running average | the trainer keeps no averaged weights and two checkpoint slots: code and a stop | small |
| Muon on the hidden matrices | one compute-matched study: same loss with 48 percent fewer tokens at small scale | a restart with a fresh optimizer state | an A/B from a checkpoint copy on the second card first | no evidence on codebooks |
| Learning-rate arm from one checkpoint: present schedule against a constant 1.2e-4 against a warm restart to 3e-4 | unknown for vector quantizers | 6 hours each | a checkpoint copy and the second card | code churn with a restart to a high rate |
| Bigger dictionary, 8,192 or 16,384 codes a level | 95.6 percent of codes in use says the present one is full; aimed at names | a fresh run | the second card | unmeasured on code |
| Readout output layer tied to the body's vocabulary matrix, frozen, behind an adapter | aimed at names: the readout would inherit subword structure instead of learning 151,936 rows from scratch | about 2x the arithmetic a token (468 against 117 MFLOP), so about half the tokens a day | a fresh run or a warm start, second card | unmeasured |
| Level-weighted or name-weighted loss | none | | | breaks attribution on the live run |

Data is not the limit: 88,381 pages buffered (about 70 hours), 21 GB in reserve, a corpus of about
51 billion tokens, which is 55 days at 0.93 billion a day.

Is saturation inevitable? At some level, yes: a dictionary of 32 levels by 4,096 codes can hold only
so much. Where that level sits for 1,024-token pages is unmeasured. v1 reached 99.74 tokens right per
token on 48-token windows and then stopped. Today's curve cannot be trusted past about a week: it
has no ceiling. Three signs say the run has not saturated yet: all three still rise, the leftover
energy still falls, and the codes are all in use, which points at capacity rather than at stall.

What I would do, in order. Tonight: nothing on the live run. At Monday's snapshot, if the owner
approves a pause of three to four hours: cool the copy down and call that v2.0, then warm the main
run back up from the checkpoint before the cooldown. On the second card, from a checkpoint copy: the
learning-rate arm and Muon, six hours each. Then, as fresh runs, the bigger dictionary against the
body-vocabulary readout, judged on names right. Add the running average at the next restart that is
needed anyway.

## 2. How much accuracy does the codebook need to be usable

"Usable" depends on the use. On the median edit of 49 tokens, with the rest of the system as stated:

| Use | No repair loop | Weak loop: fixes 9 of 10 wrong names, breaks 1 in 1,000 right ones | Strong loop: fixes 19 of 20, breaks 1 in 3,300 |
|---|---|---|---|
| To begin training the writer | about 85 and up | same | same |
| 80 of 100 median edits come out right | 99.49 | 95.57 | 90.23 |
| 90 of 100 | 99.76 | 98.27 | 95.60 |
| 95 of 100 | 99.88 | 99.51 | 98.07 |

- Whole pages of 1,024 tokens, which the product does not need: 99.98 without help, 98.24 even with a
  near-perfect loop.
- Long edits of 171 tokens: 80 of 100 right needs about 99 even with a near-perfect loop (89.8 at
  99). So long edits must be split.
- Where we are (19:43 exam): Python 85.9, C 83.6, Rust 89.2. Enough to begin the writer today.
- Where waiting alone gets to, on the generous curve: all three over 90 on Monday at 20:39 (2.69B
  tokens), over 95 on Saturday at 20:37 (7.44B tokens). On the strict curve C lags by days.

So the practical answer: above 90 is the floor, if the repair loop is strong. About 95.6 makes the
product comfortable with an ordinary loop. 99.5 would give whole pages and is not required.

## 3. Given an accuracy, how much must the rest of the system work

Chance that the median edit comes out whole:

| Dictionary, tokens right | No repair | Weak loop | Strong loop | Near-perfect loop: fixes 99 of 100, breaks 1 in 10,000 |
|---|---|---|---|---|
| 90 | 1.2 | 62.7 | 79.6 | 95.4 |
| 93 | 4.6 | 71.5 | 85.0 | 96.7 |
| 95 | 11.0 | 78.0 | 88.8 | 97.5 |

What the other parts must then do, at a 90 percent dictionary:

1. Author the changed span, not the page. The unit drops from 1,024 tokens, which needs 98.2 even
   with a near-perfect loop, to the edit.
2. Split long edits into spans of about 50 tokens each, authored one after another.
3. The repair loop must fix 19 of 20 wrong names and break fewer than 1 in 3,300 right ones, to reach
   80 of 100. At a 95 percent dictionary it needs only 9 of 10 and 1 in 1,000 for 78 of 100.
4. The writer must add no wrong names of its own beyond the dictionary's. Unknown until it trains.
5. If the loop turns out weak: either the dictionary reaches 95.6 (about next weekend by waiting), or
   the system writes several candidates and lets the tests choose. With one attempt right 8 times in
   10: two candidates give 96, four give 99.8.
6. Two unmeasured helpers: a first pass that names the span's identifiers from the context, and the
   body's own output layer for the few doubtful names.

The first measurement is the loop's two rates on today's readout pages: processor only, about an
hour. It decides between "90 is enough" and "we need 95.6 or candidates".

## 4. Stop or think: the rule I propose

- Not now. The owner's order stands, and every sign says the run is still climbing.
- The dictionary is enough to start the writer today. Whether it is enough for the floor depends on
  the loop's two rates, which no one has measured.
- Re-decide at three points: when the loop's rates are known; at Monday's snapshot; and on the day
  the exam shows two days in a row at or under +0.1 an hour on all three languages.

## Sources

- This repository: `runs/codec_v2/results.jsonl` (exams, speed), `runs/codec_v2/status.json`
  (active code share, learning rate), progress tracker sections 17, 18, 20; `END_PRODUCT_PATH.md`
  sections 3 and 7; `CEILING_AND_LEVERS.md`; canonical decisions on the mixture, batch and readout
  (throughput measurements of 2026-12-04).
- Hägele, Bakouch, Kosson, Ben Allal, Von Werra, Jaggi, "Scaling laws and compute-optimal training
  beyond fixed training durations", 2024 (constant rate with cooldowns; one-minus-square-root decay;
  weight averaging along the trajectory; checkpoint reuse).
- Izmailov et al., "When, where and why to average weights?", arXiv 2502.06761 (averaging on top of a
  schedule improves validation consistently, most early in training).
- Kaddour, "Latest weight averaging", 2022 (averaging the latest checkpoints speeds up loss and
  accuracy).
- Compute-matched Muon against AdamW study, as cited in `END_PRODUCT_PATH.md`.
