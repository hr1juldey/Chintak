# The Predictor Ladder: a plan

11 December 2026, 22:20 IST. Written before any test, as the order says.

## 0. The question, in one line

Can any model write our codebook's codes for a hole?
If a small fresh model can, the writer's training is at fault.
If none can, the codebook is.

## 1. Why now

- 11 Dec, 21:25: every lesson kind is flat over 1,100 steps (`runs/checks/kinds1100`,
  chronicle 019). Nothing is being unlearned. Nothing is being learned that the loss
  can see.
- Two runs of one recipe, from one checkpoint, read 0.507 and 0.774 in gain at the same
  step. One judge row is noisy by about 0.27 nats.
- The writer on the 48 pages at 11,000: gain 0.774, level 32 right on 50.89 of 100
  codes (floor 1.28), free writing 21.19 against the teacher's 99.22.
- Three causes are open and nothing so far tells them apart:
  a. the optimizer has stopped moving;
  b. the lessons are spent for this model;
  c. the learned part is too small, or shaped wrong.
- The ladder is a measuring instrument. It is not the next writer.

## 2. The yardstick: the writer's own exam, unchanged

- 48 pages never served (`eval_v2.npz`, 16 a language). The hole: the middle 256 tokens.
- Levels 28 to 40, the taught band.
- T1: gain in nats over the frequency-only floor, the band's mean (`band_gain`).
- T3: level 32 top-1 against its floor of 1.28.
- T4: free writing. The model's own codes feed the next level. The hole is read out
  and its tokens counted against the page.
- New, from tonight's lesson: every number comes with its spread.
  A bootstrap over pages, 1,000 draws, gives a low and a high.
  And a second reading on 240 other pages that were never trained on.
- The writer's marks on the 48 pages are the line to beat: 0.774, 50.89, 21.19.

## 3. What a predictor is

A small transformer that reads the page as codes, not as words.

Input, at level k, for every unit of the page:
1. the cumulative reconstruction after level k-1, pooled at level k's units.
   This is what the codebook's own generator would see (`targets.level_inputs_from_codes`).
2. the frame: the page's final latent with the hole's positions set to zero.
   It is the exact frame, the same information the writer gets from the frame's words.
3. two marks: which level, and which positions are the hole.

Output: a score for each of the level's codes at each unit. The body writer's own
distance form (`body_writer.BodyWriter.code_logits`), one projection read from both sides.

Loss: cross-entropy on the hole's units, levels 28 to 40, one lesson one weight.
Training pages are clean. No instruction. No disturbance.
Holes: one lesson in four at the judge's middle hole, the rest anywhere.

So the predictor holds the same information as the writer, the exact frame and the
coarse hole, and none of the words.

## 4. The rungs

```
                 parameters   steps x pages   my estimate      the question
rung 0  floor          0             0          done          what guessing scores
rung 1  small       3.55M    2,000 x 8       25 minutes      is the ladder predictable?
rung 1b small, long 3.55M    4,000 x 8       25 minutes      is it bigger, or longer?
rung 2  big        25.79M    2,000 x 8       1.5 to 2.5 h    does size move it?
rung 3  writer     same      1,100 steps     61 minutes      are the disturbances it?
```

- Rung 0 is measured: 1.28 at level 32 (`baseline.json`).
- Rung 1: width 256, 4 layers, 4 heads.
- Rung 2: width 512, 8 layers, 8 heads. Same data, same steps as rung 1.
- Rung 3 is the writer itself from the same checkpoint copy, on calm lessons.
  It needs one new trainer switch, `--calm`, OFF unless asked.
- Every estimate is mine. The first 100 steps of each rung give the measured pace,
  and I report that number.

Data for rungs 1 to 2: 6,240 real pages from `data/stack_v2`, through the trainer's own
page cutter (`data.stack_pages`), python, c and rust as evenly as the files allow.
Every 26th page is held out: 240 pages. The other 6,000 train.
No synthetic pages. The 48 judge pages are never loaded for training, and every
training page is checked against them by page key (the rule A25).

## 5. How it is read. Written before any test

The marks: G the band gain, L level 32 right, F free writing.
The writer: G 0.774, L 50.89, F 21.19. A difference counts only outside the spread.

- (a) A predictor beats L by 15 points or more and F by 10 or more.
  The codes can be written without words. The fault is in the writer's training.
  Next: the trunk reads words, a code-space predictor writes codes.
- (b) Rung 1 sits at the writer and rung 2 clearly beats it.
  Size is the lever. The writer's learned part must grow.
- (c) Rungs 1 and 2 sit at the writer, inside the spread.
  The ladder itself gives no more at this scale. The codebook is the wall.
  Next: change the codebook's coarse levels, not the training.
- (d) L is high in every rung and F stays under 40.
  One step is right, the walk is not. The fix is in the walk.

And rung 3, read on its own:
- F or L rises by more than the spread against tonight's plain run: the disturbances
  hold the writer.
- No move: the disturbances are not what holds it.

My predictions, so that they can be wrong on record:
1. Rung 1 reaches L above 70 and F above 50. I expect reading (a). Moderate confidence.
2. Rung 2 adds less than rung 1's lead over the writer.
3. Levels 28 to 31 stay the hardest. The writer has 10 to 17 there.
4. Python costs most, as it does for the writer.

## 6. Build order. Nothing goes on the card before it is green

Stage A, the module, CPU only: `scripts/writer_exp/predictor.py`.
No file writing, no clock, no randomness outside torch's seed.
- `CodePredictor`: the network of section 3.
- `hole_units`: the units of a level that cover a hole (`p1_codes.unit_rows`, reused).
- `step_loss`: one training step's loss.
- `exam`: T1 and T3 by teacher forcing, T4 as a walk, on given pages.
- `spread`: the bootstrap over pages.

Tests, `tests/test_predictor.py`, on a toy codebook of 2 levels and 3 units. Each is
written to be able to fail:
- T1 shapes: logits are [pages, units, codes of that level].
- T2 it learns at all: a hand-made truth is learned to a loss under 0.1 in 200 steps.
- T3 adversarial, no hole: an all-clear mask raises a clear error. Never a silent 0.
- T4 adversarial, the leak: the frame's rows inside the hole are exactly zero.
  And a page whose truth lives only in the frame is NOT learned: the leak test.
- T5 the floor: a predictor with zeroed blocks and the frequency bias scores a gain
  of 0, within 0.01. The yardstick is the writer's yardstick.
- T6 the walk: in free writing the hole holds the model's own codes and the frame the
  teacher's. A recording stand-in for the quantizer proves it.
- T7 the spread: all one value gives a zero spread. Values 0 and 1 give the range 0 to 1.
- T8 same seed, same weights after 3 steps.
- T9 nesting: no loop inside a loop, no branch inside a branch.

Stage B, the card script: `scripts/writer_exp/predictor_train.py`.
- Loads the release exactly as `writer_train` does. Builds the page set. Caches the
  teacher codes. Trains one rung. Judges on the 48 and on the 240.
- Writes `rows.jsonl` and `exam.json` in its own folder, `runs/predictor/<rung>/`.
- Touches no trainer file, no live checkpoint, no writer run.

Stage C: the mutation run of the new module on the scratch copy. Every break caught by
a failed assertion. ruff clean. Nesting counted.

Stage D: the card job. One bounded script, rungs 1, 1b and 2 in order, a gateway line
at each end. A watcher reports every 20 minutes. Short runs: MLflow off (the owner's
rule), one json file each.

Stage E: the chronicle entry, the numbers in chat, simple words.

Stage F, only if D3 is a yes: the `--calm` switch. Tests first. Then rung 3 from a
verified copy of the same checkpoint, the kind log on, a judge at 11,000.

## 7. The exact hunks

New files only, for stages A to D:
- `scripts/writer_exp/predictor.py` (new)
- `scripts/writer_exp/predictor_train.py` (new)
- `tests/test_predictor.py` (new)

Rung 3, one hunk in `scripts/writer_exp/writer_train.py`, on the line that is exactly once:
- L1236, after `d, surprise, swaps, d2, d3, d4 = self.mixer.disturbances(...)`:
  `if self.a.calm: d, surprise, swaps, d2, d3, d4 = 0.0, False, (), False, False, 0.0`
- L1466 onward, the parser: `--calm`, `action="store_true"`, off unless asked.
- No other trainer line changes. The kind log needs nothing: a calm lesson files as clean.

## 8. Risks, and what guards each

- The frame leaks into the hole. Guard: T4, on every page.
- A judge page slips into training. Guard: the page-key check, a stop, never a warning.
- The predictor memorises 6,000 pages. Guard: the 240 held-out pages are read beside
  the 48, and a gap between train loss and held-out loss is printed.
- The judge hole is one place. Guard: one lesson in four trains on it.
- My time estimates are wrong. Guard: the measured pace at step 100, reported.
- A card job dies. Guard: the gateway line and the watcher, as tonight.

## 9. What it does not do

- It does not change the writer, the trainer or any checkpoint of record.
- It does not promise the predictor is the final model.
- It cannot see a difference inside its spread. It says so instead.

## 10. Time, my estimate

- Build and tests: about 2.5 hours, 22:45 to about 01:15.
- The card: about 2.5 to 3 hours for rungs 1, 1b and 2. Readings by about 04:15.
- Rung 3, if wanted: 30 minutes of build, 61 minutes of card.

## 11. The owner's decisions

- D1. Go: build stages A to D tonight and run the card while he sleeps?
- D2. Data: 6,000 real pages, python, c and rust, no synthetic. Agreed?
- D3. Rung 3, the writer on calm lessons: tonight with the ladder, or tomorrow?
- D4. MLflow off for these runs, as they are short. Say if any should have it on.

## 12. Record of the build night, 12 Dec 2026 (what was measured, what changed)

- Stages A to D built; 54 tests green; committed on main, 5cd083d.
- Mutation check on a scratch copy: 48 breaks, 44 caught at once. 3 deaf checks repaired
  and each caught on re-run: beating judged by the low bound when the mean is past the
  bar; a page's gain as the band's mean; no free writing invented for a rung that never
  wrote. 1 survivor is equivalent (a clear unit's cross-entropy is already zero).
- The floor is not 0 on this yardstick. Measured: gain -0.232; from the banks alone
  -0.229; 0.143 of it the cost of codes the reference pages never showed; a fair,
  add-one guesser -0.129. So a gain is nats over the reference pages' entropy, and
  every model compared shares that line. Rung 0's guard is this computed number,
  within 0.02.
- Pace on the card: 0.487 s a step at rung 1 (8 pages, 13 levels), in half precision
  with the backward a level at a time. Full precision kept 13 levels alive and asked
  for 10 GB. The head reads the hole's units only.
- The dry run found the full exam's memorise check reading a key the judge row never
  keeps. It is `memorise_gap` now: nats a held-out page costs more than a trained
  page; 0 is nothing memorised.
- Time: the plan's estimate was wrong in kind. The agent's own tool-call limit stopped
  the night at 01:13, before the card. The runs were launched at 09:05 on the owner's
  word, each with a time budget, all inside the hours before 11:50.
- D4 was not answered: MLflow was left ON, so the four runs are on record in the
  experiment chintak.predictor.
- Feed datasets deleted on the owner's word: 6.37 GB, the three repositories of the
  feed's table and the processed copy of NextCoder. 2.06 GB under other dataset names
  stay for his word: bigcode/the-stack 1.60, codeparrot/github-code 0.29,
  bigcode/commitpackft 0.17.

## 13. What came of the ladder (12 Dec, 11:00 IST)

- The four runs, with every table made by the report tool:
  `docs/research/PREDICTOR_LADDER_RESULTS_2026-12-12.md`.
- By section 5 above, by its letter, no reading fires. (a) asks for codes 15 points and
  free writing 10 points past the writer: the best run is 6.42 and 5.50 past. (b) and (c)
  need a rung at the writer on codes: r1 sits 3.06 under it, r1b and r2 sit above it.
- All four predictions of section 5 missed. They stay above, unedited.
- A gap the owner named at about 11:00: the exam hands every model the true codes of
  levels 1 to 27, and in the one-step test the true coarser codes of the band. No run has
  asked a model to write a hole from nothing. That question is open. It is the owner's to
  send to a test.
- Section 4's rung 3, the writer on calm lessons, was not run.
- The report tool read this result as "(c)" until 11:05, with a sentence the numbers do not
  support. It reads (b) and (c) by their own words now. Nothing was built on the wrong line.
