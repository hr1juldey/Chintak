# The writer's own codes in its lessons (Check 7, OWN): the plan

Written 11 December 2026, 11:35 IST, on the owner's letter A. Nothing in it is coded.
Order of work (the owner's): search the code, write the plan, put it to the room, the owner's
word, the adversarial tests seen red, the build, the tests, the dry run, the smoke, the run.

## 1. The question

The writer never stands on its own codes. Every lesson so far gave it the teacher's codes below
the taught level; at inference it sees its own. Does a lesson that gives the writer its OWN codes
below, a share of the time, teach it to write over them?

## 2. What the records already say (measured; none of it is new)

- The map (`docs/research/MAP_CHECK_2026-12-09.md`). The hole read through each level:
  - the teacher's codes through 28: 37.32; through 32: 85.43.
  - its own from 28: 29.12; through 32: 22.28. Five own levels cost 60 points.
  - the teacher's codes below a level and its own from that level on: from 29: 29.25; from 30:
    37.96; from 31: 47.69; from 32: 56.35; from 33: 81.72.
  - so one own level costs, when it is the first own level: 7.96 at 28, 8.71 at 29, 9.73 at 30,
    8.66 at 31, 25.37 at 32.
  - OWN LIKE RANDOM: yes, at 12 of 12 levels. From level 30 on its own codes hurt more than
    random ones do (section 5, point 5).
  - hard units right with the teacher's codes below: 10.3 at level 28, 13.98 at 29, 12.25 at 30,
    15.93 at 31, 49.1 at 32. With its own below: 10.83, 13.22, 8.89, 7.43, 13.36.
- Check 4 (recipe plan item 41): random codes below, the authors' corruption, 0.75 to 0.25, in
  3,000 steps: FAIL on all three counts. Free writing 21.29 to 19.21.
- The NCM paper, App. F.3: "During training, NCM uses teacher forcing and conditions on clean
  input codes; during inference, it conditions on its own generated codes." And: corruption
  "based on the model's actual errors may better match" inference. Not tried by them. Not tried
  by us.
- The room's #160 (recipe plan item 39): lessons on the model's own codes below the taught
  level, 10 to 15 percent of batches; a frozen snapshot, greedy.
- The sketch test (recipe plan item 64): a true sketch alone reads 85.43; each wrong sketch code
  costs about 0.8; to stay above 70 the sketch may hold about 18 wrong of 100. Its own codes
  agree with the truth at 10.83 of 100 at the sketch levels today.
- The lottery (recipe plan section 10.10): drawing again gives at most +3.68, and no blind pick
  is above +0.49. So the good codes are not lying among the draws of one checkpoint.

## 3. What this run can and cannot reach (said before the build)

- Level 28 has nothing of its own below it. Its lesson is the control's lesson, unchanged. So
  this run acts on levels 29 to 40 only.
- The labels stay the teacher's codes. A perfect student would write, over its own level 28, the
  teacher's codes from 29 on. What that reads is NOT MEASURED. The map has its two neighbours:
  29.12 (its own level 28 alone, read through 28) and 29.25 (the teacher's below 29, its own from
  29). This plan measures the missing row first of all (section 6, the ceiling row). It is the
  most this lesson form can give.
- If the ceiling row reads under 30, the gate of section 6 cannot be passed by this form, and
  the run is read on the map alone. That is said now, so that a FAIL is a measurement.

## 4. The lesson

One lesson, one taught level k, the night run's form (`Run.teach_one`).

1. The given codes come from the teacher, as today.
2. If the lesson is an OWN lesson and k is 29 or more: with the model in eval mode and no
   gradient, for each level lv from 28 to k - 1, the body reads level lv over what is below it
   and its own codes are written into the hole's units of that level. The calls are the judge's
   own (`Run.score_level`, which `free_write` names "the same calls, one level"). Outside the
   hole the codes stay the teacher's. Levels 1 to 27 stay the teacher's.
3. The loss does not change: the head at level k's units that touch the hole, against the
   teacher's codes at k, clean.

## 5. The mix, the start, the cost

- Switch `--own-frac F`, default 0 (off unless asked). The run uses 0.125, the middle of the
  room's 10 to 15 percent. A lesson is OWN when a draw of the trainer's own seeded generator is
  under F. Same seed, same lessons. The level bag is untouched.
- Constant from step 0 (the owner's word, 11:50: constant). The feed's ramp is the difficulty
  of pages, another thing. A rising own share is not built.
- The rollout runs on the model as it is during the run, in eval mode, no gradient. No frozen
  second copy (the owner's word, 11:50).

## 5b. The reward term and its weight (the owner's word, 11 December, 11:50)

The owner: the teacher's codes as the target is right, AND a reward on how the whole page reads;
the weight between the two has to be calibrated.

- The loss of an OWN lesson: the teacher term (the head at level k against the teacher's codes,
  over its own codes below) PLUS w times a reward term. `--own-reward W`, default 0 (the teacher
  term alone, bit for bit).
- The reward term. From the same scores the teacher term uses, the body's codes at level k are
  SAMPLED (the trainer's own seeded generator). The page is then finished from k + 1 to 40,
  greedily, no gradient, over its own codes below and the sampled level k. R is the hole's
  tokens right after that, in percent. The term is -(R - b) times the mean log-probability the
  body gave its sampled codes at level k. b is a running mean of R over the lessons that carry
  the reward; it starts at the step-0 mean, measured in the smoke.
- Why level k only: the graph then holds one forward with gradient and a tail without. A
  gradient through thirteen forwards of the body does not fit the card beside the lesson.
- The calibration, a measurement and not a guess. At step 0, before any update, on the judge's
  24 pages as OWN lessons: the norm of the teacher term's gradient and the norm of the reward
  term's gradient, over the trained parameters (the adapters and the head), lesson by lesson;
  the medians are written down. The run's weight is their ratio, so that at step 0 the two
  terms pull with equal strength. Any other weight is the owner's word, said against those two
  numbers.
- Risk, said first: at step 10,000 the body's choice of a code is nearly flat (a drawn code
  costs 3.358 nats), so its samples at level k are mostly poor and R will move little. The
  reward term may add noise more than signal. That is why its weight is measured and why the
  run keeps the teacher term as the target.
- Cost: an OWN lesson with the reward adds 40 - k greedy level readings and one decode. Not
  measured; the smoke times it.
- `--own-frac` and `--noise` together are refused: one disturbance at a time.
- Start: the checkpoint of step 10,000, on a fresh copy, as every check (recipe plan 10.2).
  3,000 steps, four judges. The control already exists for this start and recipe: 21.29, 19.78,
  21.00, 20.28. No new control is run.
- Cost: NOT MEASURED. An OWN lesson adds k - 28 level readings of one page. The first card step
  times 50 OWN lessons. Stop rule: if an OWN lesson costs more than five times a clean one, stop
  and report. Guess, to be replaced by that timing: the run takes 4 to 5 hours with the judges.

## 6. The rules, written before any number

- Trust. At step 0, on the judge's 24 pages: the OWN lesson's own codes, level by level, against
  the judge's own walk (`free_write`) on the same pages. They come by two roads (the lesson's
  frame, one page at a time; the judge's bank, four pages at a time), so 99 of 100 units must
  be equal. Under that: NOT TRUSTED, and nothing else is read.
- The ceiling row. At step 0 and at the last judge: the hole read with the body's own level 28
  and the teacher's codes from 29 to 40. Today: not measured.
- PASS, the same three counts as Checks 3 and 4: free writing up 8 points or more over 21.29 at
  the last judge (29.29); each judge above the one before; the gain over frequency not more
  than 0.10 nats under its start (0.745).
- The map, the second ruler (`--map` at the last judge, about 18 minutes): the first level where
  the running own reading loses 5 points (today 28); the cost of one own level at 29, 30, 31,
  32 (today 8.71, 9.73, 8.66, 25.37); own like random (today 12 of 12). The map MOVED when the
  cost of one own level falls by half or more at two of the four levels.
- A FAIL with a map that moved is a measurement, not a nothing. A FAIL with a map that did not
  move closes this form: the writer's own coarse codes are the wall, and the question goes back
  to the owner.
- Predictions, written first, mine. The ceiling row reads 30 to 40 at step 0. Free writing at
  the last judge 21.5 to 24 (the gate: NO, two chances in three). The map moves at 29 to 31
  (one chance in two). The cost of an OWN lesson: two to three times a clean one.

## 7. The adversarial tests, seen red first (`tests/test_own_codes.py`, on the fakes)

1. The switch off gives the control's lesson bit for bit: the same loss, the same given codes.
2. With F at 1 every lesson is OWN; the same seed picks the same lessons; another seed moves them.
3. An OWN lesson at level 28 equals the control's lesson.
4. In an OWN lesson: below 28 the teacher's codes, untouched; from 28 to k - 1 its own inside
   the hole, the teacher's outside it.
5. The own codes are made level by level: level 29 is read over the own 28. A fake whose answer
   depends on the codes below it must show it; a lesson that read every level over the teacher's
   codes fails this test.
6. The labels at level k are the teacher's, clean, in an OWN lesson too.
7. No gradient flows through the rollout: the own codes carry none; the graph holds the training
   forward only.
8. The rollout's calls are `free_write`'s, call for call, a level.
9. The model is in eval mode during the rollout and back in train mode after, also when the
   rollout raises.
10. Over 2,000 lessons on the fake, OWN lessons are F within 0.03.
11. With the switch off the judge's row keeps its keys and the config hash equals the control's.
12. A bad F (negative, above 1, not a number) is refused.
13. The trust reading: a fake that disagrees on 1 unit in 100 passes; on 5 in 100, NOT TRUSTED.
14. The ceiling row on the fake equals a hand count.

Break-tests are listed after the tests are green, as for the sketch test (38 and 7 there).

## 8. The diff (searched, not written)

- `scripts/writer_exp/writer_train.py`: `self.own_frac` beside `self.noise` (L273); in
  `teach_one` (L367) one branch after the teacher's codes (L375), beside Check 4's (L377); a new
  method `own_codes_below` (one loop over levels 28 to k - 1, nothing nested in it); the parser
  (`--own-frac`, beside `--noise` at L1354); the judge's trust and ceiling readings in one new
  method, called only when the switch is on; a page under `examples/own.txt`.
- Kinds. The walk is REUSED and not rebuilt: `Run.score_level` (L565) is called as it is. The
  hook, the mix, the trust reading, the ceiling row and the page are NEW.
- Nesting today: for-in-for 2, if-in-if 8. After: the same, unless the build shows otherwise;
  the count is taken before the tests are trusted.

## 9. The room (the owner's rule: a plan goes to the room before he rules)

Posted as #228 at 11:46, after this file was committed (97eadd6); the room stood at #227, its
last six posts all their watchdog's line, so nothing of ours had been answered. Three questions:
a constant own share or one that rises; the teacher's codes as labels over own codes below, or a
reward on the reading of the whole rollout; the rollout on the current weights in eval mode, or
on a frozen second copy (one more gigabyte on the card). Their answers are read at the next
watch and carried to the owner. Until then the plan stands as written.

## 10. What is not claimed

- This plan does not touch the judge's task: a blind hole of 256 tokens in the middle of a page,
  with no instruction. If the map does not move, that task is the next question, and it is the
  owner's.

## 11. Ledger of the build (11 December, as it happens)

64. 11:50. The owner's word: go. Budget: 37 percent of the rolling award used; I alone may spend
    it (no subagents). Rulings: a constant share; the teacher's codes as the target AND a reward
    on how the whole page reads, its weight to be calibrated; the model as it is during the run,
    no frozen copy. Section 5 and 5b carry them.
65. THE BUILD'S SHAPE, written before the tests.
    - New module `scripts/writer_exp/own_codes.py` (imports no trainer): `draw()` (one draw of
      torch's own generator, under F means OWN), `write_own(run, given, k, ctx, span)` (levels 28
      to k - 1 through `run.score_level`, eval mode, no gradient, the hole's units only),
      `finish(run, given, k, ctx, span)` (levels k + 1 to 40 greedily, no gradient, and the
      hole's tokens right), `reward(logp, sample, r, base)` (the term and its running mean).
    - Trainer: `self.own_frac`, `self.own_reward` beside `self.noise` (L273); the two switches
      together with `--noise` refused; in `teach_one` (L367), after span and ctx (L382, L387)
      and before the forward (L388): if OWN, `given = own_codes.write_own(...)`; after the
      teacher's loss: if the reward is asked, `loss = loss + w * reward term` from the same
      scores; `own_readings()` in the judge when the switch is on: the trust (the lesson's road
      against `free_write`'s, by a keeper handed to `free_write` as its `show`), the ceiling row
      (own level 28, the teacher's codes from 29 to 40), and at step 0 the calibration (the
      medians of the two gradient norms over `run.trainables`); `--own-reward calib` uses their
      ratio. Counts in the judge row under `own`.
    - Nesting: `write_own` holds one loop and a try; nothing nested in the loop.
66. 12:01 THE TESTS FIRST. `tests/test_own_codes.py` seen red on the missing module
    (`ImportError: cannot import name 'own_codes'`, exit 2, a collection error): 21 tests.
67. 12:17 to 12:21 THE BUILD. `scripts/writer_exp/own_codes.py` (177 lines, imports no
    trainer) and six hunks in the trainer: the import; the two switches beside Check 4's, with
    `--noise` and `--one-pass` refused together; the hook in `teach_one` (the own codes, then
    the hole read again over them, then the teacher's loss, then the reward term); four
    methods (`own_weight`, `own_reward_term`, `own_calibrate`, `own_readings`); the judge's
    hook; the parser's two flags. Structure, by ast-grep, each pattern proven on a scratch
    positive first: for-in-for 2 and if-in-if 8, the same sites HEAD has (moved down by my
    lines); the two new files, 0 and 0; each new name counted from its definition; each flag
    once. Lint: the trainer 19 findings, HEAD's 19; the new files clean. Five faults in my
    own tests on the first green (a list not cleared; one cleared a line too early; a count
    off by one: level 32 rolls out four levels; a modes list reassigned under its closures;
    the shared fake carries no `show`), then a typo of mine, `run["weight"]` for
    `out["weight"]`, which I misread twice in a traceback before reading the line on disk.
68. 12:45 to 13:12 THE BREAK-TESTS, AND A CORRECTION.
    - The first run said 23 of 23 and 23 of 23, each in 1.2 s. Every run had ended
      "1 error": the copy had no `reference/`, so the trainer could not be imported and no
      break was tested. The count was void.
    - The sketch test's run of this morning (62d0564, "38 of 38 and 7 of 7") has the same
      shape. It was void too.
    - The copy mended (`reference` symlinked) and proven green with no break in it (48,
      then 49) before any break.
    - Three survivors of Check 7, read one by one. Two were equivalent: a level is cloned
      before it changes, so the copy of the whole list at the top of `write_own` and
      `finish` was dead; and `score_level` reads under no gradient itself, so my wrapper
      repeated it. Both lines deleted; the tests that pin the facts stay. One was a hole in
      a test: a reading of zero against a baseline of zero makes the reward term zero, and
      a weight of 3 then equals a weight of 1. The test's baseline is now -10.
    - One break was "caught" by an IndentationError, not by behaviour: re-anchored to keep
      the line and drop only the copy.
    - Two breaks added for the two flags unwired from the command line, and one test that
      sends both flags through `W.main`.
    - FINAL, on a green copy: `own_codes.py` 23 of 23; the trainer 25 of 25. None
      survived, none skipped, no run ended in an error: every catch is a failed assertion.
    - The sketch tables re-run: `sketch_test.py` 38 of 38, after one hole was closed (a spy
      on the range the draft is laid under; in that fixture the draft's code and the
      truth's are one number, so the readings could not tell). The trainer 6 of 7. The
      survivor is line 267, the line that copies `--sketch` into the run: no unit test
      builds the real run; the parser is tested; the line is exercised on the card only.
      The same hole stands for the two new flags (lines 273 to 276): their parser is
      tested through `W.main`; their init lines are read on the card, in the judge row's
      `own.share`.
    - Tests: 29 in `tests/test_own_codes.py`; 20 in the sketch tests (one assertion more);
      lottery 25, show 17, map 26, memorise 29, why 17, noise 5, one-pass 6, writer_train
      9: each file its own process, all green. All 82 files at once died in the cage
      (`std::bad_alloc` at the 44th test, far from the writer): the suite is the selection.
    - Commits: 135846c (this plan), 54a8aa8 (the build, the tests, the evidence under
      `docs/handoff/evidence_2026-12-11/own_codes_breaks/`).
