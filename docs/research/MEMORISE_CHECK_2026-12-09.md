# Check 2, memorise: can the head hold 8 pages? (9 December 2026)

**Verdict by the numbers written before the run: FAIL, and a narrow one.** With the teacher's codes in
front, the head gets 93.08 to 99.05 of 100 hard units right at the thirteen taught levels after 390
steps. Eleven levels pass the bar of 95. Level 38 is at 94.15 (10 units short of 1,180) and level 40 at
93.08 (20 units short of 1,011). Writing the same 8 pages free, on its own codes, it gets 84.36 of 100
tokens (130 short of the 90). The loss was still falling at the last pass. By the reading rule written
at 22:32, before any number was seen, that reads as "not enough teaching": the verdict stays FAIL, and
an extension is the owner's decision.

**What it decides.** The head (6,488,064 parameters, counted from the saved weights; an earlier draft of
the plan said 860,208, the number of the 8 December design) and the adapters can hold 8 pages. "Too small a
head" is not the cause of the night run's flat free writing.

**What it leaves open.** Whether more passes close the last gap, or whether clean lessons (the teacher's
codes below, always) have a ceiling under 90 on memorised pages. And everything about pages it has
never seen: this check measures memorisation, not generalisation.

## 1. The question

Plan `docs/design/WRITER_RECIPE_PLAN_2026-12-09.md`, section 10.4, Check 2. The night run's free
writing sat near 21 of 100 tokens for 9,000 steps. Before any recipe is changed, one question had to be
settled: is the head, the hole's input or the loss unable to hold even a few pages? If it cannot
memorise 8 pages, no amount of data will do. If it can, the fault is in what it is taught.

## 2. The protocol as it ran

All of it was written into the plan before the build (22:05, commit b9c93f3), and the rule for reading
a FAIL before the numbers (22:32, commit 169137c). The switch itself is commit 2b0c922.

- Starting state: a fresh copy of the untouched checkpoint `runs/writer_v1/ckpt/state.pt` (step 10,000;
  965,598,941 bytes; sha256 starts 380b03d1eee9f5e6) under `runs/checks/memorise/ckpt/`.
- Pages: the first 8 lessons the trainer's own door gave (`take_lesson`): 3 Python (2 synthetic F3, 1
  real F4), 3 C (2 real F4, 1 synthetic F3), 2 Rust (1 synthetic F3, 1 real F4). Holes of 62 to 559
  tokens, 2,302 tokens in all.
- Lessons: clean (the teacher's codes below the level, no swapped level, no surprise). One lesson a
  (page, level). A pass is the 8 pages at the 13 taught levels (28 to 40), once each. 15 passes:
  1,560 lessons, 4 a step, 390 steps.
- Order: seed 20261209, never one page twice in a row, the fullest page first.
- Learning rate: the recipe's own peak, held flat by the trainer's own flags
  (`--warmup 1 --horizon 1000000000`). Met: 1.000e-4 for the adapters and 1.000e-3 for the head, at the
  first step and at the last. The reason is in the plan: the checkpoint sits at a fifth of the peak.
- Optimizer state, batch and clip (1.0): the loop's own. Training red lines not read; the machine
  guards kept (none fired).
- Readings, taken before the first step and after the last, on the same 8 pages:
  (a) hard units right at each taught level with the teacher's codes in front, the pages pooled. A hard
  unit is one whose true code is not the level's most common one.
  (b) the pages written free (its own codes from 28 to 40): tokens right, pooled and a page at a time.
- Pass, as written at 18:00 and kept: 95 of 100 hard units at every taught level, and 90 of 100 tokens
  free. A level with no hard unit would be named and left out (none was).
- Clock: launched 22:17:17 (the waiter found the card at 1,074 MiB), 8 pages in hand 22:17:52, the
  before reading done 22:19:02, the page written 22:40:09, closed 22:40:13. The check's own body took
  1,336.7 seconds (22 minutes 17 seconds); the whole pass 22 minutes 56 seconds.

## 3. The numbers

Hard units right, of 100, with the teacher's codes in front (the 8 pages pooled):

| level | groups | hard units | before | after |
|---|---|---|---|---|
| 28 | 419 | 948 | 20.36 | 99.05 |
| 29 | 524 | 1,182 | 23.52 | 98.65 |
| 30 | 655 | 1,476 | 20.73 | 97.76 |
| 31 | 819 | 1,835 | 25.40 | 97.87 |
| 32 | 1,024 | 2,240 | 63.12 | 97.41 |
| 33 | 1,024 | 2,278 | 23.62 | 95.83 |
| 34 | 1,024 | 2,228 | 11.80 | 97.71 |
| 35 | 1,024 | 2,152 | 9.48 | 98.09 |
| 36 | 1,024 | 2,146 | 8.85 | 96.55 |
| 37 | 1,024 | 1,201 | 3.41 | 95.42 |
| 38 | 1,024 | 1,180 | 4.07 | 94.15 |
| 39 | 1,024 | 1,187 | 4.21 | 96.46 |
| 40 | 1,024 | 1,011 | 3.36 | 93.08 |

Tokens right, the same pages written free (its own codes from 28 to 40): 26.41 of 100 before (608 of
2,302), 84.36 of 100 after (1,942 of 2,302). The bar of 90 needs 2,072: 130 tokens short.

A page at a time, tokens right free, before and after:

| page | language | source | form | hole | before | after |
|---|---|---|---|---|---|---|
| 0 | python | synthetic | F3 | 440 | 23.86 | 76.59 |
| 1 | c | real | F4 | 128 | 16.41 | 86.72 |
| 2 | rust | synthetic | F3 | 422 | 26.07 | 84.12 |
| 3 | python | real | F4 | 62 | 17.74 | 75.81 |
| 4 | c | synthetic | F3 | 559 | 29.87 | 87.48 |
| 5 | rust | real | F4 | 252 | 20.24 | 86.90 |
| 6 | python | synthetic | F3 | 311 | 34.08 | 85.85 |
| 7 | c | real | F4 | 128 | 28.91 | 91.41 |

The training loss by pass (the mean of its 104 lessons): 4.2249, 2.9648, 2.1652, 1.6156, 1.2596, 0.9423,
0.6827, 0.5329, 0.4172, 0.3462, 0.2900, 0.2463, 0.2038, 0.1872, 0.1708.

## 4. The reading rule and its outcome

Kolkata's guard (their message #150, adopted in #151, written into the plan at 22:32 while the check
was running and before any of its numbers was seen): the verdict is the pass numbers', and the loss
says which kind of FAIL it is. Still falling: the mean loss of passes 13 to 15 is 5 percent or more
under the mean of passes 10 to 12. Floored: the two means within 2 percent.

Measured: passes 10 to 12 average 0.2942; passes 13 to 15 average 0.1873. That is 36.3 percent under.
**Still falling.** So the FAIL reads as "not enough teaching" at 15 passes. It does not read as "does
not fit". An extension (more passes) is the owner's decision; none was started.

## 5. Readings

1. **The head and the adapters can hold 8 pages.** In 390 steps at the recipe's peak learning rate,
   every taught level went from 3 to 25 of 100 (63 at level 32, the one level the night run moved) to
   93 to 99 of 100. A head that could not hold 8 pages would stay low at the fine levels whatever the
   teaching; levels 37 to 40 went from about 4 to 93 to 96.
2. **The gap that remains is the map's.** On pages it has just learned, with the teacher's codes under
   it, it is right on 93 to 99 of the hard units. On its own codes, writing the same pages free, it is
   right on 84 of the tokens. Before the lessons, the same two readings on the same pages were 3 to 25
   (63 at level 32) and 26. On pages it had never seen (Check 1) the map read 82 tokens right when the
   teacher's codes stood through level 32, and 21 when the body stood on its own codes from level 28.
   Teaching on a page closes most of that gap on that page; 16 points of it stay after 15 passes.
3. **The two short levels are the two finest that carry many codes.** Levels 38 and 40 are 0.85 and
   1.92 points under the bar, 10 and 20 units. With the loss still falling, these are not read as a
   limit.
4. **Python is the lowest of the three, on three pages only.** The three Python pages read 76.59, 75.81
   and 85.85 free; the three C pages 86.72, 87.48 and 91.41; the two Rust pages 84.12 and 86.90. Three
   pages cannot carry a language claim.
5. **The before column has the map's shape.** Level 32 is the high one before the teaching (63.12),
   the fine levels sit near 3 to 4. It is read on other pages than the map's, so the two are not
   compared number by number.

## 6. What this check does not say

- It does not say the night run would have reached 90 free on new pages with more steps. The pages
  here were taught 15 times each.
- It does not say where clean lessons stop. Whether 30 passes bring the free writing to 90, or it
  settles under it, is unmeasured.
- It is one run, 8 pages, one seed, one order. The two short levels are within 2 points of the bar.
- The 8 pages were the first 8 the feed gave at that moment; they are not a sample chosen for anything.

## 7. Files

- The page as the check wrote it: `runs/checks/memorise/examples/memorise_step_10000_224009.txt`.
- The row (kind `memorise`) in `runs/checks/memorise/judge.jsonl`; the log `runs/checks/memorise.log`.
- The copy's own checkpoint at its end state (step 10,390): `runs/checks/memorise/ckpt/state.pt`. It is
  no longer the starting state.
- Code: `scripts/writer_exp/memorise_test.py` (the order, the verdict, the page), the walk in
  `scripts/writer_exp/writer_train.py` (`--memorise N`), tests `tests/test_memorise_test.py`
  (15 tests; 29 deliberate breaks, all caught).
- The night run `runs/writer_v1`: untouched, stopped since 11:55:44 at step 10,000.
