# Plan: the loss of every lesson, by kind

Status: PLAN. Waits for the owner's go. Nothing is built.
Date: 11 December 2026. Repo: Chintak, branch main, HEAD d91bc4a.

## 0. The story, in simple words

1. Where we stand. The writer's training loss has not fallen for 3,000 steps at the same
   lesson difficulty (4.86, then 5.02; slope +0.005 nats a 1,000 steps). Free writing is flat
   near 21. The judge's gain fell from 0.745 to 0.484.
2. What we cannot see. We serve four lesson kinds in fixed quarters. The log keeps each kind's
   SHARE, never its LOSS. So we do not know which kinds still teach and which are spent.
3. What this plan builds. One log line of numbers: for every lesson, its own loss, filed by
   kind. And one reading of it: is each kind's loss still falling, flat, or rising?
4. What it proves. For each kind: the shape of its loss curve between two windows, with an
   error bar. That is the paper's test for data (epiplexity study, section 6.1).
5. If a kind still falls: it teaches. Feed more of it.
6. If a kind is flat: it is spent for this model. Feed less, or make it richer.
7. If a kind never fell: it is noise to this model. Drop it.
8. What it does NOT do. It changes nothing the model is fed, nothing in the mixer, nothing in
   the checkpoint, no key in train.jsonl. It is a log and a reading.
9. Why it is first. It is the smallest change, it costs no GPU time, and every later feed
   decision depends on it.

## 1. What exists today (read from the code, 11 December)

1. `writer_train.py` line 1330: `loss = self.teach(lesson, level, swaps)`. One number a lesson.
   It is computed BEFORE the lesson's update. That is the right timing: the model as it is
   before it sees the item.
2. Line 1336: the number goes into a list and is averaged over 4 lessons into `last_loss`.
   The single number is then dropped. It is never kept by kind.
3. Lines 1206 to 1247 (`take_lesson`): the trainer knows, for every lesson: language, source,
   form, the taught level, the swapped levels, D2, D3, D4, the surprise flag.
4. `feed_mixer.py` line 182: the taught level comes from a shuffled bag. Every level once a
   round. So the LEVEL mix does not drift.
5. `feed_mixer.py` line 446: the disturbances are drawn with probability d, and d waves
   between 0 and about 0.9. So the DISTURBANCE mix drifts, and a disturbed lesson has a
   higher loss. A fair curve must compare clean lessons with clean lessons.
6. `feed_types.py` line 58: a Lesson carries `span` (the hole's first and last token),
   `form`, `lang`, `source`, `level`.
7. `feed_log.py`: `train.jsonl` gets one row every 20 steps with the shares of the last
   2,000 lessons. No loss by kind.
8. `own_codes.py` line 35: a lesson is OWN by a random draw. The draw must not be made
   twice. The trainer counts own lessons in `self.n_own` (line 398).
9. The trainer today: 1,531 lines; nested for-in-for 2; nested if-in-if 14 (my counter);
   ruff 19 findings.
10. Rust ran dry once after about 52,000 lessons. So a form's LANGUAGE mix can drift. A fair
    curve must compare a form over the same languages.
11. The progress tool `scripts/codec_v2_progress.py` reads train.jsonl and judge.jsonl. By
    the owner's law it is the only tool that reads progress, so the new reading goes there.

## 2. The design

```
  one lesson
     |
     |  its own loss, taken before its update        (already computed today)
     v
  +-------------------------------------------------------------+
  | the table: cumulative sums, one cell for each                |
  |   form x language x clean-or-disturbed x level               |
  |   and: source x class x level                                |
  |   and: hidden size x class x level                           |
  |   and: each disturbance flag x level                         |
  | a cell holds [n, sum, sum of squares]                        |
  +-------------------------------------------------------------+
     |
     |  one row every 100 steps, appended                        steps never go back
     v
  kinds.jsonl  (cumulative: any window = a later row minus an earlier row)
     |
     v
  codec_v2_progress.py --kinds            first window against last window
     |                                   same languages, same levels, clean lessons
     v
  per kind:  first  last  change +- error   FALLS / FLAT / RISES / TOO FEW
```

Why cumulative sums: a window's count is the difference of two rows. Nothing is lost at a
crash, and any two windows can be compared later.

Why clean against clean: disturbances raise the loss and their rate waves. Mixing them would
fake a rise whenever the wave goes up.

Why the same languages and levels: a kind whose language or level mix changes would fake a
move. Each language-level cell is weighted equally, so counts cannot dominate.

## 3. The diff

### 3.1 New module: `scripts/writer_exp/kind_loss.py` (no torch, no threads, no clock)

1. `EVERY = 100` (a row every 100 steps), `MIN_N = 10` (lessons a cell needs before it is read).
2. `AXES = ("form", "lang")` for the cross table; `SIZES = (16, 32, 64, 128, 256, 512, 1024)`
   for the hidden tokens (a bucket holds at most its name).
3. `class Table`:
   - `add(loss, hidden, form, lang, source, level, flags, one_pass, own_counter)`.
     `flags` is a tuple of names among swap, d2, d3, d4, surprise.
     Returns True when the lesson was filed. Returns False when rejected: a loss that is not
     a finite number, or an empty hole. A rejected lesson is counted, never filed.
     The class is "clean" when the lesson has none of swap, d2, d3, or d4. A surprise alone
     does not disturb: it only raises the chance of the others.
     d4 disturbs an F1 lesson only: the churn is cut into F1 frames alone.
     The level is the taught level, or 0 for a one-pass lesson (all 13 levels in one loss).
     OWN is read from the trainer's counter: the counter moved, so the lesson was own.
   - `row(step, mode)`: `{"step", "mode", "lessons", "rejected", "cells"}`. Sums rounded to
     6 decimals (4 could break the variance identity on very small losses). Keys sorted, so
     the same lessons give the same bytes.
   - `Table.from_row(row)`: continue from a row.
4. `write(folder, row)`: append one line to `kinds.jsonl`.
5. `rows(folder)`: the rows AFTER the last restart (a resume writes smaller steps again;
   older rows are ignored) and the count of damaged rows skipped.
6. `base(folder, upto_step)`: a Table that continues from the last row at or before
   `upto_step`. No file, no such row: an empty table.
7. `at(rows, step)`: the cells of the last row at or before a step.
8. `window(lo, hi)`: one window's `[n, sum, sumsq]` a cell: later minus earlier. A negative
   count (a corrupted pair) raises ValueError.
9. `compare(a, b, *needles, min_n)`: for the cells whose key holds every needle and sits in
   both windows, keep the cells with at least `min_n` lessons in BOTH. Mean = the plain
   average over the kept cells. Error = sqrt(sum of cell variances over cell counts) divided
   by the number of cells. Returns the means, the errors, the change, the error of the
   change, the count of cells.
10. `verdict(change, error, cells)`: FALLS when the change is below minus 2 errors; RISES
    above plus 2 errors; FLAT between; TOO FEW when no cell is left.
11. `lies(row)`: the form, source and hidden-size counts must each equal the row's
    `lessons`. It returns the list of mismatches.

### 3.2 Trainer: `scripts/writer_exp/writer_train.py`, five hunks (DECIDED by the owner, 11 December:
the log is ALWAYS ON: there is no switch)

H1. Import, after line 71 (`from scripts.writer_exp import own_codes as OC`):
    `from scripts.writer_exp import kind_loss as KL`
H2. Start, after line 258 (`self.ln: dict = {...}`): `self.kinds = KL.Table()`
H3. Resume, after line 1392 (the line that prints RESUMED):
    `self.kinds = KL.base(self.out, self.step)`
H4. The hook, in `loop`, after the block that stops on a loss that is not a number (line
    1334) and before line 1335 (`(loss / a.accum).backward()`):
    `self.note_kind(loss, lesson, lang, source, form, level, swaps, surprise, d2, d3, d4)`.
    A short method `Run.note_kind` sits beside `take_lesson`. It holds the flag logic and
    the counter of own lessons, so the loop gets one new line and no new nesting.
H5. The row, in `log_line`, after line 1268 (`FL.write(self.out, self.ln)`):
    `if not self.a.dry_run and self.step % KL.EVERY == 0:` then
    `KL.write(self.out, self.kinds.row(self.step, {...run modes...}))`.

Promises checked by tests and commands:
1. Each anchor text is exactly once in the file, before and after.
2. `ast.parse` passes after every hunk.
3. Nested for-in-for stays 2 and nested if-in-if stays 14 (the same counter, run before and
   after). The new lines add no nesting: the new `if` stands alone.
4. ruff on the trainer stays at 19.
5. train.jsonl gets no new key: the row handed to the log module is its own dict, untouched.
6. The checkpoint file is not touched. The mixer's state is not touched.

### 3.3 The reading: `scripts/codec_v2_progress.py`

1. Flag `--kinds [W]`: W is the window in steps (default 500). It reads `kinds.jsonl` of the
   run folder given as the positional argument.
2. It prints, every line at most 100 characters wide:

```
KINDS  runs/checks/x   steps 10020 to 13000   windows: 10020-10520 and 12500-13000
mode: one-pass off, noise off, own share 0.125
lessons logged 11904, rejected 0. Counts agree across kinds: yes.
form F1  clean  first 4.412  last 4.398  change -0.014 +- 0.031  FLAT    cells 39  lessons 412/405
form F2  clean  first 4.980  last 4.975  change -0.005 +- 0.029  FLAT    cells 39  lessons 418/411
...
lang rust    clean  ...
source real  clean  ...
hole 16      clean  ...
swap         all    ...
```

3. The form lines average over languages and levels. The language lines average over forms
   and levels. Both come from the same cross table.
4. Source and hidden size are averaged over levels. Each disturbance flag is averaged over
   levels, clean and disturbed together (a flag is its own stratum).
5. One extra line at the end: every lesson together, unmatched. It is the number the old
   reading gave, printed for comparison.
6. `--kinds` with `--json` prints the same numbers as a dict.
7. A run without `kinds.jsonl` prints one line saying so and exits 0.
8. A damaged row is skipped and counted. It never stops the reading.

## 4. Tests first (adversarial). Written and seen RED before any module exists.

### 4.1 `tests/test_kind_loss.py` (the module; no torch needed)

Each test names the lie it tries to catch.

T1  An empty table's row has no cells and `lessons` 0. Catches: zeros invented for kinds
    that never ran.
T2  One clean lesson (F3, python, real, 40 hidden tokens, level 32, loss 2.5) lands in
    `form=F3|lang=python|clean|L32`, `source=real|clean|L32`, `hole=64|clean|L32`, each
    `[1, 2.5, 6.25]`. No other key exists. Catches: a lesson filed under a kind it is not.
T3  THE MIX TRICK. In window A a kind has 90 lessons at level 28 with loss 1.0 and 10 at
    level 40 with loss 5.0. In window B the counts are reversed, the losses unchanged. The
    matched means are 3.0 and 3.0: FLAT. A pooled mean would have moved from 1.4 to 4.6.
    Catches: a move of the mix read as a move of the model. This is exactly our 4.86 against
    5.02 problem.
T4  Level 40 disappears in window B. It is not counted. The count of cells printed is 12.
    Catches: a kind that stopped getting hard lessons faking a fall.
T5  A fall three times its error says FALLS. The same sizes reversed say RISES. A change
    inside the errors says FLAT. Catches: a wrong sign or a wrong threshold.
T6  A cell with fewer than MIN_N lessons in either window is dropped. When every cell is
    dropped the verdict is TOO FEW and no mean is printed. Catches: a verdict built on a
    handful of lessons.
T7  A loss that is not a number (nan, inf) is rejected and counted. It lands in no cell.
    Catches: a nan that silently poisons every mean after it.
T8  A lesson with an empty hole is rejected. Catches: a lesson with no answer counted as
    learned.
T9  Bucket edges: 1 and 16 give hole 16; 17 and 32 give 32; 33 and 64 give 64; 65 and 128
    give 128; 129 and 256 give 256; 257 and 512 give 512; 513 and 1,024 give 1,024.
    Catches: an off-by-one that mixes two sizes in one bucket.
T10 A lesson with a swap and D2 is DISTURBED. It sits under `swap|L..` and `d2|L..` and in
    no clean key of any table. Catches: a disturbed lesson read as clean (a fake rise).
T11 D4 on an F1 lesson disturbs it. The same D4 on an F3 lesson does not: it is clean.
    Catches: a flag that marks a disturbance the lesson never had.
T12 A surprise with nothing else is CLEAN in the four tables and sits under `surprise|L..`.
    Catches: a clean lesson thrown out of its own stratum.
T13 After many lessons the rows are cumulative: from one row to the next, n, sum and sum of
    squares never fall, and sum of squares is at least sum times sum over n in every cell.
    Catches: a table that forgets or that cannot carry a variance.
T14 After 300 varied lessons: the sum of the form counts equals the sums of the language,
    class, source and hidden-size counts, equals `lessons`. `lies(row)` returns an empty
    list; break one count by hand and it returns one mismatch. Catches: a lesson lost
    between tables (the owner's rule: a counter that disagrees with the lessons is a lie).
T15 A file holds rows at steps 100, 200, 300, then a restart: 250, 350. `base(upto=260)`
    takes the 250 of the LAST stretch, never the 300 of the first. Catches: a resume that
    double counts the lessons it replays.
T16 A one-pass lesson sits in level 0 and in no level 28 to 40. Catches: a one-pass loss
    filed as if it were one level's loss.
T17 Losses that differ by 0.01 over 100 lessons: the change computed from the rounded sums
    is within 0.0001 of the exact one. Catches: rounding that hides small falls.
T18 The module imports with torch blocked. Catches: a torch import sneaking into a log
    module, which would make it need the card to be tested.
T19 Two tables fed the same lessons in the same order give the same row bytes. Catches: an
    order that depends on dictionary luck.
T20 The own flag: the trainer's own counter moves from 3 to 4 on a lesson: that lesson is
    filed under `own|L..`. The counter staying put: not filed. The counter going DOWN (a new
    run): the flag is False and the table forgets the old count. Catches: a stale counter
    that marks every later lesson as own, or a double draw of the own chance.
T21 `window` on a pair whose later count is smaller than the earlier one raises ValueError.
    Catches: a corrupted file read as a negative number of lessons.

### 4.2 `tests/test_kind_loss_trainer.py` (the hook, on the existing fake of `test_show_sample.py`)

T22 No switch exists (the owner: always on). The row handed to the log module by `log_line`
    is exactly the dict the log module built: no key added to train.jsonl. And at a step
    divisible by 100 one `kinds.jsonl` row is written; at a step between, none.
    Catches: a new key leaking into train.jsonl; a row written at every line or never.
T23 Three lessons of known kinds with losses 2.0, 3.0 and 4.0: after the row is written its
    form cells sum to 3 lessons and the file holds one row. Catches: a hook that logs
    nothing or logs twice.
T24 `note_kind` with a loss that is not a number files nothing and counts one rejection.
    Catches: the nan path.
T25 A dry run writes no kinds row, whatever the step. Catches: rows of zeros from a run
    that teaches nothing.
T26 A resume: rows at 100 and 200 exist in the folder; the base taken at step 200 carries
    the old sums, so the next row continues them. With the restart file of T15 and a resume
    at 250, the base is the 250 row. Catches: sums that restart at zero, or that double count.
T27 Source anchors, each exactly once: the call `self.note_kind(` once in `loop`, placed
    after the stop on a bad loss and before `backward()`; the row written in `log_line` under
    `not self.a.dry_run`; `self.kinds = KL.base(self.out, self.step)` once, after the line
    that prints RESUMED. Catches: the hook moved to a place where the loss is taken after
    the update, or a second call somewhere.
T28 The flag logic by itself: a lesson with swaps is filed disturbed; the same lesson with no
    swaps, no D2, D3, D4 is filed clean; an F1 lesson with D4 above 0 is disturbed; an F3
    lesson with D4 above 0 is clean. Catches: the trainer passing the wrong flags.
T29 The trainer's nesting is unchanged: for-in-for 2 and if-in-if 14 by the plan's counter.
    Catches: a hunk that hid a loop or a branch inside another.

### 4.3 `tests/test_codec_v2_progress.py` (the reading; appended)

T29 A run folder without `kinds.jsonl`: one line says so, exit code 0. Catches: a traceback
    on every old run.
T30 A built file where F2 clean falls from 5.0 to 4.0 with tiny spread and F4 stays: the
    printed lines say `form F2` with FALLS and `form F4` with FLAT, and the printed change
    for F2 is -1.00. Catches: a reading that cannot see a real fall.
T31 Every printed line is at most 100 characters. Catches: a wide table on a narrow screen.
T32 A row whose cell is the text "oops" is skipped and the count of skipped rows is printed.
    Catches: one bad row that kills the reading.
T33 `--kinds --json` returns a dict with one entry per kind, each carrying first, last,
    change, error and verdict. Catches: a reading that exists only as prose.
T34 The built-in lie detector: a file whose form counts sum to 99 and language counts to
    100 prints "Counts agree across kinds: NO". Catches: a disagreement shown as agreement.

### 4.4 The gate after green (commands, not tests)

1. The copy in `~/.hermes/cache/scratch/chintak_mut/` is proven green with NO break first.
2. Mutation run on the new module with a breaks file of at least 16 breaks, among them:
   `>= MIN_N` turned into `> MIN_N`; later minus earlier reversed; the verdict's sign
   flipped; equal weighting replaced by pooling; the both-windows filter removed; common
   cells replaced by union cells; rounding to 0 decimals; a rejected loss filed anyway; the
   base taken from the first stretch; D4 counted for every form; a bucket edge moved by
   one; EVERY set to 200; clean and disturbed swapped; sorted keys removed; the own
   counter not updated; the empty hole accepted; `lies` always returning empty.
3. A catch is a FAILED ASSERTION. A line ending in "N passed" is a survivor and is read.
4. Test files run one by one in the foreground (the whole suite in one process dies):
   test_kind_loss, test_kind_loss_trainer, test_codec_v2_progress, test_own_codes,
   test_show_sample, test_onepass, test_sketch_test.

## 5. Acceptance (all deterministic)

1. With the switch off, nothing changes: no file, same train row, same readings (T22).
2. With the switch on, every lesson taught is filed exactly once under one form, one
   language, one class, one source, one hidden size, one level (T14, T23).
3. The file survives a crash and a resume without loss and without double count (T15, T26).
4. The reading says FALLS for a built fall, FLAT for a built flat, TOO FEW for a thin kind,
    and is not fooled by a changed mix (T3, T4, T5, T6, T30).
5. Every mutation of the new module is caught, or its survivor is read and explained.

## 6. Cost

1. My time: about 3 hours. Tests first and seen red: 45 minutes. The module: 45. The trainer
   hunks and their tests: 30. The reading and its tests: 30. The mutation run: 20.
2. GPU: none for the tests (they run on the CPU fakes).
3. Optional smoke: 40 steps on a COPY of a checkpoint with the switch on, about 3 minutes of
   card, only to see the file appear and the reading read it. It needs the owner's word.
4. The first real reading rides on the next run. It needs at least 2,000 steps with the
   switch on, better 4,000. Window 1,000 steps. No extra card time: the flag rides along.

## 7. What the first reading will decide

Written before the test (all HYPOTHESES):

1. F2 (fix by force) is flat early: its recipe is one of four mutations.
2. F4 (write from scratch) has the highest floor and little slope.
3. F1 and F3 carry the slope. F3 is our real task.
4. A disturbance whose stratum is flat teaches nothing extra.
5. Consequence: the feed moves from fixed quarters toward the kinds that still fall. That is
   a SEPARATE plan, after this reading, with the owner's word.

## 8. What I will not do in this plan

1. No change to what the model is fed. No change to shares, levels, disturbances or ramps.
2. No change to the checkpoint, the mixer's saved state, or train.jsonl.
3. No new module inside the trainer: one short method and six small hunks.
4. No run of the trainer without the owner's word.
5. Nothing written into runs/writer_v1, runs/checks/control, runs/checks/control2,
   runs/checks/onepass.

## 9. The owner's decisions (11 December, about 19:00)

Q1. The switch. He answered ON. So the log is ALWAYS ON and there is no switch at all.
Q2. The window. He accepted: one row every 100 steps.

## 10. Order of work after the go

1. Tests of 4.1 written, run, seen red. Commit.
2. The module written. Green. Commit.
3. Tests of 4.2 written, seen red. The six hunks. Green. The counting commands: anchors
    once, ast, nesting 2 and 14, ruff 19. Commit.
4. Tests of 4.3 written, seen red. The reading. Green. Commit.
5. The mutation run on the copy. Every survivor read. Commit.
6. All seven test files, one by one, in the foreground. Commit and push.
7. Report: what was built, what the tests caught, what is left.
