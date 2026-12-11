# 019 — the loss of every lesson, by kind: built, not yet read

## 2026-12-11, 18:46 – 19:58 IST

An evening of one small log. The reading after the papers had found the
writer's training loss flat: at matched difficulty the control run read
4.859 in its first half and 5.022 in its second, with no fall over 3,000
steps. We serve four lesson kinds in fixed quarters and we never wrote
down a loss for one kind alone. So nobody could say which kind still
teaches this model and which is spent. The plan for that log was written
at 18:46 and put to the owner with two questions. At about 19:02 he
answered: the log is always on, and one row every 100 steps. It was then
built in his order, tests first and seen red, then the thing, then the
breaks. It is finished. It is also unread: no run has written one kind
row yet, so this entry records a tool and its proof, not a finding.

| | at 18:46 on 11 December | at 19:58 on 11 December |
|---|---|---|
| a loss for one lesson kind alone | nowhere: one loss a step, mixed over four kinds | logged before each lesson's update, by form, language, source, hole size and disturbance |
| a switch to forget | planned, OFF by default | none: always on (the owner's word) |
| the reading | none | one flag of the progress tool, `--kinds` |
| proof | none | 87 tests; 67 breaks, all caught by a failed assertion |
| a real reading | none | none yet: three run folders, no kind row in any |

## The order of the evening

- **18:46 – 18:55.** The plan written and committed (5c46779): a
  cumulative table of sums, one row every 100 steps, clean lessons
  compared with clean over the same languages and levels, and two
  questions for the owner.
- **About 19:02.** The owner: "ON" and "Accepted".
- **19:05.** My first correction of the plan file did not land: the edit
  call went out without its file name. Done again, with it.
- **19:11:16.** Stage one (8b83ab4). The module, `kind_loss.py`, with no
  torch in it. Its tests were written first and seen red: the module did
  not exist. On the first green run 34 of 35 passed. The one that failed
  was my own expected value: a sum rounded to six decimals moves its
  square by a few millionths, and I had allowed one.
- **19:20:59.** Stage two (9805ab8). The trainer's hook: five short
  pieces, each on an anchor that is exactly once in the file. The loss is
  filed after the stop on a bad loss and before the update. Nine hook
  tests seen red first.
- **19:32:47.** Stage three (7f441bf). The reading: one flag of the
  progress tool. It printed a line past 100 characters under a long
  folder path; the path is now cut to its last two folders.
- **19:36:44.** Stage three, second part (4279431). Lessons built by the
  real lesson maker of the feed reach the table with their true hole. My
  first page was refused by that maker as too long, before any hook saw
  it: a lesson the maker drops is never a kind row.
- **19:43 – 19:55.** The break runs, in a scratch copy proven green with
  no break first: 38 on the module, 16 on the trainer's hook, 13 on the
  reading. Every one caught by a failed assertion.
- **19:57:31.** Stage four (f26cf8b): the record, with the numbers in
  its message.

## What was built

```
  each lesson's own loss (taken before its update, already computed)
        |
        v
  sums by kind: form x language x clean-or-disturbed x level
               plus source, hole size, each disturbance flag
        |
        v
  kinds.jsonl, one row every 100 steps        always on, no switch
        |
        v
  codec_v2_progress.py <run> --kinds
        |
        v
  per kind:  first window -> last window, change +- error
             FALLS / FLAT / RISES / TOO FEW
```

A kind that falls still teaches. A kind that is flat is spent for this
model. The mixed number is printed last, and marked as the number that
moves with the mix.

## The record

- Tests: 87. 37 on the module, 10 on the hook, 40 in the progress tool.
  Green in the repo and in a scratch copy.
- Breaks: 67. 38, 16 and 13. 67 caught, 0 survived, 0 skipped, none
  caught by a crash instead of an assertion.
- Nesting, counted on the syntax tree: the trainer stays at 2 loops
  inside loops and 14 branches inside branches. The progress tool stays
  at 2 and 6, which is what it held at 5c46779, before this work. The
  new module has 0 and 0.
- ruff: the trainer 19 before and 19 after. The progress tool 6 and 6.

## What it does not say

- No run has been read. On the three real folders the tool says it: no
  kind log there (`no_kind_log_yet.txt` in the evidence folder).
- Unit tests are not the gate. The real loop with a model on the card
  has not written one row. That needs a run: about 1,100 steps from a
  checkpoint copy give two windows of 500.
- The plan's predictions stand as predictions: F2 flat first, F4 with
  the highest floor, F1 and F3 carrying the slope.

## Lessons

- More of my test helpers failed than my code did: a missing attribute
  here, a cell that did not add up there, a parent folder never made. A
  fake row must be a true row, or an honest file reads as a lie.
- I wrote a line ending in `or True`. It is not a test. It went out.
- "No loop inside a loop" broke twice in one evening, once in the
  comparison and once in the dispatch. Count on the tree, before and
  after, and take the baseline from before the work: the last commit is
  not the baseline.
- A reading that checks the last row alone misses a lie in an earlier
  one. My own test found it. Every row of the stretch is checked now.
- An edit tool call without its file name is not an edit. It said so,
  the fifth time today.
