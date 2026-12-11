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

## Read the same night: 20:24 to 21:25

The run: `runs/checks/kinds1100`. The plain recipe from a verified copy
of the writer_v1 checkpoint (step 10,000), to step 11,100. Exit 0 at
21:25:26. MLflow on: run aecf0285, named `writer.check.kinds1100`, in
the Default experiment (the trainer's experiment choice is at fault;
fixed after a run, never during one). 4,316 lessons, 11 rows, 0 damaged,
0 rejected. The page and the json of the reading are in the evidence
folder: `kind_loss_breaks/kinds1100.page.txt` and `kinds1100.json`.

The judge at 11,000, 48 pages never served:

```
                      gain   levels above 0   level 32 right
start, step 10,000    0.745         11            49.40
control, step 11,000  0.507          9            42.76
this run, step 11,000 0.774         11            50.89
```

The control and this run began from the same weights, ran one recipe,
and met the same difficulty at every step I compared. They differ by
0.27 in gain and 8 points at level 32. One judge row cannot tell 0.5
from 0.77. So the control's fall (0.745 to 0.484 over 3,000 steps)
stands on single rows and is not established. Established instead: from
step 10,000 to 13,000 the gain lies between 0.5 and 0.8, flat inside
that noise.

The reading. Window 1: after step 10,000 to 10,500. Window 2: after
step 10,600 to 11,100. Every line is over the same cells, languages and
levels in both windows. Two errors decide. All lines are over all the
kind's lessons, clean and disturbed: no clean cell reached 10 lessons.

```
form F1          5.165 ->  5.055   -0.110 +- 0.067   FLAT   20 cells
form F2          4.763 ->  4.640   -0.123 +- 0.099   FLAT   24 cells
form F3          4.832 ->  4.773   -0.059 +- 0.071   FLAT   27 cells
form F4          4.512 ->  4.590   +0.078 +- 0.075   FLAT   21 cells
lang python      5.088 ->  5.022   -0.066 +- 0.067   FLAT   35 cells
lang c           4.636 ->  4.638   +0.002 +- 0.067   FLAT   31 cells
lang rust        4.656 ->  4.545   -0.110 +- 0.076   FLAT   26 cells
source pages     4.803 ->  4.709   -0.094 +- 0.052   FLAT   13 cells
source real      5.124 ->  5.096   -0.028 +- 0.055   FLAT   13 cells
source synthetic 4.368 ->  4.335   -0.033 +- 0.051   FLAT   13 cells
hole 16          4.732 ->  4.568   -0.163 +- 0.103   FLAT   13 cells
hole 32          4.906 ->  5.000   +0.094 +- 0.182   FLAT    6 cells
hole 64          4.784 ->  4.939   +0.155 +- 0.080   FLAT   13 cells
hole 128         4.925 ->  4.869   -0.056 +- 0.067   FLAT   13 cells
hole 256         4.925 ->  4.777   -0.148 +- 0.060   FALLS  13 cells
hole 512         4.684 ->  4.640   -0.044 +- 0.067   FLAT   13 cells
hole 1024        4.970 ->  4.788   -0.181 +- 0.186   FLAT    3 cells
flag swap        4.773 ->  4.718   -0.055 +- 0.033   FLAT   13 cells
flag d2          4.795 ->  4.732   -0.064 +- 0.036   FLAT   13 cells
flag d3          4.659 ->  4.503   -0.156 +- 0.098   FLAT   13 cells
flag d4          4.958 ->  4.889   -0.069 +- 0.051   FLAT   13 cells
every lesson, mixed: 4.771 -> 4.721
```

`flag surprise` and `flag own` say too few: 4 in 100 lessons are a
surprise, and this recipe was the plain one (own share 0).

What it says:

1. Every kind is flat. 21 readings, 1 falls (hole 256). At two errors
   chance gives one in twenty: that one is chance until repeated.
2. No kind rises. Nothing is being unlearned.
3. No kind falls past two errors. In 1,100 steps the lessons teach this
   model nothing that the loss can see.
4. Every change lies between -0.18 and +0.16. The mixed number hides
   no rising kind.
5. The differences between kinds are large next to that drift, and are
   facts about the model: F1 costs 5.1 against F4's 4.5; python 5.09
   against c 4.64; real commits 5.12 against synthetic 4.37.

The plan's predictions against the result:

- F2 flat first: right (-0.123 +- 0.099).
- F4 with the highest floor: wrong. F4 has the lowest loss of the four.
- F1 and F3 carry the slope: not seen.
- The encoding lesson saturates fast: not seen. F1 is the highest loss.

What the first real run found wrong in the reading, and its fix:

- At this recipe every lesson carries a swap and 87 in 100 a wrong
  instruction (window 1: 2,000 lessons, 2,000 with a swap, 0 clean). My
  rule "clean against clean" left nothing to read. Fixed in the
  progress tool only; the log is unchanged. Each kind is read twice
  now: clean, and all its lessons.
- Tests 87, green in the repo and in a scratch copy. Breaks of the
  tool: 15, all caught, each by a failed assertion. Nesting of the
  tool 2 and 6. ruff 6 and 6.

What it does not say:

- 1,100 steps see a drift of about 0.1 nats and no less. The 3,000-step
  control at matched difficulty gave +0.005 nats a 1,000 steps: flat
  at that length too.
- A flat loss is not a flat judge. The loss reads one code ahead; the
  judge reads a page written free. Tonight the judge is inside its
  noise.
- It does not say which cause holds: an optimizer that stopped, lessons
  that are spent, or a learned part too small. The predictor ladder is
  the next cut at that.

## Lessons, second part

- My plan compared clean lessons, and never asked how many clean
  lessons the recipe serves. The first real row would have told me in
  one line. Ask the data for the size of a cell before building a
  reading on it.
- I reported a fall of the judge on single rows. Two runs of one recipe
  differ by as much as the whole fall. A number needs its run-to-run
  spread beside it before it is called a change.
- Three of four predictions I wrote before the test were wrong. Writing
  them first is what makes that visible. Keep writing them first.
