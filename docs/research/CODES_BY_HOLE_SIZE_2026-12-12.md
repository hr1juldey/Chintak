# The code writer by hole size (Gate 1 of the plan of 12 Dec 2026)

Read 12 Dec 2026, 19:03 to 19:31 IST. No training. About six and a half minutes a size on the card.

## The question
At the size of a real edit, does the writer that writes codes stand with the writer that wrote text?

Nearest answered line: 8 Dec, holes by size (`docs/handoff/MORNING_REPORT_2026-12-08.md`, item 36).
Why it is not that line: that writer is not this one.

## The rule, written at 18:45, before any number
Bar: the text writer of 8 Dec, tokens right 60.7 at 16 tokens, 50.7 at 32, 34.9 at 64.
- PASS: within 3 points of the bar at 32 AND at 64.
- ANSWER A: above the bar by more than 3 at both.
- ANSWER B: below by more than 3 at both, but 40 or more tokens right at 16. Goes to the owner.
- FAIL: below by more than 10 at every size, or under 30 at 16.
Control first: the reading at 256 must sit within 2.0 of 21.19.
Prediction on record: 30 to 40 tokens right at 64, under the text writer at every size.

## The readings
The writer of record, checkpoint step 11,100 of `runs/checks/kinds1100`, on the judge's pages,
free writing, tokens right out of 100 (`free.own_tokens_right` in the last row of each judge file).

| hole in tokens | the code writer | the text writer, 8 Dec | the gap |
|---|---|---|---|
| 16 | 22.14 | 60.7 | -38.56 |
| 32 | 22.40 | 50.7 | -28.30 |
| 64 | 21.09 | 34.9 | -13.81 |
| 128 | 20.83 | not on record | none |
| 256 (control) | 20.85 | not on record | none |

Control: 20.85 against 21.19 on record (the step 11,000 row). Gap 0.34, inside the 2.0 allowed.

## The result
FAIL. Below the bar by more than 10 at 16, 32 and 64. Under 30 at 16.

## What it means
1. The code writer reads the same at every size, about one token in five. From 128 to 256 the gap is 0.02.
2. The text writer got three times better when the hole was small. The code writer does not.
3. A smaller hole does not help it. More samples do not help it either: they assumed a real chance a sample.
4. It does not say the codebook is bad (it reads 99 of 100), nor that handed codes fail (handed, they read 85).
5. The wall is the sketch, and it is not an artefact of the exam.

## Where the rows are
`runs/exam_by_size/s16/judge.jsonl`, the same for `s32`, `s64`, `s128`, `s256`: the last row, kind `judge_only`.
The flag: `scripts/writer_exp/writer_train.py --judge-only --hole-size N` (commit 8efaf32; 0 means the judge's own 256).
The exam runs with the Hub allowed: in offline mode the trainer asks the Hub for one dataset page first.
Not run: the mutation check of the small function `hole_span`.

## What this test does not say
How good a draft must be for the reader to finish the job when the coarse codes come from somewhere else.
That question is open. One point is on record: true codes through level 32 read 82.
