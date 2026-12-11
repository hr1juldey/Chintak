# 016 — thirty repeats, one refill, and the rules written first

## 2026-12-10, 00:27 – 2026-12-10, 20:30 IST

Two runs stopped themselves on rows they had already served, and the
morning went to finding why. The control died thirty repeats in, at
01:11:41, with its page unread; Check 3 died the same death at 10:50:14,
on 11 repeats. The cause was in the feed, not the data: a refill after a
resume left the reader standing on a file it had opened only to put rows
back, and a state saved during that wait lost the rows still in flight —
the run read them twice, and its own red line killed it. The fix is three
tests that were seen failing first, then one commit. Around the dead runs
the day built its three teaching checks, each with its rule written
before any number, and the evening measured, by rules written at 18:25,
what drawing again is worth: the plain body holds better drafts than it
can find; the trained writer draws only worse ones than it has. Cost:
two runs stopped within their first hour of card, and both had to be run
again. The lesson: a resume must save the reader whole, and a verdict
needs its rule before its number.

| | at 00:27 on Thursday | at 20:30 on Thursday |
|---|---|---|
| the control | stopped at 01:11 on 30 repeats; page never read | ran again on the fixed reader: 21.29, 19.78, 21.00, 20.28 |
| rows served twice | cause not found; the CPU replays were clean | the refill bug named and fixed tests-first (7ef72d3) |
| teaching checks | two built: 3 one-pass, 4 noise, rules first | three built: 5 the sketch joined at 08:02; 3 back on the card |
| drawing again | 8 December's hint only (43.5 plain, 55.1 best of 8) | measured twice: plain body +18.3, trained writer -4.13 |
| picking a good draft | no rule | no picker: blind -2.3 and +0.2 (P), -6.48 (C), by the rule |

## The order of the day

- **00:26.** How the control runs, written before its 00:30:07 launch
  (744c58b at 00:27; 3fe338b at 00:29 gave the night run's RL-2 line the
  test it lacked): D8's rate held flat — the owner's letter chose A —
  RL-1 to RL-4 unread, the machine lines kept, 3,000 steps past the
  checkpoint. Its page reads FLAT, MOVED or NOT READ by the rule written
  first: free writing within 3 points of 21 at steps 1,000, 2,000 and
  3,000. 119 tests over seven files.
- **00:30.** D9 into the plan (991f524): "You will turn and run check 3
  no matter what happens to check 2 or whatever control you are doing" —
  the control's movement stops being a gate and becomes one more
  variable, reported beside Check 3's. The plan dates the word itself
  about 00:35; the commit is stamped 00:30.
- **00:50.** Check 3, one pass, built (5d6db88): the switch --one-pass.
  One lesson teaches all 13 taught levels of a hole from one pass of the
  body; labels stay clean. Its gate, written first: free writing up 8
  points or more, each judge above the one before, the teacher-forced
  gain not more than 0.10 nats under its start. 5 tests, 24 deliberate
  breaks all caught.
- **00:59.** The judge keeps the body's own codes against the teacher's
  by band, coarse 28 to 32 and fine 33 to 40 — the room's advice #158
  (3dc4e70). The launch stops if the judge-only pass fails.
- **01:05.** Check 4, noise, built (034b4ca): every single code below
  the taught level replaced on its own, 0.75 at the coarsest falling by
  a straight line to 0.25 — the paper's App. F.3 as read; below the
  taught band it runs 0.75 to 0.47. The same gate. 5 tests, 13 breaks.
- **01:11.** The control stopped itself: RL-5, 30 rows served twice, all
  30 inside one window, 01:10:36 to 01:11:41, at step 10,620. Every
  edit reservoir was full; no reader was dry. Its page was never read —
  one judge line, step 0, 21.29 of 100 free.
- **08:02.** Check 5, the sketch levels, built (53e4c96): a lesson's
  level drawn from 24 to 27 only. PASS: the gain over frequency at 0.5
  nats or more at 3 of the 4 levels, at step 1,000. 16 breaks caught.
- **09:41.** RL-5 learns to name the rows (eabfa59): the last 64 rows
  offered twice, each with its first serving; the red line quotes the
  first three. Why: nothing on record said which row the control had
  served twice.
- **09:47.** Plan 10.6 written (bcfc9a9): the stop recorded; the CPU
  replays had cleared the data path (the edit feed, 9,000 rows served,
  none twice; the whole path, 5,387 hand-outs, none twice) and found no
  cause — "it needs what the replay lacks: the card's timing". The stock
  of data was not short: real rows Rust 4,312, C 12,173, Python 81,691.
  The owner's word on data: A, "Keep the feed as it is."
- **09:53.** Check 3 launched. Step 0 read 21.29 free, gain 0.745 nats,
  11 of 13 levels above 0 — the control's own step-0 reading. At 10:50
  it stopped: RL-5, 11 real Rust rows of EditPackFT served twice.
- **12:07.** The cause, and the fix (7ef72d3). A resume puts waiting
  rows back first; the row's file becomes the reader's own file; the
  judge part takes no row, waits inside that refill, and saves "file 0,
  place 30" for a reader of file 1 — the main run then reads file 0
  again, and every waiting row comes a second time (107 of them in the
  probe). The refill now remembers the reader's own file and returns to
  it; a state saved while a refill waits keeps the rows not back yet.
  Three tests, each seen failing first; gate 153 passed.
- **12:13:58.** Check 3 again, from a fresh copy, into
  runs/checks/onepass2; the stopped launch stays untouched as evidence.
  The follow-up commit (e713c04 at 12:16): breaks rerun on the final
  code, 8 of 8; the real feed with the fixed reader, 600 rows taken,
  none served twice, none pushed twice (107 before the fix).
- **12:16 to 18:26.** The control ran again on the fixed code — its
  launch hour is not in the records — and stayed flat: 21.29, 19.78,
  21.00, 20.28, each judge within 3 of 21.
- **18:25.** Plan 10.8, the lottery through the code path, committed
  before any number (4885775; git stamps it 18:26), on the owner's word
  B. Its rules, written first: headroom of 12 or more is much, under 5
  is none; a blind picker needs 3 points or more, under 3 it cannot
  pick. The question: on 8 December eight tries of the plain body held
  better holes than the one try (43.5 against 55.1 by the key) and
  nothing blind could find them.
- **18:33.** The lottery's tests, seen red: the module did not exist.
  Green at 18:36; breaks 24 of 24 on the module, 9 of 9 on the switch;
  gate 249 passed. Two breaks had survived first — the tests were
  wrong, not the code. The rebuilt walk (063d92f at 18:47) changes ONE
  statement of the judge's free_write: the argmax becomes a draw.
- **18:26 to 19:44.** Test P, the plain body, 216 holes of 16, 32 and
  64 tokens, 25 tries, 16.5 seconds a hole. Read at 20:03 by the rule
  (22ecd1d): best of 25 by the key 56.9, kept by confidence 36.3, by
  agreement 38.8. Best of 25 minus the one try, +18.3 — much, by the
  rule; the blind keeps, -2.3 and +0.2 — cannot pick, by the rule. A
  better draft exists among the tries on 154 of 216 holes, and the body
  cannot tell which. The one try reproduced on 216 of 216 holes.
- **20:00:49.** Test C, the trained writer, on a copy of the control's
  finished checkpoint, sha256 equal to the original. R1, temperature 0:
  the rebuilt walk read 20.28, the judge's own free writing 20.28 —
  equal in one row, so the rest may be read.
- **20:11 to 20:51.** R2, 25 tries at 1.0 in 256-token holes, all 13
  levels drawn together. Plain walk 20.28; best of 8 by the key 14.76;
  best of 25 by the key 16.15; kept by confidence 12.53; by agreement
  13.8. Headroom -4.13, which the rule calls none; blind picker -6.48,
  which it says cannot pick; not one of 600 tries read above its own
  page's plain walk — 0 better, 4 within a point, 596 lower. Read by
  the rule and committed at 20:53 (7bd62ff), minutes past the span
  above; the run, not the span, set the hour.

## What was measured, and what was not

- **Measured, the stops:** RL-5, 30 rows, step 10,620, 01:11:41; RL-5,
  11 rows, step 10,740, 10:50:14; reservoirs full, 256 rows a queue, no
  reader dry; the replays clean — 9,000 rows, and 5,387 hand-outs over
  the whole data path, none twice.
- **Measured, the fix:** the three tests failing on the old code; the
  breaks rerun, 8 of 8; the real feed, 600 rows, none twice (107 before).
- **Measured, the card:** the control again, 21.29, 19.78, 21.00,
  20.28; Check 3's step 0, 21.29 free, gain 0.745 nats, 11 of 13 above
  0; every Test P and Test C number above; the exactness proof, 20.28
  against 20.28 and 5.552 against 5.552.
- **Computed, by the rules written first:** the control flat — 1.22,
  0.00 and 0.72 from the 3-point line; Test P +18.3, much, blind -2.3
  and +0.2, cannot; Test C headroom -4.13, none, blind -6.48, cannot,
  0 of 600; the stops' wall clock, 41 min 34 s and 56 min 59 s; Check
  3's first gate count, +1.40 final and +2.05 best judge against the 8
  the gate asks — computed from readings committed in this span.
- **Recorded later, not in this span:** Check 5's read, FAIL — 2 of 4
  levels at 0.5 nats or more, the rule asks 3 (gains 0.147, 0.448,
  0.520, 0.533; free writing fell 21.29 to 12.47 while the control read
  19.78) — plan 10.9, commit 2ad14e9 at 22:36, with the evidence page
  early.page.txt. Check 4's read, FAIL on all three counts — plan 10.10,
  commit 10aec49, 11 December at 01:44.
- **Not in the records:** Check 3's verdict word — its readings are
  committed (final free writing 22.69, highest judge 23.34), the gate's
  8-point count fails on them, and no span commit states the word; the
  tree's entry 017, written after this span, reads it FAIL. Also not in
  the records: the second control's launch hour, and whether Check 3's
  judges climbed.
- **Not built:** any loop on the draw — the lottery is inference only,
  every switch off unless asked; the fourth arm, one pass WITH noise; a
  mild draw and a coarse-only draw were not measured; the one-pass
  checkpoint was not drawn through Test C. Test P's holes were 16 to 64
  text tokens, not codes — the two tests are not one scale.

## Lessons

- A refill that opens another file must hand the reader back its own
  file, and a state saved during a refill must carry the rows still in
  flight. Resume state is a photo of a moving thing; take it whole.
- Replay the launcher, not the checkpoint. The morning's replays were
  clean because they never walked the judge part that waits inside a
  refill; the bug lived exactly there.
- A red line without names costs a morning; the same line with names
  costs a fix. When a guard fires mute, first teach it to quote.
- Rules written before the numbers turned two flat tables into verdicts
  the same evening: 12 much, 5 none, blind 3. No argument afterwards.
- Drawing again is worth only what a picker can find. The plain body
  hides better drafts it cannot find (+18.3, blind at most +0.2); the
  trained writer draws none (0 of 600). A loop must bring what the draw
  does not hold.
- The exactness proof let the rest be read: rebuild the judge's walk,
  prove it equal at temperature 0, then draw.
