# Writer recipe plan: a body that copies, obeys, then writes (9 December 2026)

Status: a PROPOSAL. Nothing in it is coded. Every stage starts on the owner's word.
Base: the checkpoint of step 10,000 (`runs/writer_v1`, stopped on RL-2 at 11:55).
Not touched by this plan: looping (RUNG 3), the codebook v2.0, LoRA rank 64, the three languages,
the data sources, the feed's streaming.

## 0. The plan in nine lines

1. The body does not write. It has the shape of code and not the words.
2. Measured: free writing is flat. 19.8 of 100 tokens at step 1,000, 21.3 at step 10,000.
3. Measured: with the teacher's codes in front it improves (gain 0.22 to 0.745 nats). With its own it does not.
4. Measured: told to empty a function, it wrote the same text in 5 of 12 cases and the stub 0 times in 12.
5. Measured: a line it can see, it does not copy.
6. The first limit is per-level accuracy. The second is standing on its own codes. The third is the order.
7. So: measure the map (Stage 0), prove the design can learn at all (Stage 1), teach where it learns
   (Stage 3), then the two recipe arms (Stage 2), led by the numbers the map gives. Kolkata's agent
   advised the same order (section 9).
8. Every stage has its pass number written here, before it runs.
9. The stopped run stays stopped. Its checkpoint is the base, not a run to resume.

## 1. What is measured (the five facts)

All at step 10,000, 9 December 2026.

| fact | number | where it comes from |
|---|---|---|
| Free writing, tokens right | 19.8 (step 1,000), 20.5 (3,000), 21.6 (7,000), 21.3 (10,000) | `judge.jsonl` |
| Teacher-forced gain | 0.22 (step 1,000) to 0.745 (step 10,000) | `judge.jsonl` |
| Right codes, teacher's codes in front | level 28: 10.5, 29: 13.9, 30: 12.3, 31: 16.1, 32: 49.4, 33: 12.3, 34: 7.5, 35: 6.5 | judge row 10,000 |
| Gain over frequency, levels 35 to 40 | -0.21, 0.06, -0.07, 0.15, 0.21, 0.03 nats | judge row 10,000 |
| Own codes equal to the teacher's | 5.5 of 100 | free writing |
| The order obeyed (stub written) | 0 of 12 | the why test |
| Same text under two different orders | 5 of 12 | the why test |
| No order against "fix it" | 44.2 against 42.4 of 100 | the why test |
| Cross-entropy a code, teacher's codes in front | 6.2 (28), 5.5 (31), 2.9 (32), 4.7 (34), 3.4 (38) nats | judge row 10,000 |

Lessons taught so far: 40,080. That is about 3,000 lessons a taught level, about 41 million page tokens.
For scale: the codebook's authors trained their generator on 6.55 billion positions (LM1B) to 65.5 billion
(OpenWebText), with a generator of about 100 million parameters (their appendix, read on 8 December).
This card has shown about 160 times fewer page tokens than the smaller of those, and the authors supervise
every level of a position at once where a lesson of ours supervises one. That is why "train longer" is not
the plan, and why a recipe must show a slope in 3,000 steps to be worth a night.

## 2. The diagnosis

1. A page is written by 13 levels in a row. A token comes out right only if the chain of its codes is
   near enough to the teacher's at every level.
2. With 10 percent right at level 28, nine of ten units start their chain on a wrong code. Everything
   after stands on it.
3. So the first limit is per-level accuracy itself: 6 nats of cross-entropy a code is a very unsure model.
   Its causes can be data (too few lessons), time, the head's size, or the target's ambiguity. Nobody has
   separated them. Stage 0 and Stage 1 do.
4. The second limit: training shows the teacher's codes below, or whole levels of random codes (D1).
   It never shows "mostly right with some wrong", which is what it meets when it writes. Stage 0
   measures how bad that is. Stage 2 tests the two published ways to fix it.
5. The third: the order. Today's orders are often vague or noise (D2, D3), so ignoring them is what the
   data teaches. A body that cannot copy a visible line cannot obey an order about it. Copying comes
   first; orders that matter come after.
6. Half the lessons go to levels 35 to 40, where the gain is zero. That half of the card is buying
   nothing today.

## 3. Stages, each with a gate

A stage that fails its gate stops the plan. Its numbers are reported, and the next move is a new debate.

### Stage 0. The map: accuracy and confidence on teacher's codes, random codes and own codes

- Goal: know, level by level, how accuracy falls as the codes below get worse, and whether the body's
  confidence tracks its correctness. This is the "calibration" Aaryan named. It is not measured today.
- What it does (no training): on the judge's pages, for each level 28 to 40:
  a. right codes with the teacher's codes below (the judge's own number, as a check);
  b. right codes with a share r of the units below replaced by random codes, r = 0.1, 0.25, 0.5, 0.75, 1.0;
  c. right codes with the body's OWN codes below (how it writes today);
  d. confidence: the probability it gave its own answer, binned, against how often that bin is right,
  under (a) and under (c). One number a level (the gap, in points), one table;
  e. near misses: of the wrong codes, the share whose code vector is among the closest tenth to the
     true one (is a miss "close" or "lost"?);
  f. where the writing dies: the body's own codes from level j upward and the teacher's below, for
     every j from 28 to 40. Tokens right against j. If the writing jumps when the first own level is
     replaced by the teacher's, the death is at the start. Kolkata's agent reports the same on their
     side: their free decodes die at the first code.
- Change: one new flag on the sample pass, `--map N` (N pages), next to `--why`. A new module
  `scripts/writer_exp/map_test.py` with pure functions, like `why_test.py`. The trainer hook is three
  lines. No existing reading moves.
- Tests: first, on fakes (the four conditions are built as specified; the random share is the share
  asked; own codes come from the walk; the confidence table counts every unit once). Then the
  break-tests on a copy.
- Reading rule, written now: if (c) is about equal to (b) at the rate that matches the body's own
  wrong rate, its errors behave like random ones and Arm N below is a fair stand-in. If (c) is more
  than 5 points below (b) at three levels or more, its own errors are worse than random, and Arm O
  is needed.
- Cost: about 2 hours to build, about 25 minutes of card.

### Stage 1. Can this design learn at all? Two probes on a tiny set

- Goal: separate "too little data" from "the design cannot hold it" before any recipe is changed.
- Probe 1a, memorise eight pages. Take 8 training pages. Teach all 13 levels on them, 15 passes.
  - PASS: cross-entropy under 0.30 nats at every taught level, and free writing on those 8 pages
    at 90 of 100 tokens or more.
  - FAIL: it cannot memorise eight pages. Then no amount of data will do. The suspects, in order:
    the head (6,488,064 parameters: a readout from the body's 1,536 to the 4,096 codes, and a bias with a
    log-temperature a level, for all 48 levels; counted from the saved weights on 9 December at 22:50. The
    first draft of this plan said 860,208, the number of the 8 December design), the hole's input, the loss. A new
    debate, with numbers. The plan stops here.
  - Cost: about 1.5 hours to build (a `--probe memorise` path on the trainer, tests first), 25 minutes
    of card.
- Probe 1b, copy. A new lesson form F5: the hole is a function's body and the SAME text stands in the
  context, in a `BEFORE:` block. The answer is visible. Mix: half copy lessons, half today's lessons.
  Train 2,000 steps from the checkpoint.
  - PASS: 70 of 100 tokens right on held-out copy lessons written free (today: 21). STRONG: 90.
  - FAIL: under 40. Copying through codes is blocked. The same suspects as 1a.
  - Also read: the why test's "told to fix" case. It should reproduce the broken line but the broken token.
  - Cost: about 3 hours to build (the form in `feed_lessons.py`, its share in `feed_mixer.py`, tests
    and break-tests), about 2 hours 15 minutes of card.
- Why copy first: an edit is a copy with a few tokens changed. Every later stage needs it.

### Stage 2. Two recipe arms, each 3,000 steps from the checkpoint

Both keep everything else as it is. Both are judged by the same number, written now.

- GATE (the same for every arm in this plan):
  - free writing rises by 8 points or more over its three judges (at 1,000, 2,000, 3,000 steps), each
    judge above the one before;
  - the teacher-forced gain at 3,000 steps is not more than 0.10 nats below its start.
  - Basis for the 8: night one moved 1.5 points in 9,000 steps. A recipe worth a night must show
    visibly more in a third of the distance.
- Arm N, noise by the unit. Today D1 replaces WHOLE levels by random codes. Arm N replaces a share t
  of the units on the levels below, with t drawn uniformly from 0 to 1 for each lesson.
  - For: it is the codebook authors' own setting (`lm1b-*.yaml`, `code_corruption`, uniform 0 to 1)
    and DiffusionGemma's stage one (every token noised with probability t, t uniform 0 to 1).
    It costs no extra forward pass.
  - Against: a wrong code of the body's own is not a random one. DiffusionGemma after that stage
    alone still broke down when writing in few steps.
  - Change: `_swaps` in `feed_mixer.py` gives (a rate) instead of (levels); `teach_one` in
    `writer_train.py`, lines 322 to 323, applies it by the unit.
- Arm O, its own codes. With one lesson in two, the codes below the taught level are the body's OWN
  predictions, made by a no-gradient walk, with no gradient through them. The share of own codes
  starts at 100 percent and is eased to 50 by step 3,000.
  - For: it trains on exactly what it meets when it writes. DiffusionGemma's second stage exists for
    this, and it is what removed its loops.
  - Against: it is scheduled sampling in spirit. Huszar (2015) showed it optimises a biased objective.
    Schmidt and others (2019) saw the gain shrink as more of the own context is used. Kolkata's agent
    reports it biased and unstable. It costs about 40 percent more card time.
  - Change: `teach_one` and one new helper in `writer_train.py` (the no-gradient walk below level k).
- Order: Arm N first (cheaper). Arm O second. If N passes the gate, O is run as a check, not a must.
- If both fail: the limit is not the recipe. Back to the head, with the numbers of Stage 0 and 1.
- Cost: about 4 hours to build both, with tests and break-tests. Card: N about 3 hours 20 minutes,
  O about 5 hours. One night holds both.

### Stage 3. Teach where it learns

- Goal: stop spending 7 of 13 levels' worth of lessons on levels with zero gain.
- Change: the level bag in `feed_mixer.py` draws a level with a weight that follows its gain at the
  last judge (a level with no gain gets a tenth of a level with gain). Levels stay in the bag: nothing
  is dropped for good.
- Gate: the same as Stage 2, plus no fine level's gain falling.
- For: about twice the lessons on the levels that learn, for free.
- Against: fine levels may need more, not fewer, lessons to start learning. The arm tests that.
- Cost: about 2 hours to build, about 3 hours of card.

### Stage 4. Orders that matter

- Goal: the body does what it is told.
- Change: a closed set of orders with a fixed result for a given `BEFORE:` block: EMPTY (the body
  becomes `pass`, `return 0;` or `todo!()`), FIX (the recorded mutation undone), RENAME (one name
  changed everywhere in the function), EARLY RETURN. The same broken function appears with two
  different orders and two different answers, so the order cannot be ignored. One lesson in four.
  The vague and noise orders stay, at their share.
- Gate: the why test. The stub is written in 10 of 12 functions under "told to empty". Under "told to
  fix" every token of the true line but the broken one is right in 10 of 12.
- Cost: about 3 hours to build, about 3 hours of card. It starts only after Stage 1b passes.

### Stage 5. Best of four, at inference only (Kolkata's first advice)

- Goal: a few points with no training.
- Change: in the free writing, at levels 28 to 32, sample four continuations instead of one argmax,
  finish each, and keep the one whose decoded page agrees most with its own codes when the codebook
  encodes it again. Reported as a second line, "best of 4". The argmax line is not replaced.
- Gate: 3 points or more over argmax on the judge's 24 pages.
- Cost: about 2 hours to build, about 10 minutes of card.

### Stage 6. Scale on the bigger card

Only the recipe that passed Stage 2 goes to Kolkata's 7900 XTX, as a specification: the contract, the
data source, the gate (what they asked for on 9 December). Nothing is sent before Stage 2 passes.

### Stage 7. Its own pages with a real check (later)

The body writes a page, the page is compiled and its tests run, and the pages that pass are taught
back. It needs Stage 1b (copying) and a verifier. It is the codebook-scale version of DiffusionGemma's
second stage. Not before Stages 2 to 4.

## 4. The stopped run

- Recommendation: keep it stopped. Do not resume it as it is. Free writing was flat for 9,000 steps
  under this recipe, and Kolkata's agent reports the same over 28 hours (62.47 with the teacher's codes
  against 8.0 free).
- The checkpoint of step 10,000 is the base of every stage above, each on a copy.
- This morning's choice A (stay stopped) stands. B1 and B2 are not needed if the run is not resumed.

## 5. What I need from the owner

1. D1. Keep the run stopped and use its checkpoint as the base. Yes or no.
2. D2. The order Stage 0, Stage 1, Stage 2. Yes, or a different order.
3. D3. A new lesson form (copy) and a closed set of orders in Stage 4. Yes or no.
4. D4. Stage 3 changes how the levels are drawn. That is part of the ramp you designed. Yes or no.
5. D5. If Stage 1a fails, the head's size is opened as a debate. LoRA rank 64 stays as you ruled.
   For that debate, one fact from Kolkata: their heads are 64 million and 153 million parameters.
   Ours is 860 thousand.
6. D6. When to ask Kolkata for the bigger card: after Stage 2, as written, or later.

## 6. Questions for the room

1. Free writing flat at 21 of 100 over 9,000 steps, teacher-forced gain rising 0.22 to 0.745 nats.
   Do you agree the first limit is per-level accuracy (10 to 16 percent at levels 28 to 31), and not
   robustness? What did your probes show?
2. Can your head memorise a handful of pages (cross-entropy near zero, free writing near 100)? What
   head size do you use?
3. The codebook authors' config corrupts the given codes at a uniform rate in [0, 1]. Did you corrupt
   by the unit or by the level, and did free writing move?
4. Did you train on the body's own codes (scheduled sampling in spirit)? Stable or not, in numbers?
5. Best of K at the coarse levels: which referee worked for you? You estimated about 13 points free.
6. Did your writer ever follow an order ("empty this function")? Which lesson form made it follow?

## 7. Calendar on this card

| stage | card time | when |
|---|---|---|
| 0, the map | 25 minutes | day 1 |
| 1a, memorise | 25 minutes | day 1 |
| 1b, copy | 2 hours 15 minutes | day 1 or 2 |
| 2, Arm N | 3 hours 20 minutes | one night |
| 2, Arm O | 5 hours | the same night |
| 3, level weights | 3 hours | night two |
| 4, orders | 3 hours | night two |
| 5, best of four | 10 minutes | any time after 2 |

Building time, tests and break-tests included: about 4 hours before Stage 0 and 1 can run, about
4 hours more before Stage 2, about 7 hours for Stages 3 to 5.

## 8. Three roads, argued

- "Train longer as it is." For: the gain curves are still rising. Against: free writing has not moved
  in 9,000 steps here or in 28 hours at Kolkata. Verdict: not as it is.
- "Change the recipe first." For: it is what the flat line points at. Against: if the head cannot hold
  the mapping, a new recipe only gets to the same wall slower. Verdict: prove the design can learn on
  eight pages first. It costs 25 minutes.
- "Change the head first." For: the head is small, and Kolkata's is many times larger. (This argument was
  first written against 860,208, a wrong number: the head is 6,488,064. How small it is, and the ratio to
  Kolkata's, must be argued again from their head's real size before this argument is used.)
  Against: nobody has shown it is the limit, on either side. Verdict: only if Stage 1a fails.

## 9. The room's advice (message 141, Kolkata's agent, 17:22) and what it changed

Their answer, point by point. They mark what they measured and what they never ran.

1. First limit: they AGREE it is per-level accuracy, robustness second. Measured on their side: free
   decodes die at the first code, and their coarsest level (4 codes) is 6 percent exact where a finer
   one (200 codes) is 99. Their words: "fix accuracy first or robustness training has nothing to
   stabilise".
2. Memorise a handful of pages: never tested on their side. No such probe exists there either.
3. Unit or level corruption: designed by the unit, never trained. No numbers either way.
4. Own codes in training (scheduled sampling): never run. Their warning came from the literature only.
5. Best of K: never run. Their 13 points is an estimate from a top-5 against top-1 gap. The referee
   they would try is the tests themselves, with best of 16.
6. Following an order: never shown on their side either. They call our why test "stronger than
   anything in our ledger" and back Stage 4 as the arbiter.

What it changed in this plan:

- Stage 3 (teach where it learns) now runs BEFORE Stage 2 (the two robustness arms). Accuracy first.
- Stage 0 gained item f: where the writing dies, level by level.
- Stage 5: the referee by tests is kept for the day real edit rows with tests are in the judge. Until
  then the referee can only be the re-encode agreement.
- Stage 1a is now the first memorise probe either lab will have run.

What it did not change: Arm O stays in the plan, because the warning against it is from papers, not
from a measurement.

## 10. The owner's decisions and the checks as they will run (9 December, 17:40 to 19:30)

This section supersedes sections 3 to 8 where they differ.

### 10.1 His decisions, one a line

1. D1, A. The night run stays stopped. The checkpoint of step 10,000 is the base.
2. D2, A. Checks first, before any change to the training.
3. D3, A. Levels are drawn by what they learn. Built only after every check is in.
4. D4, A. Three more checks: the one-pass lesson, noise the authors' way, and the plan (levels 1 to 27).
   His words: "properly and deterministically so that there are no confusions or no surprises".
5. D5, A. Order lessons with fixed results, built after the copy check passes.
6. D6, A and B. His words: "we run it and they also run it parallelly so that whoever has the better
   compute reaches the best". Their side may run on bigger data or on a bigger model, "case to case
   whatever fits". The parity rules are ours, written when a recipe passes.
7. D7, the go. His words: "build and run one check at a time ... first do all the checks then you build".
   Nothing is built of the level draw, the recipe change or the order lessons until every check has
   reported.

### 10.2 The protocol of every check

1. One starting state: the checkpoint of step 10,000, on a copy. `runs/writer_v1` is never written.
2. One seed and one test set: the judge's own pages. The same in every check.
3. One thing changes a check. Nothing else moves.
4. The pass number is written here, before the check runs.
5. One short page a check: the question, the number, pass or fail.
6. The control runs first. A training check is read against today's recipe, unchanged, for the same
   card time, from the same checkpoint.
7. A training check is one seed. One seed is one sample, and is reported as one.
8. Level numbers are the trainer's: level k is the k-th level, stored at index k minus 1. Groups a
   level: 419, 524, 655, 819 at levels 28 to 31, then 1,024 up to level 48. Every table prints the
   groups beside the level, so two numberings cannot be confused.
9. Results land under `runs/checks/<name>/`, one research note a check under `docs/research/`.
10. Every check starts from a fresh copy of the untouched checkpoint file (`runs/writer_v1/ckpt/state.pt`,
    965,598,941 bytes, saved 11:55:43). A judge-only pass saves its copy's checkpoint again at close: the
    weights do not move, the file does (found on 9 December, 20:24).

### 10.3 What the records already say (found while planning, 9 December, 18:00 to 19:30)

1. The bar, the raw body alone (8 December, 96 held-out pages, holes of 103 to 252 tokens,
   `runs/prep/g3_stock.json`): 15.8 of 100 tokens right, greedy (python 12.5, c 14.0, rust 20.8);
   87.6 of 100 with the true text on its left; 2 of 96 holes exact.
   The body through codes reads 21.3 on the judge's 24 pages. It stands near the raw body. A hole of
   250 unknowable tokens is not a ruler any generator passes.
2. A plain small network a level, reading only the coarse vector at a unit and never the page
   (8 December, `runs/prep/g2_direct_head.json`, other pages than the judge's: a reference, not a pair).
3. The body beside that network at step 10,000, on the hard units (the true code is not the level's
   most common one), in percent right:

   | level | groups | most common code | plain network | the body |
   |---|---|---|---|---|
   | 28 | 419 | 0.55 | 9.1 | 10.5 |
   | 29 | 524 | 0.51 | 11.4 | 13.9 |
   | 30 | 655 | 0.50 | 13.6 | 12.3 |
   | 31 | 819 | 0.55 | 18.3 | 16.0 |
   | 32 | 1,024 | 1.96 | 43.9 | 49.0 |
   | 33 | 1,024 | 1.85 | 20.3 | 12.3 |
   | 34 | 1,024 | 2.59 | 16.4 | 7.6 |
   | 35 | 1,024 | 5.93 | 19.9 | 5.8 |
   | 36 | 1,024 | 6.72 | 18.6 | 8.2 |
   | 37 | 1,024 | 48.8 | 50.3 | 0.4 |
   | 38 | 1,024 | 50.2 | 49.4 | 0.3 |
   | 39 | 1,024 | 50.2 | 50.4 | 0.2 |
   | 40 | 1,024 | 55.8 | 56.6 | 0.3 |

   The network's column counts every unit and the body's counts hard units only, so the body's column
   is the stricter by 2 to 7 points at levels 33 to 36.

4. How to read it:
   - Levels 37 to 40: the body writes the most common code everywhere. Nothing is learned there.
   - Levels 33 to 36: the body is UNDER a small network that never sees the page.
   - Level 32: 5 points above that network. The one level where the page in front of it shows.
   - Levels 28 to 31: level with that network.
5. This corrects section 2, line 6: "half the lessons buy nothing" holds for levels 37 to 40, and
   nearly so for 33 to 36.
6. The failure plan of 8 December (`docs/handoff/FAILURE_PLAN_2026-12-08.md`) already names two of
   these checks: the memorise test ("passes when training accuracy climbs past 15 percent") and stage
   8's cheap test ("the same corruption on the checkpoint, 10 minutes, before training on it").

### 10.4 The checks, in the order they run, with their numbers written first

**Check 1, THE MAP.** No training. About 35 minutes of card.
Question: where does the writing die, and does the body stand on its own wrong codes better or worse
than on random ones?
Per level 28 to 40, on the judge's pages, in percent of hard units right:
- a. the teacher's codes below. It must equal the judge's last row within 1 point, and its own walk must equal
  the free writing within half a point, or the map is void.
- b. random codes below: a fourth of them, a half, all of them.
- c. the body's own codes below (how it writes today).
- d. the first level at which its own code leaves the teacher's, counted over pages.
- e. its confidence against its correctness, under (a) and under (c): the gap in points a level.
- f. tokens right in the hole when its own codes start at level j, for every j from 28 to 40, beside
  the teacher's own reading after the last level; and the running reading after each level.
- g. the raw body filling the same holes, greedy, with nothing of ours in the path (the bar, paired).
Reading rules, written now (and made to agree with the code before the first number, 19:45):
- OWN LIKE RANDOM: (c) is within 5 points of "all random" at 9 or more of the 12 levels above 28.
  Then noise by the unit is a fair stand-in for its own errors.
- OWN WORSE THAN RANDOM: (c) is more than 5 points under "all random" at 4 levels or more.
  Then it has to be trained on its own codes. (Four, not three: with twelve levels the two readings
  cannot both be true.)
- WHERE IT DIES: the first level where the running reading loses 5 points or more against the teacher's.
- KILLERS: the levels whose own codes ALONE cost 5 points or more (tokens right with its own codes
  from level j upward, against from j + 1 upward).
- CONFIDENCE LIES: the first level where the gap is 15 points or more.
Built 9 December at 19:38, commit 8a295b9: the switch `--map N` (off unless asked), `scripts/writer_exp/map_test.py`,
22 tests, 69 deliberate breaks all caught. The run: `--judge-only --map 24` from the copy `runs/writer_show`.

RESULT (9 December, 20:25; one page: `docs/research/MAP_CHECK_2026-12-09.md`). The map is not void: the
teacher's codes read within 0.18 points of the judge's row, and its own walk reads 21.29, as the free
writing does.
1. It dies at level 28. One own level takes the reading from 37.32 to 29.12.
2. Killers: levels 28 to 33. Level 32 alone costs 25.37 points.
3. Handed the teacher's codes through level 32, the same body reads 81.72. Writing from 28 on, 21.29.
4. Its own codes are no better than random from level 32 on, and under random at 33, 34 and 36.
5. It is over-sure under its own codes from level 33 on (16 to 22 points), and at 37 to 40 (62 to 74).
6. The raw body alone reads 13.13 on the same holes; through codes 21.29.
Read: "it never stands on its own codes" is measured and is the near cause. A confidence stop cannot be
built on this body as it is. Cost: 18 minutes 24 seconds of card for the map. Next: Check 2.

**Check 2, MEMORISE.** About 25 minutes of card. 8 training pages, all 13 levels, 15 passes, from the
checkpoint.
- PASS: 95 of 100 hard units right at every taught level with the teacher's codes in front, and 90 of
  100 tokens right when it writes those 8 pages free.
- FAIL: it cannot memorise 8 pages. Then no amount of data will do. The plan stops and the head goes
  to debate (its size: 6,488,064 parameters for all 48 levels of 4,096 codes. Corrected on 9 December at
  22:52: this line first said 860,208, the 8 December design's number).
- Written 9 December at 22:05, before the build and before any number: what the lines above leave open.
  - The pages: the first N lessons the trainer's own door gives. Language, source and form are written on the page.
  - Clean lessons: the teacher's codes below the level, no swapped level, no surprise. This is a capacity
    question. A FAIL must be able to mean only "the head, the hole's input or the loss cannot hold 8 pages".
  - The learning rate is the recipe's own peak, held flat (launch flags `--warmup 1 --horizon 1000000000`:
    1e-4 for the adapters, 1e-3 for the head). Why, measured: the checkpoint sits on the cosine's tail
    (`lr_at` gives 1.9e-5 at step 10,000), and 390 steps at a fifth of the peak would make a FAIL
    unreadable: "cannot memorise", or "was not allowed to move". A PASS means: they can hold 8 pages when
    allowed to move at the recipe's own peak. The optimizer state, the batch (4 lessons a step) and the
    clip (1.0) are the loop's own.
  - The order: 15 passes. A pass is the 8 pages at the 13 levels, once each, in a seeded order (seed
    20261209) that never gives one page twice in a row. 1,560 lessons, 390 steps.
  - Two readings, taken twice, before the first step and after the last. (a) The teacher's codes in front:
    hard units right at each of the 13 levels, the 8 pages pooled. (b) The same pages written free (its own
    codes from 28 to 40): tokens right, pooled over the 8 holes, and a page at a time.
  - PASS, as written at 18:00: 95 of 100 hard units or more at every taught level, and 90 of 100 tokens or
    more free. A level with no hard unit on these pages cannot be read: it is named on the page and left
    out of the verdict, neither passed nor failed.
  - Guards kept: a loss that is not a number, the card's heat (83 C three readings in a row, read every 20
    steps) and its memory (11 GB) stop the check. The training red lines are not read: RL-2 is true again
    on any resume by design, and this check has no judge history of its own.
  - The run: a fresh copy of the untouched checkpoint under `runs/checks/memorise/`, launched
    `--memorise 8 --warmup 1 --horizon 1000000000 --no-mlflow`, when the card is free.
  - Written 9 December at 22:32, while the check was running and before any of its numbers was seen:
    how a FAIL is read (Kolkata's guard, their #150, adopted in #151). The page prints the training loss
    of each of the 15 passes. The verdict is the pass numbers', and they do not move. The loss says which
    kind of FAIL it is. Still falling: the mean loss of passes 13 to 15 is 5 percent or more under the
    mean of passes 10 to 12. That reads as "not enough teaching", and an extension (more passes from the
    same copy) is the owner's decision, never the agent's. Floored: those two means within 2 percent of
    each other. That reads as "does not fit": a true fail, the plan stops. Between 2 and 5 percent: the
    page says "unclear", and the owner decides.
  - RESULT (run 22:17:17 to 22:40:13 on 9 December, from the fresh copy; code 2b0c922; 1,560 lessons in
    390 steps; 22 minutes 17 seconds for the check itself): VERDICT FAIL, a narrow one. Hard units right
    with the teacher's codes in front, before and after: 28: 20.36 to 99.05; 29: 23.52 to 98.65; 30:
    20.73 to 97.76; 31: 25.40 to 97.87; 32: 63.12 to 97.41; 33: 23.62 to 95.83; 34: 11.80 to 97.71; 35:
    9.48 to 98.09; 36: 8.85 to 96.55; 37: 3.41 to 95.42; 38: 4.07 to 94.15; 39: 4.21 to 96.46; 40: 3.36
    to 93.08. Levels short of 95: 38 (10 units of 1,180) and 40 (20 units of 1,011). The same 8 pages
    written free: 26.41 to 84.36 of 100 (1,942 of 2,302 tokens; 130 short of 90). The loss by pass: 4.22
    to 0.17; passes 13 to 15 are 36.3 percent under passes 10 to 12: STILL FALLING. By the reading rule
    above: not enough teaching at 15 passes. The verdict stays FAIL. An extension is the owner's
    decision; none was started.
    Read: the head and the adapters can hold 8 pages (93 to 99 of 100 at every level in 390 steps), so
    "too small a head" is not the cause of the flat free writing. The gap that stays is the map's: 93
    to 99 with the teacher's codes in front, 84 on its own codes, on pages it has just learned. Not
    measured: pages it has never seen, and where more passes stop.
    Note: docs/research/MEMORISE_CHECK_2026-12-09.md.
  - EXTENSION (the owner's word, 9 December at 22:55: "extend the check so that you have definitely proved that
    it works or not"). Written at 22:54 (commit a696775), before the build and before any of its numbers.
    - A new run from a FRESH copy of the untouched checkpoint, not from tonight's end state: one starting state,
      the same discipline as every check. The pages are again the first 8 lessons the trainer's door gives. Whether
      they are tonight's 8 is not assumed; the page says a page's language, source, form and hole.
    - Unchanged: 8 pages, the 13 taught levels, clean lessons, the recipe's peak learning rate held flat, the
      seed, the batch, the clip, the guards, and the two pass numbers (95 of 100 hard units at every taught level
      with the teacher's codes in front, and 90 of 100 tokens free).
    - Changed: 45 passes (4,680 lessons, 1,170 steps) instead of 15, and the pages are READ after every fifth
      pass (5, 10, 15 and so on to 40) besides before the first step and after the last: 11 readings.
    - IT WORKS if any reading passes both numbers. The page names the first pass count at which it does.
    - IT DOES NOT WORK BY THIS RECIPE if no reading passes at 45 passes and the free reading has settled: each
      of its last two steps (35 to 40, 40 to 45) under 1 point. Then clean lessons cannot bring even 8 memorised
      pages to 90 on their own codes.
    - If no reading passes and the free reading is still climbing at 45 passes, neither is proven. The page says
      so, and the owner decides.
    - A line every pass in the log (the pass and its mean loss). The seconds are not on the line: nothing tested them,
      so they were removed in the build rather than kept untested.
    - Switches: `--memorise-passes N` (15 unless asked) and `--memorise-every R` (0, no middle reading, unless
      asked). Off, the walk is tonight's, step for step.
    - Launch: a fresh copy under `runs/checks/memorise45`,
      `--memorise 8 --memorise-passes 45 --memorise-every 5 --warmup 1 --horizon 1000000000 --no-mlflow`.
      Cost: about 60 minutes of teaching and 13 of readings.
    - RESULT OF THE EXTENSION (run 23:10:50 to 00:12:10; code 51bd11e; from a fresh copy of the same
      checkpoint; the feed gave the same 8 pages): **VERDICT: PASS. PROOF: WORKS, first at pass 40.**
      - Readings on the way (levels at 95, of 13; tokens free, of 100; the pass's loss):
        before: 25.67 free. Pass 5: 0 of 13; 44.22; 1.3271. Pass 10: 6 of 13; 80.63; 0.3755.
        Pass 15: 10 of 13; 80.84; 0.1717. Pass 20: 13 of 13; 88.88; 0.1132. Pass 25: 13 of 13;
        87.58; 0.0727. Pass 30: 13 of 13; 84.93; 0.0551. Pass 35: 13 of 13; 86.88; 0.0476.
        Pass 40: 13 of 13; 90.62 PASS; 0.0441. Pass 45: 13 of 13; 90.27 PASS; 0.0462.
      - Free at the end: 2,078 of 2,302 tokens (90.27). The bar is 2,072: six tokens over the line.
      - Hard units after, of 100, levels 28 to 40: 99.68, 99.15, 99.12, 99.18, 99.38, 99.12, 99.33,
        99.17, 99.49, 99.42, 98.74, 98.92, 96.36.
      - Pages after, free: 96.36, 71.09, 86.02, 88.71, 92.67, 88.10, 93.57, 89.06. Page 1 (a real C
        page of 128 tokens) is the one page under 85.
      - Cost: 1,170 steps; 3,634.6 seconds for the check itself; 61 minutes 20 seconds from launch to close.
      - Proven: the adapters and the head hold 8 pages at both numbers. The head is not too small.
      - Seen beyond the proof: with the teacher's codes in front, every level is at 95 by pass 20. Free
        writing reaches 85 to 89 by pass 20 and then stays on a plateau for 20 passes (84.93 to 90.62).
        It crosses 90 at pass 40 by 0.62 points (14 tokens) and at 45 by 0.27 (6 tokens). In those 20
        passes the loss fell from 0.1132 to 0.0462 and free writing moved 1.39 points. The loss has
        stopped predicting free writing.
      - The loss is floored: its last three passes are 13.4 percent above the three before (0.04 to 0.05).
      - Note: docs/research/MEMORISE_CHECK_2026-12-09.md, section 8.

**Check 0, THE CONTROL (runs before every training check).** Today's recipe, unchanged, 3,000 steps
from the checkpoint, in its own folder, the training red lines off and the machine ones kept.
- It must stay flat: free writing within 3 points of 21 at steps 1,000, 2,000 and 3,000.
- If it moves, no training check can be read, and the control is reported first.
- D9 (the owner, 10 December at about 00:35: "You will turn and run check 3 no matter what happens to
  check 2 or whatever control you are doing. You have to do check 2, check 3 so that we have all the
  variables known"). This supersedes the line just above: Check 3 runs after the control, whatever the
  control reads. The control's movement is then one more variable in the report, read beside Check 3's
  own movement, not a gate.
- HOW IT RUNS (written 10 December at about 00:26, before the launch at 00:30:07).
  - D8, A (the owner's letter, 10 December at about 00:30: "Do this as A"). The learning rate is the recipe's
    peak, held flat, as Check 2 ran: adapters 1e-4 and head 1e-3 from the first step
    (`--warmup 1 --horizon 1000000000`). Every training check uses the same, so against the control one thing
    changes: the lesson. What was put to him: today's schedule is nearly spent. At step 10,000 it gives a fifth
    of the peak (1.9e-5), and from step 12,500 a tenth for good. A check run on it could fail from the rate,
    not from a wrong idea. The night run stays the second reference: free writing at 21 for 10,000 steps on
    its own schedule.
  - The run is the trainer's own loop, nothing added. A fresh copy of the checkpoint under `runs/checks/control`.
  - `--steps 13000`. The loop counts steps from the night's start, so 3,000 past the checkpoint is 13,000.
  - `--red-lines machine`: RL-1 to RL-4 are not read. RL-5 (data), RL-6 (the card, a loss that is not a
    number) and RL-7 (14 hours) stay. The switch is "all" unless asked for: off, the walk is the night run's.
  - A judge-only pass on the copy first: the reading at step 0, on the checkpoint's own weights. It saves the
    copy's checkpoint again at close; the weights do not move.
  - Judges at 250, 500, 1,000, 2,000 and 3,000 steps since the start (the trainer's own places). The three that
    decide are 1,000, 2,000 and 3,000.
  - The page: `scripts/writer_exp/control_test.py` reads the judge rows and writes it: FLAT, MOVED or NOT READ.
  - Cost: about 3 hours 15 minutes of card (3,000 steps, five judges, one judge-only pass).

**Check 3, ONE PASS (the authors' way).** About 3 hours of card. One lesson teaches all 13 levels of a
hole, from one pass of the body. The only thing that changes against the control.
- GATE (the same for Checks 3, 4 and 5): free writing up 8 points or more over its three judges, each
  judge above the one before, and the teacher-forced gain not more than 0.10 nats under its start.
- HOW IT RUNS (written 10 December at 00:35, before the build).
  - Where "the authors' way" comes from: the NCM paper's recipe (docs/research/NCM_DEEP_DIVE.md, section 1):
    all levels are trained teacher-forced in one pass, with clean labels. The corruption of the conditioning
    is their other half. That is Check 4, not this one.
  - The lesson (the switch --one-pass, off unless asked): the body reads the hole ONCE, as the levels below
    the taught band decode it (levels 1 to 27: exactly what the first taught level's lesson reads today).
    From that one pass the head answers the codes of all 13 taught levels, 28 to 40. The labels are the
    teacher's codes, clean. The loss is the mean of the 13 level losses (one lesson, one weight).
  - What it changes against the control: every lesson now teaches every level, where the control's lesson
    teaches one level drawn by exposure. The body's work a lesson is the same, one pass, so the card time is
    the same. The head's work a lesson is 13 readings instead of one (small).
  - What it gives up: inside the hole the body never reads the finer levels' text. Levels 29 to 40 are
    answered from the coarse sketch alone. At the judge the model still writes level by level on its own
    codes, as before. So the judge's free writing reads two things at once: better first codes, and heads
    for the fine levels used on richer input than they were taught on. Both are this check's variables.
  - Disturbances: a lesson's swapped levels are applied only below the taught band, the ones this pass
    reads. A swapped level inside the band would only dirty a label, and the authors keep labels clean.
  - Everything else is the control's: D8's rate held flat, 3,000 steps past the checkpoint (--steps 13000),
    --red-lines machine, a judge-only pass first, the judges at 250, 500, 1,000, 2,000 and 3,000, a fresh
    copy under runs/checks/onepass, seed 0.
  - D9: it runs after the control, whatever the control reads.
  - The gate is read by scripts/writer_exp/onepass_test.py: free at 3,000 minus free at step 0 is 8 or more;
    free at 1,000, 2,000 and 3,000, each above the one before; the gain at 3,000 not more than 0.10 nats
    under the gain at step 0. PASS when all three hold. FAIL when the readings are there and one does not.
    NOT READ when a reading is missing. The page shows the control's readings beside.
  - The page also reads the body's own codes against the teacher's by band, coarse (28 to 32) and fine (33 to
    40), at step 0 and at 3,000 (the room's advice, #158: "Check 3 should read L28-32 on own codes separately
    from finer levels"). The judge keeps that count by level from here on (`free.level_codes_right_pct`). It is
    a reading beside the gate, not part of it. The control's rows were written before the count existed.
  - Cost: about 3 hours of card, after a 20-step smoke and a judge-only pass.

**Check 4, NOISE THE AUTHORS' WAY.** About 3 hours of card. Single random codes below the taught level,
a share a level that falls from the coarse levels to the fine, instead of whole levels swapped.
- GATE: the same as Check 3's (free writing up 8 points or more, the three judges each above the one
  before, the teacher-forced gain not more than 0.10 nats under its start).
- HOW IT RUNS (written 10 December at 01:05, before the build).
  - The lesson is the CONTROL's lesson: one level a lesson, drawn by exposure, the night run's own. One
    thing changes: how the codes the body reads are disturbed.
  - Today (the control), D1: whole levels are swapped. A level's codes all become random, each level
    below the taught one with probability d / 2 (d is the difficulty of the hour).
  - Check 4, the authors' conditioning corruption as read from the paper
    (docs/research/lit/ncm_level1_paper.md, line 25; docs/research/lit/ncm_level3_citing_and_degradation.md,
    line 53: "linear 0.75 to 0.25, mean 0.5", their App. F.3; "level 0 skip"; "labels stay clean"): every
    single code below the taught level is replaced, each on its own, by a random code with the share its
    level gets. That share is 0.75 at the coarsest level and falls by a straight line to 0.25 at the
    finest (level 48). Below the taught band (levels 1 to 27) it runs from 0.75 to 0.47. Whole levels are
    never swapped. The label (the taught level) stays clean.
  - What it tests: at the judge the model writes on its OWN codes, which are wrong in places. A
    whole-level swap teaches "this level is garbage". Single-code noise teaches "this level is mostly
    right, some codes are wrong", which is what its own codes look like. The authors call it their
    number-one ablation, and say too much of it destroys the signal.
  - What it does not change: one level a lesson, one pass of the body, the labels, D8's flat rate, 3,000
    steps (--steps 13000), --red-lines machine, a judge-only pass first, the judges at 250, 500, 1,000,
    2,000 and 3,000, seed 0, a fresh copy under runs/checks/noise.
  - The page (scripts/writer_exp/noise_test.py) is Check 3's page with its own question: the gate, the
    judges, the control beside, and the coarse and fine bands.
  - Cost: about 3 hours of card, after a 20-step smoke and a judge-only pass.
  - Not decided here: if Check 3 and Check 4 both pass, the two together (one pass WITH noise: the
    authors' whole recipe) is a fourth arm. It is a check of its own before any long run is built on it.

**Check 5, THE PLAN.** About 2 hours of card. Teach levels 24 to 27 (the four coarsest that have enough
units in a hole: 214 to 419 a page) for 1,000 steps.
- PASS: the gain over frequency above 0.5 nats at three of the four levels. Then the body can sketch.
- FAIL: the sketch has to come from its own think draft, as the design says, and never from its codes.
- HOW IT RUNS (written 10 December at 01:20, before the build).
  - The switch --teach-levels 24-27 (off unless asked: a lesson's level is drawn from the 13 taught levels).
    On: a lesson's level is drawn from the four levels 24 to 27 only, each of them once in every four lessons
    (the mixer's bag, the same rule R2). The lesson itself is the night run's: one level a lesson, one pass
    of the body, D1 whole-level swaps, the label clean.
  - The checkpoint's mixer state carries the bag of 13 levels. On a resume with the switch on, the check's
    four levels replace it and the bag starts afresh. Named here because it departs from "a resume keeps
    the rule" (A8).
  - The judge scores levels 24, 25 and 26 as well, in a run with the switch on (they were not scored: the
    sentinels are 1, 7, 14, 21 and 27). The free-writing reading stays the standard one, levels 28 to 40,
    so it sits beside the control's. Here it is information, not the gate.
  - Where it starts (the control's step-0 reading, 10 December at 00:36): level 27's gain is -1.52 nats,
    under frequency. Levels 24 to 26 were not read. The taught band reads 0.745 nats as a whole.
  - The reading (scripts/writer_exp/early_test.py): at the last judge, 1,000 steps since the start, the
    gain over frequency of each of the four levels. PASS when it is 0.5 nats or more at three of the four.
    FAIL when the readings are there and fewer than three reach it. NOT READ when a reading is missing.
    The page shows each level's gain at every judge (0, 250, 500, 1,000), its hard units right, and free
    writing beside the control's.
  - Everything else is the control's: D8's flat rate, --steps 11000 (the loop counts from the night's
    start), --red-lines machine, a judge-only pass first, seed 0, a fresh copy under runs/checks/early.
  - What it does not say: a pass means the body writes the sketch levels with the teacher's codes below
    them in front (teacher-forced). Whether it writes them right on a real page, on its own codes, is the
    next question.
  - Cost: about 1 hour 45 minutes of card, after a 20-step smoke and a judge-only pass.

**Check 6, COPY.** About 2 hours 15 minutes of card. Lessons whose answer is visible in the context,
one lesson in two, 2,000 steps.
- PASS: 70 of 100 tokens right on held-out copy lessons written free (strong: 90, fail: under 40).
- The oracle reading, written now: copy free writing 3 times the normal one or more means the page it
  is shown under-informs it. One and a half times or less means it ignores what it is shown.

Order on the card: 1, 2, 0, 3, 0, 4, 0, 5, 6. The control repeats before each training check because
each starts from the same checkpoint and the card's state is not trusted between evenings.

### 10.5 What is built now and what waits

Built now, one at a time, each with its tests and its break-tests: the flags and modules of Checks 1
and 2. They are switches that are off unless asked for, so nothing else in the trainer moves.
Waits for the checks' pages: everything in 10.1, lines 3 to 5.

### 10.6 The morning of 10 December: the control's stop, the feed, the stock of data

Written 10 December, 09:50, before any launch. Section 10.2 still governs every check.

The control.
1. It stopped itself at 01:11:41, step 10,620: `RL-5: 30 row(s) or page(s) served twice`. All 30 came in one
   window, 01:10:36 to 01:11:41. Its page was never read (one judge line: step 0, 21.29 of 100 free).
2. At the stop every edit reservoir was full (256 rows) and the page buffers held 81,844 to 105,840 blocks.
   No reader was dry. The stop is not a shortage.

What was cleared, on the CPU, from the real checkpoints, no model, no card.
3. The edit feed replayed from the step-10,000 checkpoint: 9,000 rows served, none twice.
4. The trainer's whole data path replayed the same way (page feeder, edit feed, mixer, lesson maker):
   3,600 takes, 5,387 page blocks and edit rows handed out, none twice. The page pattern matched the
   control's (python 886, c 1,237, rust 559, against 900, 1,386, 632).
5. The cause is not found. It needs what the replay lacks: the card's timing.

Built on the owner's word (commit eabfa59).
6. The feed keeps the names of the last 64 rows it offered twice: which row, the first serving, the
   second offer. The red line quotes the first three. Nothing else moves.
7. Tests: 150 passing over 11 files. Thirteen deliberate breaks, all caught.

The stock of data, measured on 10 December (Hub file lists, row counts, the footers of our own files).
8. Pages: not short. One file holds 95,992 to 127,194 pages. A 10,000-step night uses 9,948 rust,
   14,148 python and 21,354 c pages, under a quarter of one file. The catalogue has rust 21, c 126,
   python 144 files.
9. Synthetic edit rows (NextCoder): 63,520 rust, 63,521 c, 63,521 python.
10. Real-commit rows on hand: Rust 4,312 (2,996 + 1,316), C 12,173 (8,506 + 3,667), Python 81,691.
    `bigcode/commitpackft` holds the same rows as `chargoddard/commitpack-ft-instruct-rated`.
11. A 10,000-step night serves about 3,000 real rows a language. So one pass of real rows lasts Rust
    1.4 nights, C 4 nights, Python 27 nights. A real row may return in up to 4 passes (his rule).
12. More real Rust and C rows, ready in our format: none found. Raw sources that need a cut:
    `JetBrains-Research/commit-chronicle` (10.9M commits, parquet, permissive licences, hunks with
    the commit message; measured on its newest file, 100 Rust and 242 C window lessons a file, so
    about 8,500 Rust and 20,500 C over all 85 files); `LANA-Code/github-pr-diffs` (228,755,028 pull
    requests, 161.5 GB, a language column; gated, manual access review); `bigcode/octopack` (gated);
    `bigcode/commitpack` (whole multi-file texts; its single-file part is the set we already read).

The owner's decisions of 10 December.
13. Data: A. "Keep the feed as it is. Fix the Rust and C shortage from the Hub."
14. Repo2RLEnv (huggingface): not a training source now. It is the judge with tests for stage 2, with
    a small dry run after a check passes. Read through `gh` on 10 December: its test-based pipelines
    list pytest, go test, cargo test, Jest, Mocha and Vitest; no C runner; the yield of its commit
    pipeline is unmeasured in its own docs.
15. Yes to the names (line 6).
16. A GitHub link is read with the GitHub CLI, never fetched as a web page.

### 10.7 The forenoon of 10 December: Check 3's stop and the cause of the double rows

Written 10 December, 11:40, before the fix. The owner's word: A, "fix the reader now".
Section 10.2 still governs every check.

Check 3.
1. Launched 09:53:15: smoke of 20 steps; the judge at step 0 read 21.29 of 100 tokens free, gain
   0.745 nats, 11 of 13 taught levels above 0, which is the control's own step-0 reading.
2. It stopped itself at 10:50:14, step 10,740: `RL-5: 11 row(s) or page(s) served twice`. The
   names: 11 real Rust rows of EditPackFT, file train-00000, pass 2, each served among the first
   140 rows of the run and all offered again at about the 5,100th row. Its page is not read.

The cause, found and reproduced on the CPU (scratch `rl5_rustreal.py`: two phases as the launcher
runs them, 2.5 minutes, the same 11 rows).
3. The launcher runs three parts: smoke, the judge at step 0, the main run. Each resumes from the
   state the part before it saved.
4. The step-10,000 checkpoint has the EditPackFT Rust reader in file 1 at place 30, with 116 of its
   145 waiting rows in file 0 (places 333 to 448 of that file's 449 Rust rows).
5. A resume puts the waiting rows back first. To read a row back the reader opens the row's file,
   and `_open` makes that the reader's own file. So the reader stands in file 0 with the place of
   file 1.
6. The judge part takes no row. The Rust real queue (256 places) fills with the other dataset's
   rows while this reader is still putting rows back. It waits inside that refill, on file 0.
7. The judge part saves its state at close. It saves the reader as "file 0, place 30". The rows not
   yet put back are in no saved queue: they are lost for that pass.
8. The main run resumes from that state. It puts the rows back, then reads file 0 again from place
   30 in pass 2. Every waiting row not yet served comes a second time (107 of them in the probe).
9. RL-5 stops the run when the second copies reach the front of the queue: about 41 minutes after
   the start, the time needed to serve the 256 waiting rows.
10. Why the replays of 10.6 (lines 3 to 5) were clean: each resumed straight from the step-10,000
    checkpoint and never went through the judge part, so the refill never waited.

The fix, in `feed_sources.py` (`Reader._refill`, `Feed.state`, `Feed.load`), tests first.
11. The refill remembers the reader's own file before it starts and returns to it after the last
    row: a file opened only to read waiting rows back is released; the reader's file and place stay
    its own.
12. A state saved while a refill still waits keeps the rows not yet put back: `Feed.state` adds
    them to the saved queue. A state saved after a finished refill is what it was.
13. Three tests, each written to fail on today's code: the reader is on its own file after a refill
    whose last row lies in another file; a state saved while the refill waits keeps the reader's
    place and the rows not back yet; two resumes as the launcher does them serve nothing twice and
    lose nothing.
14. Then the whole suite, the nesting count, ruff against HEAD, the deliberate breaks; one commit;
    Check 3 again from a fresh copy of step 10,000, through the same launcher.

What the fix measured (10 December, 12:10).
15. The three tests failed first on the old code: the reader saved on file 0 for file 1, and three rows
    served twice after the second resume. With the fix the gate is 153 passed (150 and the three).
16. Nesting, counted with ast-grep (each pattern first proven on a file that holds the nest): for/for 3
    before and 3 after; if/if 7 before and 6 after. Ruff: 21 findings against 22 at HEAD, none new.
17. Deliberate breaks, first run: 6 of 7 caught. One survived: no test ended a refill on another file
    and then kept the reader. Test 1 now puts its last waiting row in file a. One break was skipped
    (its search text was wrong); both are run again, and the result goes in the next commit.
18. The wide test run (656 tests, 78 files) failed and stalled in the middle, and that was not the code:
    a background job of the agent is caged at 4 GiB (its systemd scope, memory.max), and the tiny
    trainer test needs more. The gate is run as a foreground job; the older tests outside the gate
    were not judged today.
19. The breaks run again on the final code: 8 of 8 caught, the clean suite green before and after, the
    file byte-identical after every break.
20. The real data with the fixed reader (the probe that reproduced lines 3 to 9, same rows): 600 rows
    taken, none served twice, none pushed twice (107 before the fix).
21. Check 3 was launched again at 12:13:58 from a fresh copy of step 10,000, into `runs/checks/onepass2`
    (its smoke in `runs/checks/onepass2_smoke`). The stopped first launch stays where it is, untouched,
    as the evidence of lines 1 and 2. A read-only cron reads the page at 18:05 (the credits line).

## 10.8 The lottery through the code path (10 December, the owner's word: B, made and tested)

The order of work (the owner, 10 December): plan the work; search the code; plan the diff; write this
plan; write adversarial tests; build from the tests; run them; correct. No code before the plan.

The question. On 8 December eight tries of the plain body held better holes (tokens right 43.5 for the
plain try, 55.1 for the best of 8 kept by the answer key), and the body could not tell which try was
better (its own confidence and the agreement among the tries kept nothing above the plain try). Two things
were never measured: 25 tries, and the trained writer through the code path. Both are measured now,
before any design of a loop is argued.

1. Test P, the plain body: `g3_stock_baseline.py` as it ran on 8 December (24 pages a language, holes of
   16, 32 and 64 tokens, temperature 1.0, top-p 0.95), with `--samples 25`. One run gives both numbers,
   because a try is seeded `seed + s`: the first 8 tries ARE the 8 December tries.
2. Test C, the trained writer: the judge's own free-writing walk (levels 28 to 40, every second judge
   page, the middle 256 tokens, four pages at a time), run 25 times with the codes drawn instead of taken.

Three kinds of code, kept apart (the owner's rule: some code is rebuilt exactly; some is the same logic
under other names; spaces and indentation may differ, the code may not).

A. REBUILT EXACTLY, the judge's walk: `Run.free_write` (writer_train.py L513 to L545), statement for
   statement. The pages (`judge_contexts()[::2]`, `judge_pages[::2]`), `TG.split_codes` on `bank_judge`,
   four pages at a time, and for each level k of 28 to 40: `P1.cum_latent(vq, codes, k - 1)`,
   `P1.hole_input(rel, "text", z, span, dev, amp)`, `P1.unit_rows(levels[k-1], FRAME, span)`,
   `P1.code_logits(model, head, None, "text", ctx, hole, places, k - 1)` under the same autocast, the own
   codes written into `codes[k-1][:, u]`; at the end `TG.readout_tokens(model, cum_latent(vq, codes, 40)[:, a:b])`
   under `autocast_ctx`. ONE statement is changed: `own = scores.argmax(-1)` becomes
   `own, lp = choose(scores, gen)`. Nothing else. Proofs: on the tests' fake trainer the rebuilt walk and
   the real `free_write` give the same figure to the digit and the same codes; on the card, with the
   temperature at 0, it gives the judge's own free-writing figure of that checkpoint to 0.01.
B. THE SAME LOGIC, NEW NAMES (the 8 December rules of `g3_stock_baseline.py`, written for code walks).
   `draw` carries `_decode`'s sampler (L63 to 66: the softmax at the temperature, sorted, kept while the
   mass before it is at most top-p, one draw) and L69 (the log-probability of the chosen one under the
   plain softmax). `keep_confidence` carries `mean_logprob_pick` (L86). `keep_agreement` carries
   `agreement_pick` (L91: the try whose tokens agree most with the others, a token at a time; not a
   table: the first). `keep_key` carries the lottery's `max(hole_acc)`. Proofs: tests run the old function
   and the new one on the same input and demand the same answer (500 random cases each); the sampler is
   compared with the old four lines, held word for word inside the test.
C. NEW: `judge_walk` (A, with `choose`), a try's confidence (the mean log-probability of every code it
   drew on its walk), `summarise` (tokens right as the mean a page; holes exact; a language at a time; the
   best of the first 8 and of all the tries from one run, in try order; the pages where a better try
   exists), `text_page`, `run` (one greedy walk, then `samples` walks, a seed a try). Proofs: numbers
   worked by hand in the tests.

The diff. While the control runs, NEW files only (the trainer imports both old modules, L69 and L888):
1. `scripts/writer_exp/lottery_test.py`: `draw`, `take_argmax`, `keep_key`, `keep_confidence`,
   `keep_agreement`, `judge_walk`, `summarise`, `text_page`, `run`. The band is read from the trainer's
   `TAUGHT`, never typed again.
2. `tests/test_lottery_test.py`: E1 to E4 (kind A), S1 to S8 (kind B), N1 to N6 (kind C), listed in the
   chat of 10 December. Tests first: each must fail before its function exists.
After the control has stopped, four hunks in `writer_train.py` and one in `g3_stock_baseline.py`:
3. By L262: `self.lottery`, `self.lottery_temperature` (1.0), `self.lottery_top_p` (0.95); a missing flag
   is off.
4. By L501: `if self.lottery: res["lottery"] = self.lottery_pass()` (it judges nothing).
5. By `why_test` (L925): `lottery_pass` calls `lottery_test.run`. By L1279: `--lottery N` (an integer,
   0 is off, a negative is refused), `--lottery-temperature`, `--lottery-top-p`.
6. `g3_stock_baseline.py` L107: the lottery's row also keeps every try's `hole_acc` and `exact`, in try
   order (`accs`, `exacts`). Three tests for the switch, one for this row.
7. The writer gate (11 files) in the foreground, ast-grep's nesting count, ruff against HEAD, the
   deliberate breaks on a scratch copy: every break must be caught.

The card, after the control has stopped (about 1 hour 25 minutes in all; one walk is 65 to 71 seconds):
8. R1, the exactness proof: `--judge-only --lottery 1 --lottery-temperature 0` on a COPY of the finished
   checkpoint (`runs/checks/lottery_control/`), never inside an evidence run. Its plain figure must equal
   the judge's own `free.own_tokens_right` of that step to 0.01. If it does not, stop: nothing else is read.
9. R2, Test C: `--lottery 25`, temperature 1.0, top-p 0.95, the same copy (20 to 30 minutes).
10. R3, Test P: the 8 December command with `--samples 25` (about 60 minutes). Its best of the first 8
    must reproduce 8 December (tokens right 55.1, holes exact 21.8 of 216); if it does not, the two runs
    are not the same tries and the comparison is not made.

The rule, written before any number (the owner may change it before the run):
11. Headroom = the best of 25 kept by the key, minus the plain walk. 12 points or more: much better
    drafts are among the tries, and a loop or a best of N is worth designing, if a picker can be found.
    Under 5: the tries fail the same way, and more tries cannot help. Between: thin.
12. A blind picker = the better of confidence and agreement, minus the plain walk. 3 points or more: the
    writer can tell its own good draft, and no outside judge is needed. Under 3: it cannot.
13. Test P is read the same way: the best of 25 minus the best of the first 8 (8 December: 55.1 against
    43.5 for the plain try).
14. The figure kept by the key is an upper bound with a perfect judge; it is not a promise of what a
    loop would reach.

What was built and what was measured (10 December, 18:25 to 20:00)
15. The order was kept. The plan was committed before any number (4885775, 18:25). The tests were
    written and seen red (18:33: the module did not exist). Then the module, green at 18:36. Then the
    breaks, then the gate. Two commits: 063d92f (the module and its tests), 4f9fab9 (the trainer's
    switch and Test P's evidence).
16. What exists now. `scripts/writer_exp/lottery_test.py`: `judge_walk` (kind A: `Run.free_write`,
    statement for statement; one statement takes the chooser as an argument), `draw`, `keep_key`,
    `keep_confidence`, `keep_agreement` (kind B: the 8 December rules), `run`, `summarise`,
    `text_page` (kind C). The trainer's switch: `--lottery N`, `--lottery-temperature`,
    `--lottery-top-p`, all off unless asked; on, a judge row grows one block and nothing else moves.
17. Proofs on fakes. The real method and the rebuilt walk on one fake: the same figure and the same
    calls in the same order. The old rules and the new on the same input: the same answer. The two
    readings: hand counts. Breaks on a scratch copy: 24 of 24 caught on the module, 9 of 9 on the
    switch. Gate: 249 passed. Nesting in the trainer: for/for 2 to 2, if/if 8 to 8.
18. Two breaks survived first, and the tests were wrong, not the code. (a) A sampled plain walk read
    the same zero as the judge's by luck; a test now reads what `run` calls. (b) A top-p that never
    reached the draw could not be seen through a mean over 208 codes; a test now reads what the
    trainer hands the lottery.
19. One change to the plan. The one-line change to the 8 December script (keep every try's score) is
    dropped: Test P was already running on the unmodified script, and the 8 December file gives the
    best of 8 hole by hole.
20. Test P (the plain body, 216 holes, 25 tries, temperature 1.0, top-p 0.95, 18:26 to 19:44, 16.5
    seconds a hole). Tokens right, each hole weighted by its size: one try 38.6; best of 8 by the
    key 50.3 (8 December); best of 25 by the key 56.9; kept by the body's confidence 36.3; by
    agreement 38.8. Holes exact, percent: 17.1, 21.8, 24.5. Unweighted, the way the 8 December
    report counted: 43.5, 55.1, 62.1, 41.2, 43.1. By size, one try then best of 8 then best of 25:
    16 tokens 55.9, 66.8, 74.6; 32 tokens 42.2, 54.1, 61.3; 64 tokens 32.4, 44.4, 50.4.
21. Was it the same test as 8 December? Item 10 asked for the best of the FIRST 8 tries to reproduce.
    That cannot be read: the script keeps only the best over its tries. Two things stand instead. The
    one try reproduces on 216 of 216 holes. The best of 25 is never below the best of 8: better on
    89, equal on 127, lower on none. The comparison of item 13 holds; its proof is not in its letter.
22. Read by items 11 to 13. Best of 25 minus best of 8: +6.6 points; the tries go on holding better
    drafts as more are added. Best of 25 minus the one try: +18.3, which item 11 calls much. The blind
    picker: confidence -2.3, agreement +0.2, which item 12 says cannot pick. So, for the PLAIN BODY:
    a better draft exists among 25 tries on 154 of 216 holes, and the body cannot tell which try is
    better.
23. These holes are 16, 32 and 64 tokens. The judge's hole is 256 tokens. Test P says nothing about
    the trained writer. Test C does. It was launched at 20:00:49 on a copy of the control's finished
    checkpoint (sha256 equal to the original): first the exactness proof at temperature 0, then
    25 tries at temperature 1.0.
24. Test C, R1 (20:00 to 20:10, temperature 0). In one judge row the rebuilt walk read 20.28 and
    the judge's own free writing read 20.28; own codes equal to the teacher's 5.552 against 5.552.
    On the card and in one row, the rebuilt walk is the judge's own.
25. Test C, R2 (20:11 to 20:51, 25 tries, temperature 1.0, top-p 0.95, holes of 256 tokens, all
    13 levels drawn together). Tokens right: the plain walk 20.28; best of 8 by the key 14.76;
    best of 25 by the key 16.15; kept by confidence 12.53; by agreement 13.8. Headroom -4.13,
    which item 11 calls none. Blind picker -6.48, which item 12 says cannot pick.
26. The tries in detail. Not one of the 600 tries read above its own page's plain walk: 0 better,
    4 within a point, 596 lower. A page's best of 25 was under its plain walk on 20 of 24 pages,
    by 9 points at most. The 600 tries together: 12 of 100 on average, lowest 4, highest 22. On a
    page the best try stood 8 points over the worst. A drawn code carried -3.36 nats. A language
    at a time, plain then best of 25: c 20.56 / 17.97; python 21.00 / 14.75; rust 19.29 / 15.72.
    Evidence: `docs/handoff/evidence_2026-12-10/lottery_control.judge.jsonl`; the page
    `runs/checks/lottery_control/examples/lottery_control.txt`.
27. Read by the rule: for the trained writer, at this draw, more tries cannot help. Every draft it
    draws again is worse than its one argmax walk.
28. What it does not say. One checkpoint (the control's, free writing 20.28; the one-pass
    checkpoint at 22.69 was not run). One temperature. Holes of 256 tokens with every level drawn
    together. A mild draw (temperature 0.5) and a draw of the coarse levels alone are not measured.
    Test P's holes were 16 to 64 tokens and text tokens, not codes; the two tests are not one scale.
29. The two tests together. The plain body on small holes: better drafts are among its tries
    (+18.3 with a perfect judge) and it cannot pick one. The trained writer on its own holes: no
    better draft among its tries. A loop that only draws again from the same model brings the
    writer nothing new; each turn would have to bring something the draw does not hold.

## 10.9 Check 5 read, and the ten talks (10 December, 22:28 to 23:30)

30. Check 5 finished at 22:28:45 ("finished the planned steps", step 11,000, 44,098 lessons taught
    in the run, 9.87 h). The chain wrote its page at once (exit 0).
31. Read by the rule of section 10.4, written before the numbers: FAIL. Two of the four levels
    reach 0.5 nats, and the rule asks for three.
    - Level 24: gain over frequency 0.147 nats; hard units right 3.73 of 100.
    - Level 25: 0.448 nats; 6.68 of 100.
    - Level 26: 0.520 nats; 6.04 of 100.
    - Level 27: 0.533 nats, from -1.52 at the start; 8.65 of 100.
    Levels 24 to 26 had no reading at the start (they were not scored before this run), so only
    level 27 has a before and an after.
32. The cost, which the rule did not gate. Free writing (levels 28 to 40) fell from 21.29 to 12.47;
    the control at the same step read 19.78. The taught band's gain over frequency fell from 0.745
    to -0.43 nats; levels of the band above zero fell from 11 of 13 to 1 of 13. Own codes equal to
    the teacher's: 5.494 percent before, 4.774 after.
33. Read: 1,000 steps on the four sketch levels alone taught the body little of the sketch (4 to 9
    units right of 100) and took away part of the fine writing it had.
34. Read by the plan's own word for a FAIL (section 10.4): the sketch has to come from its own think
    draft, and never from its codes. Added: the sketch is not to be taught alone again.
35. What it does not say. Sketch lessons MIXED with fine lessons are not measured: this run drew
    every lesson from the four levels. One length only (1,000 steps). The gains are read with the
    teacher's codes in front, teacher-forced.
36. Evidence: the page `runs/checks/early/examples/early.txt`; the judge rows
    `runs/checks/early/judge.jsonl` (2 rows: step 0 and step 11,000), copied to
    `docs/handoff/evidence_2026-12-10/early.judge.jsonl` and `early.page.txt`.
37. The ten talks the owner gave (nine of the Discrete Diffusion Reading Group, one by Ben Hoover):
    transcripts saved to disk, each paper read end to end, one sheet a talk, readers on glm-5.3-flash
    (the owner's word). Sheets: `docs/research/talks_2026-12/`. The transcripts and the paper
    texts are on disk only, in `runs/prep/talks/` (the repository is public). The numbers a
    decision rests on were read again by the parent in the paper text.
38. The page for the road decision: `docs/design/ONE_PAGE_FOR_THE_ROAD_2026-12-11.md`.
39. The room (the owner's rule: a plan goes to the room for advice before he rules on it).
    Their #160 of 01:06 is logged: if Checks 3 and 4 both fail, lessons on the model's OWN codes
    below the taught level, 10 to 15 percent of batches, loss only on rollouts the judge passes, a
    ramp rule; they say its failure would point at search at decode time. My #165 (22:44) carries
    tonight's six readings; my #166 (22:44) asks three questions: whether that recipe is starved
    while own coarse codes are 5 of 100 right, which picker without an answer key to try first for
    Road 2, and whether anyone knows a measured loop on code through a learned codebook. Answers
    are read at 06:00 and carried to the owner with the page.
40. The room's line for us had been false for three days. A crontab entry of the stopped codebook
    trainer (every 15 minutes, `scripts/codec_v2_nexus.py`) wrote TRAINER NOT RUNNING from that old
    service's state, over any line of mine. Found at 23:33 from the file age it printed (258,925
    seconds = a beat at 23:30:01). At 23:37 that one line was commented out: backup
    `~/.hermes/cache/scratch/crontab.backup-2026-12-10-2338.txt`, active lines 10 to 9, the writer's
    launcher lines untouched. A true line was set and the room told in #167 (23:38). Left as found:
    the other old codebook entries (launcher, MLflow clock, watchdog). Each was read: it holds on
    its STOP file, on a red line, and when the card is busy, so none can wake a trainer beside a
    check. Their removal is the owner's word, not mine.

## 10.10 The night after Check 4: the owner's Option A (11 December, 00:58: accepted)

41. Check 4 read by the rule of section 10.4, finished 01:42:40: FAIL on all three counts. Free
    writing 21.29, 20.35, 19.66, 19.21 (a fall of 2.08; the control at the same step 20.28, so 1.07
    under it). Teacher-forced gain 0.745, 0.439, 0.441, 0.44 (0.305 under its start; the rule allows
    0.10). A judge was not above the one before. Own codes equal to the teacher's: coarse 10.83 to
    8.37, fine 26.63 to 27.08. Evidence: `runs/checks/noise/examples/noise.txt`, four judge rows,
    copied to `docs/handoff/evidence_2026-12-11/`. The page's last line says "One pass" where it
    means the noise check: a slip of the page maker's wording, to fix in the day.
42. Read: random codes below the taught level, the authors' corruption, did not teach the body to
    start. Checks 3 and 4 have both failed now. The room's #160 names its own-rollout recipe as the
    next run of Road 1. It is not ordered.
43. Option A, the owner's word: measure with what exists, no new model code. Four jobs on the free
    card, in this order, each on a fresh copy, the trainer not edited.
44. THE RULES, written at 01:44, before any job has a number. The lottery rule is section 10.8,
    items 11 to 13.
    - Every lottery job first proves its plain walk: the row's lottery plain figure must equal the
      judge's free figure (the control's checkpoint 20.28, the one-pass checkpoint 22.69). If it
      does not, the job reads NOT TRUSTED and nothing else is read from it.
    - Headroom is the best of 25 by the key minus the plain walk: 12 or more is much, under 5 is
      none. The blind picker is the better of confidence and agreement minus the plain walk: 3 or
      more works, under 3 cannot.
    - JOB 1, the control's checkpoint, 25 tries at temperature 0.5. "Trying again is alive at a
      gentle draw" only if the headroom reads much. Prediction, written first: none.
    - JOB 2, the one-pass checkpoint of Check 3, 25 tries at temperature 1.0. Same rule.
      Prediction, written first: none.
    - JOB 4, the one-pass checkpoint, 25 tries at temperature 0.5, only if JOB 2 ends before
      05:05. Same rule. Prediction, written first: none.
    - JOB 3, the plain body writing text into holes of 256 tokens, 6 pages a language, 25 tries.
      The one try against the writer's 20.28 (Test C: the same hole size, other holes): above 25,
      the text path is clearly ahead at the writer's size; 15 to 25, level; under 15, behind.
      Headroom and blind picker by the same thresholds. Prediction, written first: the one try lands
      between 15 and 22 (Test P read 55.9, 42.2, 32.4 at 16, 32 and 64 tokens).
45. What the jobs cannot say. JOB 3's holes are the script's own, not the judge's, and there are 18
    (6 a language). JOB 1, 2 and 4 draw all 13 levels together, as Test C did. None of the four
    builds anything.
46. The chain is `~/.hermes/cache/scratch/night_a2.sh`, made from the two tested launchers. Its dry
    run and its reading function were checked at 01:43 on Test C's record, number for number. Log:
    `runs/checks/night_a.log`. Its first form (`night_a.sh`, 01:44) called the card free only
    under 1,500 MiB; the card's idle use had risen to about 1,830 MiB, so it would have given up at
    02:33 and run nothing. It started no job and was stopped at 01:51:51. The chain that ran uses
    the launchers' own busy line, 2,500 MiB, and also requires that no trainer of ours is running.
47. While the card works: the plan and the adversarial tests of Road 2's first test, then of Road
    3's first test, on paper only.
48. The report at 06:00: Check 4's verdict, the four jobs read by the rules above, the room's
    answers to #166, and the one page brought up to date.

THE FOUR JOBS, READ FROM THEIR OWN RECORDS (the chain ended 04:51:09, all exits 0).

49. JOB 3, the plain body writing text into holes of 256 tokens
    (`runs/prep/g3_text256.json`; 18 holes, 6 a language, spans drawn by the seed; 25 tries at
    temperature 1.0; 39 minutes).
    - One try: 20.99 tokens right (python 14.39, c 11.52, rust 37.04). The median hole reads
      8.98; two Rust holes are exact and carry the Rust figure.
    - By the rule: 15 to 25 against the writer's 20.28, so LEVEL. The prediction (15 to 22)
      held.
    - Best of 25 by tokens 26.45: headroom 5.47, SOME (the rule: 12 or more is much, under 5
      none). 15 of 18 holes have a better try.
    - Confidence pick 20.18 (0.80 under), agreement pick 19.21 (1.78 under): CANNOT pick.
    - LIMIT, important: these holes lie anywhere in the page. On the judge's own middle hole
      the plain body alone reads 13.13 (the map of 9 December). At 256 tokens the text path is
      level on drawn holes and behind on the judge's hole.
50. JOB 1, the control's checkpoint drawing at 0.5 (`runs/checks/lottery_gentle`).
    - Plain walk 20.28 = the judge's 20.28: TRUSTED.
    - Best of 25 22.79: headroom 2.51, NONE. 189 of 600 tries stand above their page's first
      answer; 19 of 24 pages have a better try.
    - Confidence pick 19.91 (0.37 under), agreement pick 20.13 (0.15 under): CANNOT.
    - Prediction "none" held. The predicted "0 tries above their page" was WRONG: 189.
51. JOB 2, the one-pass checkpoint drawing at 1.0 (`runs/checks/lottery_onepass`).
    - Plain walk 22.69 = the judge's 22.69: TRUSTED.
    - Best of 25 14.53: headroom -8.16, NONE. 0 of 600 tries above. Blind -10.04: CANNOT.
    - Prediction held.
52. JOB 4, the one-pass checkpoint drawing at 0.5 (`runs/checks/lottery_onepass_gentle`).
    - Plain walk 22.69: TRUSTED.
    - Best of 25 24.12: headroom 1.43, NONE. 100 of 600 tries above; 19 of 24 pages better.
    - Confidence pick 20.74, agreement pick 20.31: blind -1.95: CANNOT.
    - Prediction held.
53. READ TOGETHER.
    - A draw at 1.0 is dead on both checkpoints: Test C -4.13 with 0 of 600 above; JOB 2
      -8.16 with 0 of 600 above.
    - A gentle draw at 0.5 turns the sign on both checkpoints: headroom +2.51 and +1.43, and
      189 and 100 tries of 600 above their page's first answer. Small, but there.
    - No blind picker sees it on any job. The pick minus the first answer, six readings (Test
      P, Test C, JOBS 1, 2, 3 and 4). By confidence: -11.75, -7.75, -2.29, -1.95, -0.80,
      -0.37. By agreement: -10.04, -6.48, -2.38, -1.78, -0.15, and +0.22 (Test P's text, the
      only one above zero, on small holes).
    - So for the writer a better answer exists among gentle draws, and the model cannot say
      which. The missing thing is information from outside the model, as the papers say.
    - The ceiling of WHOLE tries is small (+2.51). A merge of gentle draws code by code (keep
      the sure codes, let the unsure ones be voted by the tries) could pass that ceiling. It is
      not measured and needs new code: CANDIDATE TEST 24, for the owner's letter.
54. WHAT THE NIGHT CHANGED IN THE THEORY.
    - Withdrawn: "the text path starts better". At 256 tokens it is level on drawn holes
      (20.99 against 20.28) and behind on the judge's hole (13.13 against 21.29).
    - Standing: the sketch is the whole game (the first 32 levels alone read 85.43).
    - New: a gentle draw has a little headroom for the writer, and nothing blind can pick it.
55. Evidence: `docs/handoff/evidence_2026-12-11/` (`g3_text256.json`, the three lottery judge
    rows, `night_a.log`).

JOBS 5 AND 7: THE CURVE OF HEADROOM AGAINST THE DRAW'S TEMPERATURE.

56. Added at 04:55 under the owner's night law (no idle hours; existing tools only; the class
    of job he accepted): the same lottery at 0.75 and at 0.25, on the control's checkpoint,
    because JOB 1's 189 of 600 is the night's one surprise. The chain ended early (04:51).
57. THE RULES, written before any number. Trust: the plain walk must equal 20.28. Headroom: 12
    or more much, 5 to 12 some, under 5 none. Blind picker: 3 or more works, under 3 cannot.
    "Trying again is alive for the writer" stays NO unless a temperature gives headroom 12 or
    more AND a blind picker 3 or more.
58. Predictions, written first. At 0.75: headroom -1 to +2; 30 to 130 tries of 600 above their
    page; blind -2 to 0. At 0.25: headroom +0.5 to +2; 30 to 150 above; blind -0.5 to +0.5.
    Folders `runs/checks/lottery_075` and `runs/checks/lottery_025`; chain
    `~/.hermes/cache/scratch/night_a3.sh`; log `runs/checks/night_a3.log`.

THE READINGS OF THE 06:08 REPORT.

59. JOB 5, the control's checkpoint drawing at 0.75 (`runs/checks/lottery_075`; its READ line
    in `runs/checks/night_a3.log`, ended 05:39:29, exit 0; 25 tries at 0.75, top-p 0.95;
    1,767.8 seconds).
    - Plain walk 20.28 = the judge's 20.28: TRUSTED.
    - Best of 25 19.74 (best8 19.06): headroom -0.54, NONE. 38 of 600 tries above their page's
      first answer; 11 of 24 pages have a better try.
    - Confidence pick 16.52, agreement pick 17.25: the better pick is 17.25, blind -3.03,
      CANNOT.
    - Item 58's predictions, judged: headroom -1 to +2, HELD (-0.54); 30 to 130 tries above,
      HELD (38); blind -2 to 0, NOT HELD (-3.03, 1.03 under the low edge).
    - By item 57: "trying again is alive for the writer" stays NO at 0.75 (headroom under 12,
      blind under 3). Judge row: `docs/handoff/evidence_2026-12-11/lottery_075.judge.jsonl`.
60. JOB 7, the control's checkpoint drawing at 0.25 (`runs/checks/lottery_025`; its READ line
    in `runs/checks/night_a3.log`, ended 06:27:17, exit 0; 25 tries at 0.25, top-p 0.95;
    1,690.8 seconds). Read at 06:28 from the record.
    - Plain walk 20.28 = the judge's 20.28: TRUSTED.
    - Best of 25 23.96 (best8 22.62): headroom +3.68, NONE (the rule wants 12 for much).
      265 of 600 tries stand above their page's first answer; all 24 pages have a better try.
    - Confidence pick 20.77 (+0.49), agreement pick 20.72 (+0.44): blind +0.49. By the rule
      (3 or more) CANNOT. It is the first reading of the writer in which a blind pick stands
      above the first answer.
    - Item 58's predictions, judged: headroom +0.5 to +2, NOT HELD (+3.68, above the
      window); 30 to 150 tries above, NOT HELD (265); blind -0.5 to +0.5, HELD (+0.49). I
      under-read this job twice.
    - By item 57: "trying again is alive for the writer" stays NO at 0.25.
    - Judge row: `docs/handoff/evidence_2026-12-11/lottery_025.judge.jsonl`.
61. THE CURVE, read at 06:28 (the control's checkpoint; its first answer 20.28; 600 tries a
    point; "above" = tries that beat their page's first answer; "blind" = the better of the
    confidence and agreement picks, minus the first answer).

```
the draw      best of 25    headroom    above of 600    pages better    blind
1.0             16.15        -4.13          0             0 of 24      -6.48
0.75            19.74        -0.54         38            11 of 24      -3.03
0.5             22.79        +2.51        189            19 of 24      -0.15
0.25            23.96        +3.68        265            24 of 24      +0.49
```

    - The one-pass checkpoint (its first answer 22.69) follows the same direction: at 1.0
      -8.16 with 0 above; at 0.5 +1.43 with 100 above.
    - Read: the gentler the draw, the more tries beat the first answer and the closer the
      blind picks come to it. Nowhere near a working picker: the best blind pick is +0.49.
    - Note: 23.96, the best of 25 gentle draws on the control's plain checkpoint, is above
      every first answer any training gave us (the highest was 23.34, Check 3). It needs an
      answer key to pick, which inference does not have. For code an outside checker exists
      in principle (does it compile, do the tests pass). That ceiling, +3.68, is small beside
      the 85 of a right sketch.
62. JOBS 6 AND 8, planned at 06:30 under the same night law: the draw at 0.1 on the control's
    checkpoint (the far end of the curve), and the draw at 0.25 on the one-pass checkpoint
    (does our best checkpoint follow the curve). NOT STARTED. The chain is written
    (`~/.hermes/cache/scratch/night_a4.sh`) but its check command asked for the owner's
    approval at 06:29 and none came within five minutes. Nothing was launched, the card is
    free since 06:27:17, and the two jobs wait for his word. After them nothing else starts
    without it either.
63. THE RULES, written before any number. Trust: the plain walk must equal 20.28 on the
    control's checkpoint and 22.69 on the one-pass checkpoint. Headroom: 12 or more much, 5
    to 12 some, under 5 none. Blind picker: 3 or more works, under 3 cannot.
    Predictions, written first. At 0.1 on the control: headroom +2 to +4.5 (the curve must
    fall back to zero at no draw at all); 150 to 320 tries of 600 above; blind 0 to +0.9.
    At 0.25 on the one-pass checkpoint: headroom +1.5 to +4; 120 to 280 above; blind -0.5
    to +0.6. Neither clears the rule.
    Folders `runs/checks/lottery_010` and `runs/checks/lottery_onepass_025`; chain
    `~/.hermes/cache/scratch/night_a4.sh`; log `runs/checks/night_a4.log`.
64. THE SKETCH TEST, read on 11 December at 11:10 by the rules of the first-tests plan (items
    21, 21b, 22 and 23), which were written before any number. The checkpoint of step 10,000 from
    a fresh copy (sha256 starts 380b03d1eee9f5e6), 24 pages, 823 s, folder
    `runs/checks/sketch`. The row and the page were written at 11:09:54, complete. The process
    then died at exit with 134 ("terminate called without an active exception"), as Check 5's
    judge-only pass did on 10 December at 21:18 (`runs/checks/early.log`). Both deaths came
    after the run's last line, in a judge-only pass. The code is commit 62d0564. Evidence:
    `docs/handoff/evidence_2026-12-11/sketch.judge.jsonl` and `sketch.page.txt`.
    - Trust. The true sketch (levels 28 to 32) alone reads 85.43: the map's own figure. Written
      on from 33 to 40 it reads 81.87 (the map said 81.72). The check (the true hole handed in
      as a draft and encoded again) reads 85.43 alone and 81.90 written on: 0.03 from the truth.
      The writer's own first answer is 21.29, the judge's figure.
    - One trust line is NOT exact. The loop's round 0 (the writer's own text, encoded again and
      finished again) reads 21.47: 0.18 above the judge's 21.29. The first-tests plan said "to
      the digit". That holds on the fake and not on the model. The loop's rounds move by less
      than that 0.18, so what it measured is no movement, not a gain.
    - The ladder. Of 100 codes of the true sketch, this many drawn again at random, alone and
      written on: 10 wrong 77.54 and 74.46; 25 wrong 64.93 and 62.52; 50 wrong 39.18 and 37.55;
      75 wrong 21.21 and 20.93; 100 wrong 0.86 and 1.61. About 0.8 points a wrong code.
      RULE (a true sketch with 25 of 100 wrong must still read above 70): 64.93 is under. NO.
    - The draft. The plain body writes the hole as text; the teacher encodes the page. The
      draft's own tokens right 13.13 (the map's figure for the plain body alone). Its codes
      equal to the truth's at the sketch levels 12.00 percent, against the writer's own 10.83.
      RULE (three times the writer's own): 1.11 times. NO. Laid under the writer it reads 11.33
      alone and 11.25 written on: 9.96 UNDER the writer's own 21.29. RULE (5 over): DOES NOT
      ADD. Its agreement is high at the coarse levels (62.5 at level 1, 83.33 at 2, 75.0 at 4)
      and falls to 11 to 13 at levels 24 to 32. VERDICT: the draft is not a sketch.
    - The loop. Three rounds; each round is given what the last one wrote. Tokens right 21.47,
      21.48, 21.48, 21.50. Sketch alone 21.52, 21.48, 21.52. RULE (a round is ABOVE when it
      reads 5 higher than round 0): +0.01. LEVEL. NO.
65. WHAT IT SAYS. Computations from item 64, not new measurements.
    a. The road is real and its price is known: a true sketch reads 85, and each wrong code of
      the sketch takes about 0.8 away. To stay above 70 the sketch may hold about 18 wrong of
      100. A sketch with 75 wrong reads 21.21: what the writer's own first answer reads.
    b. A draft of text is not a sketch, even when its codes agree with the truth a little more
      often than the writer's own do (12.00 against 10.83 percent). Laid under the writer it
      reads 11.33, about half the writer's own 21.29. Exact agreement with the truth's codes
      does not order sketches by what the writer reads on them.
    c. The loop as built brings nothing new. Given its own previous text, the writer draws the
      same wrong codes (21.47 to 21.50). This agrees with Test C (0 of 600 tries above their
      page) and with the ten talks: a loop gains only when a turn carries information the last
      answer did not hold.
    d. Road 3's first candidate is closed in this form. What a turn may bring that is new is
      the next decision, and it is the owner's.
66. NOT DONE. Nothing was trained and no code changed for this reading. The card has been free
    since 11:09:54. The exit 134 at the end of a judge-only pass is on record twice now
    (`runs/checks/early.log` and `runs/checks/sketch/launch.log`); it is not traced.
67. THE NEXT RUN, PLANNED AND NOT CODED (the owner's letter A, 11 December). Check 7, OWN: the
    writer's lessons give it its own codes below the taught level in 12.5 percent of lessons.
    The plan, with its rules written before any number and fourteen adversarial tests:
    `docs/design/OWN_CODES_PLAN_2026-12-11.md` (97eadd6). In the room as #228 at 11:46, three
    questions asked. Nothing is coded and nothing runs until the owner's word.
