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
    the head (860,208 parameters for 13 levels of 4,096 codes), the hole's input, the loss. A new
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
- "Change the head first." For: 860,208 parameters is small, and Kolkata's are 75 to 180 times larger.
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
