# FIRST TESTS OF ROAD 2 AND ROAD 3: THE PLAN ON PAPER

Night of 11 December 2026. Status: PAPER ONLY. Nothing in this file is built. The owner's
Option A forbids new model code tonight. This plan waits for the owner's letter (one page, item
24). Then: plan, tests, build, in that order.

Every number below says where it comes from. A number with no source is a prediction and is
marked so. "Level k" is the judge's own numbering (writer_train.py, line 533): the writer writes
levels 28 to 40, and the codes of level k are the tensor `codes[k - 1]` (419, 524, 655, 819
codes, then 1024 a level). The hole is the page's middle 256 tokens, 384 to 640.

## 1. What is already measured (all from our own records)

```
WHAT STANDS IN THE HOLE'S SKETCH (levels 28 to 32)    SKETCH ALONE   WRITER FINISHES
                                                      reads          (it writes 33 to 40)
the teacher's true codes                               85.43          81.72
the writer's own codes                                 not read       21.29
a text draft of the plain body, encoded                NOT MEASURED   NOT MEASURED
a true sketch with a share of its codes made wrong     NOT MEASURED   NOT MEASURED
```

1. A TRUE sketch alone reads 85.43: the readout turns the teacher's codes through level 32
   into text with no writing by the writer. (`docs/research/MAP_CHECK_2026-12-09.md`, table,
   column "the hole reads: teacher", row 32.)
2. On top of a true sketch the writer's own fine levels read 81.72. Its finishing takes 3.71
   points away. (Same table, column "its own, from this level", row 33.)
3. Writing the whole band itself, the writer reads 21.29. Level by level its own codes make
   the reading worse: 29.12 after level 28, then 26.87, 25.68, 25.07, 22.28, and 21.29 at the
   end. (Same table, column "its own, from 28".)
4. What one level costs when it carries the writer's codes instead of the teacher's: 7.96,
   8.71, 9.73, 8.66 for levels 28 to 31, and 25.37 for level 32. Levels 33 to 40 cost 5.67 or
   less each. (Same table, column "alone costs".)
5. The writer's own codes equal the teacher's on 10.83, 13.26, 8.89, 7.46 and 13.69 of 100 at
   levels 28 to 32 in a free walk. (The control's judge row, step 10,000.)
6. On the judge's own 256-token holes the PLAIN BODY ALONE, writing text greedily, reads 13.13
   (python 3.81, c 30.66, rust 4.93). The same body through codes reads 21.29. (Same record,
   lines 64 and 103 to 107.) So at the writer's hole size a text draft is BEHIND, not ahead.
   It was ahead only in holes of 64 tokens or less (Test P: 38.6).
7. Read: the sketch is the whole game. Levels 28 to 32 decide; the finishing adds nothing over
   a right sketch. Every road is therefore one question: WHERE DOES A BETTER SKETCH COME FROM,
   AND HOW RIGHT MUST IT BE?

```
TEST 21   a text draft of the plain body --> encoded --> a sketch. How right is it?
TEST 21b  a true sketch with 10, 25, 50, 75 of 100 codes made wrong. How right must it be?
TEST 23   the writer's own text, encoded again --> a sketch. Does a second round gain?
TEST 22   many drafts, no answer key. Can anything pick a better one?
```

## 2. Test 21: the sketch that comes from a text draft

THE QUESTION. Does one text draft of the plain body, turned into codes by the frozen encoder,
give a better sketch than the writer writes for itself?

THE PROCEDURE, one page (the judge's 24 pages, its hole).
8. Draft. The raw body writes the hole's text once, greedy, with the page's true context. This
   is the map's own bar (`Run.fill_raw`, writer_train.py line 888).
9. Encode. The frozen encoder reads the page with the draft in the hole and gives codes at
   every level (`TG.teacher_codes`, targets.py line 23). Call them D. The teacher's codes of the
   true page are T.
10. AGREEMENT. At the hole's units of levels 28 to 32: of 100 codes of D, how many equal T.
    Placed beside the writer's own agreement (item 5).
11. THE SKETCH ALONE. Take T. At the hole's units of levels 1 to 32 put D's codes. Read the
    hole through level 32 with the readout, and count tokens right. Nothing is written by the
    writer. Call it S(D). The same with T everywhere is 85.43 (item 1).
12. THE FINISH. The same codes, then the writer writes levels 33 to 40 itself, exactly as
    Check 1's map does (`map_cascade`, writer_train.py line 604, with j = 33). Call it F(D).
    The same with T everywhere is 81.72.
13. A second placing, for understanding only: D at levels 28 to 32, the teacher's below 28. It
    lets true coarse structure of the hole leak in, so it is not used for the rule.
14. Written down for each page: the draft's tokens right, its agreement, S(D), F(D). So we learn
    whether pages with a better sketch read better.

```
true context | draft text      --> encoder --> D (codes of levels 1 to 48)
                                        put D's codes at the hole's units, levels 1 to 32
        readout through level 32  ................... S(D), the sketch alone
        writer writes 33 to 40, readout  ............. F(D), the finish
```

THE RULE, WRITTEN BEFORE ANY NUMBER.
15. Road 2's premise holds only if BOTH: the draft's agreement at levels 28 to 32 is at least
    three times the writer's own at the same levels, AND S(D) is at least 5 tokens right above
    the writer's own free writing (21.29 on the control's first checkpoint).
16. If the agreement is higher but S(D) is not: a text draft carries a shape, but too weakly.
    Then Road 2 needs many drafts and a picker (Test 22), or a different sketch maker.
17. If the agreement is not higher: a text draft is no better a sketch than the writer's own
    codes, and Road 2's first step fails at this hole size.
18. S(D) is the primary number. F(D) is read only beside it, because item 2 says the finish
    costs points over a right sketch.

MY PREDICTION, WRITTEN FIRST.
19. Agreement at levels 28 to 32: 15 to 30 of 100 (the writer's own: about 11).
20. S(D): 15 to 25. F(D): 2 under S(D) or level with it. The agreement may clear the rule; I
    expect S(D) to fail it.

WHAT IT CANNOT SAY.
21. One draft a page, greedy. Other drafts of the same hole may sketch better.
22. The encoder is the frozen teacher. A different encoder would change the agreement.
23. Three languages, one hole size, 24 pages.

## 3. Test 21b: the ladder, or how right must a sketch be

THE QUESTION. The 85.43 was measured with a PERFECT sketch. How much survives when a share of
its codes is wrong?

THE PROCEDURE.
24. Take T. At the hole's units of levels 28 to 32, replace X of 100 codes, drawn at random
    with a fixed seed, by a code drawn uniformly from the codebook. X is 0, 10, 25, 50, 75, 100.
    Levels below 28 stay the teacher's, as in the oracle. The draw follows the rule of the
    map's `MT.corrupt` (map_test.py line 52), restricted to the hole's units.
25. For each X: the sketch alone reads, and the writer finishes. Both numbers.
26. A second ladder, only if Test 21 ran: at the places Test 21 would damage, put the DRAFT's
    codes instead of a random draw (a code from a wrong text).

```
reads
 85 |o
    |   o            o  = the true sketch, a share made wrong
    |      o
    |         o
 13 |____________o___   13 = the plain body alone, for scale
    0   10  25  50  75  100   of 100 sketch codes made wrong
```

THE RULE, WRITTEN BEFORE ANY NUMBER.
27. The readout needs a NEARLY PERFECT sketch if it takes X = 10 (90 of 100 right) to stand 5
    or more above the writer's own free writing.
28. The readout forgives a ROUGH sketch if X = 50 already stands 5 or more above it.
29. Between those two: the ladder says what share of right codes a sketch needs, and Road 2
    must produce a sketch of that quality. Test 21 says whether a text draft can.

MY PREDICTION, WRITTEN FIRST.
30. X = 0: 85.43. X = 10: 55 to 70. X = 25: 30 to 45. X = 50: 18 to 26. X = 75: 13 to 19.
    X = 100: 13 or under. The finished numbers about 3 under the alone numbers.

WHAT IT CANNOT SAY.
31. A uniform random code is one kind of wrong. A code from a wrong text is another (26). A
    code the writer itself would write is a third: from level 30 on, the map says the writer's
    own codes hurt more than random ones do.

## 4. Test 23: the loop of the NCM makers, on our pages

THE QUESTION. The makers of NCM describe a loop in their talk: write, decode to text, encode
the text again, go back to a middle level, write again (talk 17:48 to 19:04; TALK ONLY, score
95, 82, 75, 67 over six rounds). Does a second round gain on code pages?

THE PROCEDURE, one page.
32. Round 0. The writer writes its band, 28 to 40, as the free walk does. Its codes are read
    out to text. Tokens right: r0. (Expected: about 21.)
33. Re-encode. The frozen encoder reads the page with that text in the hole and gives codes at
    every level.
34. Round 1. The sketch alone reads (S1), and the writer finishes from that sketch (F1).
35. Round 2. The round-1 text is encoded again: S2 and F2.
36. All 48 judge pages, three rounds. Each round's agreement with the truth is written down too.

```
round 0    writer writes 28 to 40 --> codes --> text             r0 = about 21
round 1    text --> encoder --> sketch --> readout               S1   (writer finishes: F1)
round 2    round-1 text --> encoder --> sketch --> readout       S2   (writer finishes: F2)
```

THE RULE, WRITTEN BEFORE ANY NUMBER.
37. The loop gains only if S1 is 5 or more above r0 AND S2 is not below S1 by more than 2.
38. If S1 is at or below r0: re-encoding the writer's own text does not clean its sketch. The
    loop then needs information from outside the model, which is the papers' own condition (one
    page, item 16).

MY PREDICTION, WRITTEN FIRST.
39. r0 about 21, S1 about 15 to 22, S2 within 2 of S1. No gain: the writer's text is 21 of 100
    right, and the codes of a wrong text are a clean sketch of a wrong page.

WHAT IT CANNOT SAY.
40. Three rounds, not six. One checkpoint. It does not test a loop that brings information from
    outside the model, the kind the papers gained with.

## 5. Test 22: pickers without an answer key

THE QUESTION. Test P: among 25 text drafts a better one exists on 154 of 216 holes (+18 if
picked perfectly), and the body cannot pick it (confidence 36.3, agreement 38.8, against 38.6
for the first answer). Is there ANY picker that needs no answer key?

WHAT MUST EXIST FIRST. The tries' texts. Today the text test keeps only their scores (g3's
`lottery`, line 100) and the code test drops the tokens (lottery_test.py line 233, per the
map). So Test 22 needs a saving switch, which is new code, built test first.

THE THREE PICKERS.
41. P1, the mean log-probability of the draft (g3's `mean_logprob_pick`, line 86: the control,
   it failed in Test P).
42. P2, the family distance: the distance between the draft's inner representation and its true
    context, in the body's own space. The idea: a draft from the right file sits closer.
43. P3, a threshold learned from true text on OTHER pages: the line that separates the true
    text's score from wrong drafts' scores. At test time keep the first draft that clears it,
    else the first answer.

THE RULE, WRITTEN BEFORE ANY NUMBER.
44. A picker works only if its choice stands 5 or more tokens right above the first answer AND
    it does not stand below the first answer on any one of the three languages.

MY PREDICTION, WRITTEN FIRST.
45. P1: within 2 of the first answer. P2: within 3. P3: a gain of 0 to 4, some pages worse.
    None clears the rule.

## 6. Order and card time

46. Timings from real rows: the judge's free walk is 2.7 seconds a page (24 pages, 13 levels,
    65.7 seconds); a greedy 256-token draft is 4.4 seconds; an encode 0.15 seconds.
47. Test 21 with its ladder: 24 pages, about 20 seconds a page, so about 8 minutes of work and
    about 12 with the model's loading.
48. Test 23: 48 pages, 3 rounds, about 6 seconds a page a round: about 15 minutes, about 20
    with loading.
49. Test 22: one text run with saving (about 45 minutes at 256 tokens, as Job 3 of tonight),
    then the pickers themselves, minutes.
50. My advice stays: 21 first, then 23, then 22. The first two together are about half an hour
    of card.

## 7. Code anchors

Each line marked YES was read by me in the file on 11 December. "map" means the cheap reader's
finding, to be re-read at the build.

A. THE JUDGE'S WALK. `scripts/writer_exp/writer_train.py`.
   - `def free_write(self, show: SH.Show | None = None) -> dict:` line 509. YES
   - every second judge page: `pick = slice(None, None, 2)` line 519; batches of 4, line 528. YES
   - every level starts as the teacher's: `codes = [c[sl].clone() for c in cl]` line 530. YES
   - the loop over levels: `for k in range(TAUGHT[0], TAUGHT[-1] + 1):` line 533. YES
   - the body's own code: `own = scores.argmax(-1)` line 540; written at the hole's units,
     line 541. YES
   - the readout and the count: lines 547 to 550. YES
   - `TAUGHT = tuple(range(28, 41))` at line 74. map
   - the hole: `judge_span`, lines 443 to 445, `Span(384, 640)`; `HOLE_JUDGE = 256`,
     `FRAME = 1024`, lines 81 and 82. map
   - the judge pages: the first 208 eval pages a language, 192 to teach and 16 to judge, 48 in
     all, fixed by the eval file. map
B. THE ORACLE AND THE MAP. Same file, and `map_test.py`.
   - `def score_level(self, given, k, ctx, span):` line 561: the body's codes and confidence
     at level k over `given` codes; returns `own, conf, u`. YES
   - `def read_pct(self, codes, k, want, span):` line 575: the hole's tokens right, reading
     `codes` through level k. YES
   - `def map_cascade(self, given, j, ctx, want, keep, span):` line 604: the body's own codes
     from level j up, the teacher's below; `keep["from"][j] += self.read_pct(codes, TAUGHT[-1],
     want, span)` line 621. YES
   - `def map_random(self, given, k, ctx, gen, keep, span):` line 598: random codes below a
     level, through `MT.corrupt`. YES
   - `def map_pass(self, res: dict) -> dict:` line 641: Check 1, the flag `--map N`; `for j in
     TAUGHT: self.map_cascade(given, j, ctx, want, keep, span)` lines 636 and 637. YES
   - `def corrupt(codes, n_below, rate, gen, n_codes):` map_test.py line 52: a copy where, on
     the first `n_below` levels, a share `rate` of ALL the codes is replaced by uniform draws;
     seeded. `RATES = (0.25, 0.5, 1.0)` line 30; `SEED = 20261209` line 34. YES
   - `def bar(raw_fill, ctxs, pages, span, langs=None):` map_test.py line 256: the raw body
     alone on the judge's holes. `def raw_body(layers):` line 243: every LoRA scale at zero. YES
C. THE ENCODER. `targets.py` and `p1_codes.py`.
   - `def teacher_codes(model, pages: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:`
     targets.py line 23: `_encode_pre_quant`, then `vq.z_to_idx`; returns `idx [B, sum(L)]`.
     YES
   - `def split_codes(idx: torch.Tensor, levels: list) -> list[torch.Tensor]:` line 33. YES
   - `def unit_rows(level_len: int, page_len: int, span: DT.Span)` p1_codes.py line 62: the
     units of a level that touch the span. Unit j covers the tokens
     `[j*page_len/level_len, (j+1)*page_len/level_len)`. YES
   - `def cum_latent(vq, codes: list, k: int)` line 105: the sum of the codes of levels
     0 to k-1. map
D. THE READOUT. `def readout_tokens(model, z_q: torch.Tensor, chunk=READOUT_CHUNK,
   return_prob=False)` targets.py line 66: `[B, ctx]` token ids, the argmax over the
   vocabulary. YES
E. THE DRAFT. `def fill_raw(self, ctx, n):` writer_train.py line 888 (the raw body alone,
   greedy). `def greedy_hole(base, ctx, n) -> tuple[list, float, float]:` g3_stock_baseline.py
   line 80. YES (the signature and the first lines; the rest of `fill_raw` at the build).
F. WHERE A SWITCH GOES. The judge calls its passes by flag (`if self.lottery:` line 505, `res
   ["lottery"] = self.lottery_pass()`), and `run_judge` appends the row to `judge.jsonl`. A new
   pass follows the same two lines. The flag parser: `--lottery` near line 263 (map).

## 8. The diffs

51. NEW FILE `scripts/writer_exp/sketch_test.py`. It imports no trainer. It takes a run object
    and uses only the anchors of section 7. Its functions:
   - `hole_units(levels, frame, span, kmax)`: for each level k up to `kmax`, the units that
     touch the hole (C, `unit_rows`).
   - `with_draft(given, idx, levels, frame, span, kmax)`: a copy of the teacher's codes where,
     at the hole's units, levels 1 to `kmax` take the encoder's codes `idx`.
   - `damaged(given, levels, frame, span, k_lo, k_hi, rate, gen, n_codes)`: a copy where, at
     the hole's units of levels `k_lo` to `k_hi`, a share `rate` of the codes is replaced by
     uniform draws. The rule is `MT.corrupt`'s, the hole's units only.
   - `agrees(idx_a, idx_b, levels, frame, span, ks)`: `[right, units]` a level, the hole's
     units.
   - `walk(run, given, j, ctx, span)`: the writer's own codes from level j up, the statements
     of lines 533 to 41 through `run.score_level`; it RETURNS the codes (the judge's walk keeps
     them only for `--show`). This is the same logic as the judge under another name, so its
     test is that it reproduces the judge's number (T14).
   - `draft(run, ctx, span)`: `(tokens, idx)`: `run.fill_raw`, the page with the draft in the
     hole, `TG.teacher_codes`.
   - `one_page(...)`: the readings of one page (items 8 to 14, and the rounds of Test 23).
   - `text_page(...)`: the page for the owner.
52. THE TRAINER: one switch, `--sketch N` (N pages; 0 means off, the default) and `--sketch-
    rounds R` (0 means off). The trainer parses them and calls `sketch_test.pass_(self, ...)`;
    the row gains `res["sketch"]`. About ten lines, all of them off unless asked.
53. TEST 22 LATER: `--save-tries PATH` in `g3_stock_baseline.py`: `lottery` also returns the
    tries' tokens and they are written to a file. A separate diff, after 21 and 23.
54. NOTHING ELSE MOVES. No default changes. The judge with every switch off must reproduce
    Test C's row, `EQUAL 20.28 20.28` (T12).

## 9. The adversarial tests

Each test is written to KILL one wrong way of building this. A test that passes on a wrong
build is a weak test and is rewritten. T1, T2, T8, T13 and T14 need the card and run once, as a
proof before the reading (as Test C's R1 did); the rest run on the CPU with small fake tensors.

```
ID   THE WRONG BUILD IT KILLS                                HOW IT FAILS THE WRONG BUILD
T1   the draft's codes land one level off, or in            a draft equal to the true text must
     the wrong place                                        give agreement 100 everywhere and
                                                           S = 85.43
T2   the finish is not Check 1's finish                     the true sketch must give F = 81.72,
                                                           and the true sketch through 31 must
                                                           give 56.35
T3   the damage never reaches the codes, or is              X = 0 must equal 85.43 and 81.72;
     always total                                          X = 100 must fall to 13 or under
T4   the damage leaks outside levels 28 to 32, or           every code outside them must equal
     outside the hole                                       the teacher's, tensor to tensor
T5   the damage is different every run                      two runs, one seed: the same places
T6   the draft's codes come from the writer, not the       a draft for ANOTHER page of the same
     encoder, or the encoder sees no context                language must agree well under the
                                                           true page's figure
T7   the agreement is counted wrong                        a draft differing at exactly three
                                                           known codes must report three
T8   the sketch is read through the wrong level            the teacher's codes through 32 must
                                                           read 85.43, through 31 must read
                                                           62.86
T9   a picker that always keeps the first answer           must reproduce the first answer's
     number, exactly
T10  P3's threshold is learned from the test pages         moving the test pages out of the
     (a leak)                                              reference set must not move the
                                                           threshold
T11  the loop scores a round with the round before         the texts of two rounds must differ
     (it is not looping)                                   on at least one page
T12  a switch that is off changes an old number            the judge must reproduce Test C:
                                                           EQUAL 20.28 20.28
T13  the page with the draft in it is built wrong          a page whose "draft" is the true hole
     (tokens shifted, context lost)                        must encode to the teacher's own codes,
                                                           code for code
T14  the new walk is not the judge's walk                  from level 28 on the judge's pages it
                                                           must read the free writing's number
                                                           (21.29 on the control's first
                                                           checkpoint, 20.28 on its last)
```

## 10. Risks

55. Meaning: every test uses the frozen encoder and the frozen readout. A result against a
    road here is a result for THIS codebook, not for the idea.
56. Memory: the map's own batch of 4 pages is kept; nothing here is larger than the judge.
57. The draft is the raw body with every LoRA scale at zero, as in the map's bar. A draft by
    the trained writer's body (LoRA on, writing text) is a different thing and is not tested.
58. Time: the estimates of section 6 come from three real timings and may be wrong by half.

## 11. Ledger of the build (11 December, as it happened)

59. 09:57 the letter A came (build the sketch test with its ladder, then the loop test in the same
    card time). 10:10 the tests were written first and seen red: no module existed (a collection
    error). 10:19 the module and the trainer's switch were green: 20 tests in
    `tests/test_sketch_test.py`. 10:22 to 10:24 the break-tests on a scratch copy: 38 breaks in the
    module and 7 in the trainer's switch, every one caught, none skipped, both files restored.
    (CORRECTED at 13:12: that count was void. Every one of those runs had ended in an import
    error: the copy had no `reference/`, so the trainer could not be imported. Re-run on a
    working copy: 38 of 38 after one hole was closed, and 6 of 7. The whole record is item 68
    of `docs/design/OWN_CODES_PLAN_2026-12-11.md`.)
    10:24 the clean suite after the batch: 134 tests green over six files (the new one and the
    five that drive the judge: lottery 25, show 17, map 26, memorise 29, why 17). Committed and
    pushed: 62d0564.
60. What was built: `scripts/writer_exp/sketch_test.py` (it imports no trainer) and two switches on
    the trainer, `--sketch N` and `--sketch-rounds R`, both 0 unless asked. Kinds: the walk is
    REBUILT EXACTLY (the judge's three calls a level through `Run.score_level`; a test compares the
    calls it makes with `free_write`'s, call for call); the damage is `map_test.corrupt` on the
    hole's units (a test runs both on one seed: the same codes); the rest is NEW with hand counts.
61. Three places where the built thing differs from sections 5 to 8 above, each with its reason:
    a. The loop reads the free writing's own 24 pages, not all 48. So round 0 must equal the
       judge's own figure to the digit (a trust check the run carries itself), and the pass costs
       half. A test proves round 0 equals the judge's row.
    b. Every run carries a check that the plan listed as a proof on the card only: the true page's
       own hole is handed in as a draft, encoded again in a batch of four, and must read what the
       truth reads. It costs about seven seconds a batch.
    c. One run may hold the ladder, the draft and the loop (the switches take a count of pages and
       a count of rounds). They are read by three separate rules.
62. Not on the card at the time of writing: the smoke (four pages) and the full pass (24 pages,
    three rounds). Their readings go into the recipe plan's section 10.10 when they land, by the
    rules written above, before any number.
63. 11 December, 10:37 and 11:10: both landed. The smoke read four Python pages in 104 s and
    exited 0. The full pass read 24 pages in 823 s; its row and page were written at 11:09:54,
    complete, and the process then died at exit with 134, as Check 5's judge-only pass did on
    10 December (both after the run's last line). The readings and the verdicts are in
    the recipe plan, section 10.10, items 64 to 66. Verdicts by the rules above: the draft is
    not a sketch (NO on both counts), the 25-wrong rung is under its bar (64.93 against 70),
    and the loop is LEVEL (+0.01). One line of item 61 is corrected by the card: "round 0 must
    equal the judge's own figure to the digit" holds on the fake and not on the model. On the
    model round 0 reads 21.47 against the judge's 21.29, 0.18 apart. The loop's rounds move by
    0.03 at most, less than that gap, so its verdict LEVEL stands and means no movement.
