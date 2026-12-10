# FIRST TESTS OF ROAD 2 AND ROAD 3: THE PLAN ON PAPER

Night of 11 December 2026. Status: PAPER ONLY. Nothing in this file is built. The owner's
Option A forbids new model code tonight. This plan waits for two things: the owner's letter
(one page, item 24) and the code anchors of section 7, which must be read from the code and
checked by me before any line is written.

Every number below says where it comes from. A number with no source is a prediction and is
marked so.

## 1. The picture all three tests hang on

```
        THE SKETCH                 THE FINISH
   the first, coarse codes   -->   the later, fine codes   -->   text
   (five levels)                   (the rest of the band)

   given TRUE  ................... 82 tokens right      (Check 1)
   written by the writer itself .. 21 tokens right      (the control)
```

1. The writer finishes well when the sketch is true: 81.72 (teacher's codes through level 32;
   56.35 through level 31. Check 1 of the writer recipe plan, its section starts near line 362;
   the 82 is also on the one page, section A).
2. The writer sketches badly: of its own coarse codes 5 of 100 equal the teacher's (the
   control's judge rows; by level 10.83, 13.26, 8.89, 7.46, 13.69 at the first five levels).
3. Nobody has measured what is between those two rows: a sketch that is PARTLY right.
4. So all three tests ask one question in three ways: WHERE DOES A BETTER SKETCH COME FROM, AND
   HOW GOOD MUST IT BE?

```
TEST 21   a text draft of the plain body  --> encoded --> a sketch. How right is it?
TEST 21b  a sketch made wrong on purpose, 10, 25, 50, 75 of 100. How right must it be?
TEST 23   the writer's own text, encoded again --> a sketch. Does a second round gain?
TEST 22   many drafts, no answer key. Can anything pick a better one?
```

## 2. Test 21: the sketch that comes from a text draft

THE QUESTION. Does one text draft of the plain body, turned into codes by the frozen encoder,
give a better sketch than the writer writes for itself? And can the writer finish it?

THE PROCEDURE.
5. Pages: the judge's pages, the ones Test C used (every second of the 48 unseen pages). The
   hole is the middle 256 tokens. (To confirm against the code: section 7, anchor H.)
6. Draft. The plain body writes the hole's text once, greedy (temperature 0), with the true
   context around it. One draft a page.
7. Encode. The frozen encoder reads the page with the draft in the hole and gives codes at
   every level. Call them D.
8. Truth. The teacher's codes of the true page. Call them T.
9. AGREEMENT, per level: of 100 codes of D at that level, how many equal T. Reported for the
   sketch levels and for the whole band the writer writes. Placed beside the writer's own
   agreement at the same levels, from the judge row.
10. THE FINISH. The writer is given D's codes at the sketch levels (as Check 1 gave it T's
    codes) and writes the rest of its band itself. Tokens right are read as the judge reads
    them. Call it F.
11. Also written down for each page: the draft's tokens right, its agreement, and F. So we
    learn whether pages with a better sketch finish better.

THE RULE, WRITTEN BEFORE ANY NUMBER.
12. The premise of Road 2 holds only if BOTH: the draft's agreement at the sketch levels is at
    least three times the writer's own at the same levels, AND F is at least 5 tokens right
    above the writer's own free writing on the same checkpoint.
13. If the agreement is higher but F is not: a text draft carries a shape, but the writer
    cannot use a partly right one. Then the finisher must be something else (the readout, or a
    writer taught on partly right sketches).
14. If the agreement is NOT higher: a text draft is no better a sketch than the writer's own
    codes. Road 2's first step fails at this hole size.

MY PREDICTION, WRITTEN FIRST.
15. The draft's agreement at the sketch levels: 15 to 30 of 100 (the writer's own: about 9).
16. F: 20 to 30. I expect the agreement to clear the rule and F to fail it.

WHAT IT CANNOT SAY.
17. One draft a page, greedy. Other drafts of the same hole may be better (Test P says they
    exist at small holes).
18. The encoder is the frozen teacher. A better encoder would change the agreement.
19. Pages of three languages, one hole size.

## 3. Test 21b: the ladder, or how right must a sketch be

THE QUESTION. The 82 was measured with a PERFECT sketch. How much of that 82 survives when the
sketch is 90, 75, 50 or 25 of 100 right?

THE PROCEDURE.
20. Take T's codes at the sketch levels. Replace X of 100 of them, chosen at random with a
    fixed seed, by a code drawn uniformly from the codebook. X is 0, 10, 25, 50, 75, 100.
21. The writer is given that damaged sketch and writes the rest of its band. Tokens right for
    each X, on the same pages.
22. A second ladder, harder and more honest: replace X of 100 by the DRAFT's codes at those
    places (a code from a wrong text, not a uniform draw). Only if Test 21 has been run.

```
tokens right
 82 |o
    |   o            o  = the ladder
    |      o
    |         o
 21 |____________o___
    0   10  25  50  75  100   of 100 sketch codes made wrong
```

THE RULE, WRITTEN BEFORE ANY NUMBER.
23. The writer is a finisher of nearly right sketches only if it takes 90 of 100 right (X = 10)
    to stand 5 or more above its own free writing.
24. The writer is a finisher of rough sketches if X = 50 (half the sketch wrong) already stands
    5 or more above its own free writing.
25. Between those two: it needs a sketch of a quality written in the table, and Road 2 must
    produce a sketch of that quality or better. Test 21 says whether a text draft can.

MY PREDICTION, WRITTEN FIRST.
26. X = 10: 60 to 75. X = 25: 40 to 55. X = 50: 25 to 35. X = 75: 20 to 24. X = 100: at or
    under the writer's own free writing.

WHAT IT CANNOT SAY.
27. A uniform random code is one kind of wrong. A code from a wrong text is another (the second
    ladder, 22). A code the writer itself would write is a third, and is not tested here.

## 4. Test 23: the loop of the NCM makers, on our pages

THE QUESTION. The makers of NCM describe a loop in their talk: write, decode to text, encode
the text again, go back to a middle level, write again (talk 17:48 to 19:04; TALK ONLY, score
95, 82, 75, 67 over six rounds). Does a second round gain on code pages?

THE PROCEDURE, one page.
28. Round 0. The writer writes its band, as the judge's free walk does. Its codes are read out
    to text. Tokens right: r0. (Expected: about 21.)
29. Re-encode. The frozen encoder reads that text and gives codes at every level.
30. Round 1. The writer is given the re-encoded codes at the sketch levels and writes the rest
    of its band. Read out. Tokens right: r1.
31. Round 2. The same, from round 1's text. Tokens right: r2.
32. Fifty pages, three rounds. Each round's agreement with the truth is also written down.

```
round 0    writer writes --> codes --> text        r0
round 1    text --> encode --> sketch --> writer --> text     r1
round 2    text --> encode --> sketch --> writer --> text     r2
```

THE RULE, WRITTEN BEFORE ANY NUMBER.
33. The loop gains only if r1 is 5 or more above r0 AND r2 is not below r1 by more than 2.
34. If r1 is at or below r0: re-encoding the writer's own text does not clean its sketch. The
    loop needs a new information source (an outside checker, a different view), which is the
    papers' own condition (one page, item 16).

MY PREDICTION, WRITTEN FIRST.
35. r0 about 21, r1 about 19 to 24, r2 within 2 of r1. No gain: the writer's text is 21 of 100
    right, and the codes of a wrong text are a clean sketch of a wrong page.

WHAT IT CANNOT SAY.
36. Three rounds, not six. Fifty pages. One checkpoint. It does not test a loop that brings
    information from outside the model, which is the kind the papers gained with.

## 5. Test 22: pickers without an answer key

THE QUESTION. Test P: among 25 text drafts a better one exists on 154 of 216 holes (+18 if
picked perfectly), and the body cannot pick it (confidence 36.3, agreement 38.8, against 38.6
for the first answer). Is there ANY picker that needs no answer key?

WHAT MUST EXIST FIRST. The tries' texts and scores must be saved. Today the text test keeps
only counts (to confirm: section 7, anchor G). So Test 22 needs a saving switch in the text
test, which is new code, built test first.

THE THREE PICKERS.
37. P1, the length-normalised score: the draft's mean log-probability under the plain body.
    (This is close to the confidence picker that failed in Test P. It is kept as the control.)
38. P2, the family distance: the distance between the draft's inner representation and that of
    the page's true context, in the body's own space. The idea: a draft from the right file
    sits closer to its context than a draft from elsewhere.
39. P3, a threshold learned from true text: on OTHER pages, where the truth is known, score the
    TRUE text and wrong drafts. Set the line that separates them. At test time keep the first
    draft whose score clears the line, else keep the first answer.

THE RULE, WRITTEN BEFORE ANY NUMBER.
40. A picker works only if its choice stands 5 or more tokens right above the first answer,
    AND it does not stand below the first answer on any one of the three languages.

MY PREDICTION, WRITTEN FIRST.
41. P1: within 2 of the first answer. P2: within 3. P3: a gain of 0 to 4, with some pages
    worse. None clears the rule.

## 6. Order and card time (estimates, to be fixed after the map)

42. Test 21 with its ladder: about one card-hour (24 pages x (1 draft + 1 encode + 6 finishes)).
43. Test 23: about 40 minutes (50 pages x 3 rounds).
44. Test 22: one text run with saving (about 45 minutes at 256 tokens, as Job 3 of tonight),
    then the pickers themselves, minutes.
45. My advice stays: 21 first, then 23, then 22.

## 7. Code anchors

TO BE FILLED from the code, and each line checked by me in the file itself:
- A. the judge's free walk: which levels the writer writes, which are given true, the page
  choice, the hole, the statement that picks the body's own code.
- B. the path by which Check 1 gave the teacher's codes (the oracle).
- C. the encoder: text to codes.
- D. the readout: codes to text.
- E. how the text test writes a draft and what it keeps.
- F. where a new switch would go, so that every default stays as it is today.

## 8. The diffs

TO BE WRITTEN after section 7. The shape is fixed already:
46. New files only, under `scripts/writer_exp/`, with their tests under `tests/`.
47. If the trainer needs a switch at all, it is OFF unless asked, and its test is seen failing
    first (the trainer-flag law).
48. No existing number may move: the judge with every switch off must reproduce Test C's row,
    `EQUAL 20.28 20.28`.

## 9. The adversarial tests

Each test is written to KILL one wrong way of building this. A test that passes on a wrong
build is a weak test and is rewritten.

```
ID   THE WRONG BUILD IT KILLS                              HOW IT FAILS THE WRONG BUILD
T1   the given codes land one level off, or in the       the all-true sketch must give the
     wrong place                                          teacher's own readout, 99.22
T2   the new path is not the oracle path                 given through 31 and through 32 must
                                                           give 56.35 and 81.72 (Check 1)
T3   the damage never reaches the codes                  X = 0 must equal the clean sketch;
                                                           X = 100 must fall to the writer's
                                                           own level or below
T4   the damage leaks outside the sketch levels          every code outside them must equal
                                                           the teacher's, compared tensor to
                                                           tensor
T5   the damage is different every run                    two runs, same seed: the same
                                                           places changed
T6   the draft's codes come from the writer, not the     a draft equal to the true text must
     encoder                                             give agreement 100 at every level
T7   the agreement is counted wrong                      a draft differing at exactly three
                                                           known codes must report three
T8   the encoder is fed the hole without its context     a draft written for another page of
                                                           the same language must score well
                                                           below the true page's agreement
T9   a picker that always keeps the first answer         must reproduce the first answer's
     number, exactly
T10  P3's threshold is learned from the test pages       moving the test pages out of the
     (a leak)                                            reference set must not move the
                                                           threshold
T11  the loop scores round k with round k-1's text      texts of two rounds must differ on
                                                           at least one page, or the loop is
                                                           not looping
T12  every switch off changes an old number              the judge must reproduce Test C:
                                                           EQUAL 20.28 20.28
```

## 10. Risks

49. Memory: six finishes a page may exceed the card; the ladder is run in two halves if so.
50. Time: the first finish at this page count is unmeasured; the estimate of 42 may be wrong
    by a factor of two.
51. Meaning: all three tests use the frozen encoder and the frozen readout. A result against
    Road 2 here is a result for THIS codebook, not for the idea.
