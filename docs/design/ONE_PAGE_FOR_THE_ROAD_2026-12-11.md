# ONE PAGE FOR THE ROAD DECISION

Night of 10 December 2026. Every number below was read from a run's own record or from the paper's
own text. One number is talk only and is marked so.

## A. What we measured

All on pages the writer never saw. "Tokens right" is out of 100.

```
WHAT THE WRITER IS GIVEN              TOKENS RIGHT
nothing (its own coarse codes)        21
the true coarse codes to level 32     82
```

1. The writer's own coarse codes are wrong. 5 of 100 equal the teacher's.
2. More steps of the same lesson: flat, 21 to 20. (The control.)
3. One lesson a page: 21 to 23. The gate was 8 points. (Check 3, fail.)
4. The sketch taught alone, 1,000 steps: fail. Two of four levels reach the bar.
   And free writing fell from 21 to 12. (Check 5, tonight.)
5. Noise on its own codes: 21.29, 20.35, 19.66, 19.21. Fail. The gain over
   frequency fell 0.745 to 0.44. (Check 4, finished 01:42.)
6. The writer draws 25 tries: not one beats its first answer (0 of 600; 4 within
   a point). Best 16.15 against 20.28. (Test C.)
7. The plain body writes text into a small hole, 25 tries:
   a better draft exists on 154 of 216 holes. A perfect judge would gain 18 points.
   The body cannot pick it: 36.3 against 38.6. (Test P.)

## B. What the ten talks say

```
WHAT WE TESTED                 WHAT THE PAPERS SHOW
draw the whole page again      start from the previous answer
draw again            -->      keep what is sure, redo the unsure
pick by own confidence         feed back what it just wrote
                               about five turns, then stop
```

8. Two loops are in the papers.
9. Loop one: draw fresh candidates, then pick by information from outside the
   model. NCM gains 4.48 ROUGE-1 on summarization with 256 draws, keeping the
   one most like the others. That pick gave us nothing in Test P: 38.8 against
   38.6. Their task rewards typical text.
10. Loop two: correct the previous answer. This one has the big gains.
11. Turn two gains the most. After about five turns nothing more comes.
    Generative perplexity, lower is better: 101.19, 66.50, 56.67, 50.25, 46.31
    for turns one to five. (Fixed-point flows, Table 2.)
12. Only the unsure places are redone. Sudoku, hard: 59.22, then 87.78, then
    92.66. (Candidate-set diffusion, Table 10.)
13. The NCM makers' own loop: write, decode, encode the text again, go back to
    a middle level, write again. Score 95, 82, 75, 67 over six rounds.
    TALK ONLY. Not in their paper. Numbers from captions.
14. These models were trained to be corrected. NCM's generator sees wrong codes
    in its input about half the time, with clean answers. Ours saw true codes
    only. Check 4 was our first test of that recipe: free writing fell 21.29 to
    19.21.
15. No paper stops because the model feels sure. What works: stop when the
    change between two turns gets small. One paper so halves the loops, 12 to
    5, with quality held. (LoopMDM, Table 5.)
16. A model's one-look confidence cannot pick its better draft. Our data agrees.
    No paper shows a pick without an answer key. Three hint at pickers. None
    was tried on code.
17. Few rows are no sentence. With a different view each pass, data pays about
    16 times longer: 493.89 against 31.19 repeats. (Data-constrained paper,
    Table 1.)

## C. Three roads

```
ROAD 1                   ROAD 2                     ROAD 3
teach the sketch         the body writes TEXT       a loop; each turn
inside the family        first; the text            brings something new
                         becomes codes
Check 5: FAIL            better drafts exist        not measured
Check 4: FAIL            no picker yet
```

18. Road 1. Check 5 failed and hurt the fine writing. Check 4 failed too: at this
    size the road is closed by its own rule, unless the sketch is taught mixed
    with fine lessons.
    One offer is open: the room's recipe of this morning, lessons on the writer's
    own wrong codes, 1 or 2 lessons in 10. I asked them two hard questions on it.
    They have not answered yet (the room is silent since #164).
19. Road 2. Needs no training. Its missing piece is a picker.
20. Road 3. The papers support its shape. None tested it on code.

## D. The first test of each (no training, about one card-hour)

21. Road 2, first test. Let the plain body write ONE text draft on the same
    24 pages and 256-token holes Test C used. Encode the draft. Count against
    the truth: its coarse codes beside the true coarse codes, and its tokens.
    This tells whether a text draft gives a better sketch than the writer can
    write. Today that is not measured at 256 tokens.
22. Road 2, second test. Three pickers without an answer key, on drafts we
    already have: a length-normalised score of the whole draft; a distance in
    the body's inner space to a reference page; a threshold set from true
    solutions.
23. Road 3, first test. The NCM makers' loop on 50 pages, three rounds, scored
    against the truth after each round.

## E. What I ask

24. One letter. A: test 21, then 22. B: test 23 first. C: something else.
25. My advice: A, then 23 in the same card time. Nothing is built before the
    letter. Then plan, tests, build, in that order.
26. The plan of tests 21, 21b (a new one: how right must a sketch be), 22 and 23
    is on paper, with its rules, its predictions and fourteen adversarial tests:
    `docs/design/FIRST_TESTS_ROAD2_ROAD3_PLAN_2026-12-11.md`. Its code anchors
    and its diffs are written, each anchor read in the file itself. Nothing of
    it is built. The first two tests together are about half an hour of card.

## F. The night of 11 December (the owner's Option A: measure, build nothing)

27. Four jobs ran on the free card, their rules written before any number
    (recipe plan, section 10.10, items 44 to 54).
28. The plain body writing text into 256-token holes: one try 20.99, level
    with the writer's 20.28. A better try exists on 15 of 18 holes (best of
    25: 26.45). Its own confidence and agreement pick nothing (20.18, 19.21).
29. The writer drawing at a wild 1.0: dead. Best of 25 16.15 against 20.28
    (Test C) and 14.53 against 22.69 (the one-pass checkpoint). 0 of 600
    tries above the first answer on either.
30. The writer drawing at a gentle 0.5: a little headroom. Best of 25 22.79
    against 20.28 (189 of 600 tries above their page); on the one-pass
    checkpoint 24.12 against 22.69 (100 of 600).
31. No blind picker sees it. In eleven of twelve readings the pick stands
    under the first answer, by 0.15 to 11.75; the twelfth is +0.22 (Test P).
32. The curve of the draw, on the control's checkpoint (first answer 20.28; 600 tries a
    point; recipe plan, item 61). "Above" = tries that beat their page's first answer.

```
the draw     best of 25   headroom   above of 600   blind pick
1.0             16.15      -4.13          0           -6.48
0.75            19.74      -0.54         38           -3.03
0.5             22.79      +2.51        189           -0.15
0.25            23.96      +3.68        265           +0.49
```

    The gentler the draw, the more tries beat the first answer. No blind pick comes
    near a picker: the best is +0.49. The best of 25 at 0.25, 23.96, stands above every
    first answer any training gave us, but only an answer key could pick it.
    Two last points are planned with their rules, 0.1 here and 0.25 on the one-pass
    checkpoint (recipe plan, items 62 and 63). They were NOT started: the launch
    asked for an approval that did not come. They wait for your word.

## G. Two facts from our own record, found again tonight (the map of 9 December)

33. On the judge's own 256-token holes the plain body ALONE, writing text,
    reads 13.13. The same body through codes reads 21.29. So at the writer's
    hole size a text draft is BEHIND, not ahead. My words of last night, "the
    text path starts better", hold only for holes of 64 tokens or less (Test P).
    (`docs/research/MAP_CHECK_2026-12-09.md`, lines 64 and 103 to 107.)
34. The true codes of a page THROUGH level 32 ALONE read 85.43 through the
    readout, with nothing written by the writer. The writer's own fine levels,
    33 to 40, on top of them read 81.72: its finishing takes 3.71 points away.
    (Same record, table, row 32 and row 33.)
35. Read: the sketch is the whole game. The first 32 levels alone read 85 of
    the 99 that all 40 read. A road has to produce a better sketch, however it
    is made.
36. So Road 2 is said again, more exactly: not "text first" as such, but "any
    way to a better sketch". Its first test reads a draft's codes and a damaged
    true sketch (sections 2 and 3 of the plan named in item 26). A second
    candidate came out of the night: a merge of gentle draws code by code,
    keep the sure codes and let the tries vote the unsure ones (candidate
    test 24, recipe plan item 53). It needs new code and is not planned yet.

**11 December, 11:10: the sketch test ran on the card** (24 pages; recipe plan
item 64; rules written before the numbers). The road is real: the true
sketch alone reads 85.43. Its price is known: each wrong code of the sketch
takes about 0.8 away, and 25 wrong of 100 read 64.93. The plain body's draft
laid under the writer reads 11.33 against the writer's own 21.29: it is not
a sketch. The loop, given its own last text, reads 21.47, 21.48, 21.48,
21.50: flat. So a turn has to bring something the last answer did not hold.
What that may be is the next decision.

## Where the evidence is
- The sketch test: `docs/handoff/evidence_2026-12-11/sketch.judge.jsonl` and
  `sketch.page.txt`; recipe plan item 64.
- Check 5: `docs/handoff/evidence_2026-12-10/early.page.txt`, `early.judge.jsonl`.
- The night of 11 December: `docs/handoff/evidence_2026-12-11/` (`g3_text256.json`,
  `noise.judge.jsonl`, `lottery_*.judge.jsonl`); rules and readings: recipe plan 10.10,
  items 41 to 60.
- Test C and Test P: plan section 10.8, items 20 to 29.
- The ten talks, one sheet each, with every number pinned to a paper line:
  `docs/research/talks_2026-12/` (start at `INDEX.md`).
