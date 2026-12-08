# Morning report, Tuesday 2026-12-08 (written overnight; the writer section is filled when the run ends)

For the owner. Plain words, numbers from the tools, every claim with its evidence file. Times IST.

## 1. The stop (your word, 23:10; done 23:34)

1. 23:34:12 the one-time trigger fired; 23:34:33 the trainer stopped by the operator path: checkpoint saved at
   step 275,359, update 8,604, 2,255,740,928 tokens, 58.0 train hours over both eras. Clean exit, no kill.
2. The last exam (23:35, on the final checkpoint): tokens right Python 99.30, C 98.69, Rust 99.67. Pages with
   no wrong token: 24.61 / 34.77 / 46.09 percent (63 / 89 / 118 of 256). Wrong tokens a page 7 / 13 / 4.
3. Evidence in runs/prep/stop_2026-12-08/ (results, config, overrides, LATEST, checkpoint hashes, the final
   reading, the prediction score, the error anatomy). MLflow run closed FINISHED with the totals. Commit c51e14e.
4. The registered Tuesday-night guess (62 / 26 / 72 percent pages whole) scored: 1 of 3 inside (C over the
   call), Python and Rust under it. The flattening reading was closer in shape; the errors kept concentrating
   into fewer pages, so exact pages beat the fit for Python and Rust.
5. The GPU cooled 649 seconds to 41 C before the next stage (your rule: at least 10 minutes).

## 2. The release on Hugging Face (00:53)

6. Repository riju279/chintak, public, folder codebook-v2/: weights.pt (1,226,052,343 bytes, sha256
   b5020b273f24fe24...), config.json, manifest.json, eval_v2.npz, and the card on top (430 lines: what it is,
   the architecture table, setup commands, a real inference recipe, four verification gates, the metrics with
   their semantics, provenance, the file manifest). Read-back by API: five OK, zero mismatches.
   https://huggingface.co/riju279/chintak/tree/main/codebook-v2
7. Stage 2 gate passed exactly: the release reproduces the final exam to the fourth decimal (99.3019 / 98.6862
   / 99.6750 tokens right, 24.609 / 34.766 / 46.094 pages whole). The codes path and the encoder's path give the
   same tokens on 100 percent of positions.

## 3. Finding one: the repair loop does not pay (stage 3, 00:46 to 00:51)

8. On 768 pages the body proposes the right token at only 12.6 / 4.2 / 12.3 percent of the wrong positions
   (Python / C / Rust). The body's own doubt is a bad selector (it breaks 16 to 24 percent of the right tokens).
   The dictionary's doubt is a good selector (false-fix 0.0015 to 0.0029), but even under it the loop breaks
   2.4 to 3.9 tokens for every one it fixes. Net negative at every threshold. The gate (fix 0.5) fails.
9. Why: the residual errors are identifiers (87 to 92 percent). An identifier the page defines for the first
   time is not predictable from its context. The "fix 9 of 10" premise came from v1's 48-token window, where the
   errors were numbers and keywords.
10. Two diagnoses: the truth token sits elsewhere in the page for 65 / 32 / 59 percent of the wrong tokens
    (a copy could reach them), the body's left-context proposal fixes 13 / 4 / 13 percent, a copy rule over the
    dictionary's top-k is net negative too, and the truth is in the dictionary's top-20 at only 36 / 9 / 28
    percent of the wrong positions. The errors are not near misses; they are the wrong identifier encoded.
11. What it voids: every "pages after a weak loop" number (13.3 / 7.9 / 22.3 and the gated ones). The read
    path stands at 24.6 / 34.8 / 46.1 percent pages whole.
12. The design question has moved to identifiers: three roads in the loop sheet, the first now measured and
    dead (item 12a). The dictionary's doubt is the one usable piece: a per-position confidence with
    false-fix under 0.003, the mask for any later repair. The full sheet:
    docs/research/LOOP_GATE_2026-12-08.md.
12a. MEASURED 08:03 TO 08:11, the body with BOTH contexts (fill-in-the-middle, one context a doubtful
    position, 4,028 positions): right at 14.5 percent of Python's wrong tokens, 0.9 percent of C's, 13.0
    of Rust's. The left context alone gave 12.6 / 4.2 / 12.3. With the body's confidence above 0.5 the
    rule nets +21 tokens on 64 Python pages (42 fixed, 21 broken) and less elsewhere. Names cannot be
    predicted into place from either side. What remains is a pointer over the page's own identifier set
    (the truth token is elsewhere in the page for 65 / 32 / 59 percent of the wrong tokens). Unmeasured.

## 4. Finding two: the writer's real cost (stage 5 plumbing, 00:05 to 00:30)

13. The writer path needed three fixes only the GPU shows: tensors left on the processor inside the level pass;
    HF gradient checkpointing that drops the past in transformers 5.24.1 (the pass then attends to its own
    units only); the cache carrying one level's graph into the next pass's backward. Fixed with a test that
    per-level backward equals one backward on the sum (mutation caught). Commit 0a46ed6.
14. Measured: 0.26 pages a second, 6.96 GB of VRAM, the body in bf16. The proposal's "13 hours" for 10,000
    steps of 8 pages is 85 hours at that speed. Tonight runs 700 steps (about 6 hours) to answer the one
    question that matters: does the writer's accuracy move toward the dictionary's, and how fast.

## 5. The writer's night (stage 5, from 00:31, unit w5-body-writer)

15. 700 steps of 8 pages, 4 fixed spans a page, warm-up 35 steps, learning rate 3e-4 to 3e-5, evaluation every
   50 steps on 18 held-out pages (6 a language). Ran 00:31:56 to 06:14:54 (5 h 44 min, 5,600 pages, 0.28
   pages a second). The GPU then sat idle until 08:02: no trigger was armed after the run (my omission).

16. THE RESULT: THE WRITER DID NOT LEARN TO WRITE.
    a. Training loss 8.49 -> 7.07. Chance for 4,096 codes is 8.32. So it learned only the code frequencies.
    b. Top-1 on the authored units, training pages: 0.04 percent -> 6.0 percent, still creeping at the end.
    c. Held-out pages, all 14 evaluations from step 50 to 700: the writer's tokens right sat at 81.5 to 82.0,
       flat. The dictionary's own codes on the same units read 99.82.
    d. Spans written exactly: 0 of 18 at every evaluation (the dictionary: 8 of 18).
    e. Top-1 on the authored units, held-out, by level: 0 at almost every level; the best single level 1.4
       percent.
    f. The 81.7 is not a score: it is the 82 percent of each page OUTSIDE the span, which nobody touched. On
       the span itself the writer is at about zero. The printed line "gate True" is wrong by construction
       (the gate compares whole-page numbers, so it cannot fail). The gate must count the authored units only.

17. THE OVERFIT TEST (08:15 to 08:33): the path is not dead. One page, 100 steps, learning rate 1e-3:
    training accuracy 1.3 percent at step 10, 15.7 at 30, 27.7 at 100 (loss 7.77 to 5.21), and still climbing.
    With the clip at 10 instead of 1 the curve is the same within noise (21 percent at step 60 against 23).
    So the writer MEMORISES and does not GENERALISE: on held-out pages the same checkpoint reads 0.64
    percent of the span. The night's failure is the task and the architecture, not a dead gradient.
    (My earlier line about clipping slowing the run was wrong for Adam, whose step is invariant to a
    constant rescaling of the gradient; struck.)
18. THE CHEAP TEST THAT WAS MISSING (failure plan, item 5b): the ceiling of a direct head, a small network
    a level reading the coarser codes and predicting the next. It decides between the two fallbacks: a
    direct head for the fine levels (if the codes are a function of their input) or the body's own head as
    the write path (if they are not). Running from 08:35; result in docs/handoff/FAILURE_PLAN_2026-12-08.md.
19. THE FAILURE PLAN is written (docs/handoff/FAILURE_PLAN_2026-12-08.md): for every remaining stage the
    gate, the cheap test that comes first, the fallback, the kill criterion and the cost cap. Rule one: no
    GPU hours before the cheap test passes. Rule four: the kill criterion is written before the run.

## 6. Stock body against the writer (your order, 09:10; measured 09:44 to 09:51)

The one measurement: the same held-out pages, the trainer's own spans (eval seed 12345), and the raw
unchanged Qwen2.5-Coder-1.5B filling the hole greedily, one token at a time, the page in its memory.
Nothing of ours in the path: no codebook, no head, no training. 32 pages a language, 96 pages.
Evidence: runs/prep/g3_stock.json, runs/writer_v3/curve_a/results.jsonl, curve_b (copies in
docs/handoff/evidence_2026-12-08/).

22. Wall time a page: stock 3.44 s (0.15 read + 3.08 write), 60 tokens a second written, 96 pages in
    330 s. The writer has never produced a usable page; its measured training throughput is 0.27 pages
    a second and one evaluation costs 30 s for 18 pages.
23. Compute: stock 1,027 body token passes a page (98,592 for the 96 pages), 5.5 minutes of GPU, and
    that is all it will ever cost. The writer has cost 700 steps at 5 h 44 min plus two 32-minute
    curves, about 6 h 48 min of GPU so far.
24. Hole token accuracy: stock 12.53 / 14.04 / 20.80 percent (Python / C / Rust), 15.78 over all.
    The writer on the same kind of span: 0.78 percent at its best curve (lr 1e-3), 0.23 (lr 3e-3),
    about zero over the night's 700 steps. The dictionary's own codes read the same spans at 99.88.
    The stock body is about 20 times ahead of the writer at effectively zero cost.
25. Page accuracy spread (stock, hole only): median 6.44, quartiles 2.40 / 13.73, mean 15.55; two
    pages entirely wrong, both C. The writer: 0 of 18 spans exact at every evaluation so far.
26. Tokens wrong a page in the hole: stock 155.6 of about 185 hole tokens. The writer: about the
    whole hole (0.8 percent right).
27. Spans exact: stock 2 of 96 (both Rust, 6.3 percent of Rust pages). The writer 0 of 18; the
    dictionary 8 of 18 on the same units.
28. Teacher-forced read (the true text standing to the body's left, no drift): 87.64 percent over
    all. So the stock body knows most of the hole when the truth feeds it; greedy drift pulls it to
    15.78. The residual is the identifiers again, the same population that killed the repair loop.
29. The two curves, read (both 60 steps of 8 pages, bias at the code prior): lr 1e-3 held-out span
    1.05 at step 20, 0.67 at 40, 0.78 at 60; lr 3e-3 1.09, 0.07, 0.23. Whole-page "accuracy" 81.8 in
    both is the untouched 82 percent outside the span, not a score. Gate False in both.
30. The verdict line by line: the stock body is ahead on wall time, compute, hole accuracy, page
    spread and spans exact, at zero cost against 6 h 48 min spent. The investment has not returned
    on the page. What it bought instead is the diagnosis (the head's starting point) and the ceiling
    table (FAILURE_PLAN, 5b).
31. The kill criterion is met: two failed 30-minute curves in a row (both under the 2 percent
    "left zero" test). Per the failure plan, the code-writing writer of this form is retired as the
    product's write path and the ruling goes to you with the ceiling table. The direct-head ceiling
    (g2, 08:38) is already measured; the stock baseline on all 256 held-out pages a language is the
    measurement now running (the first 32 are the same pages, the numbers above hold).
32. THE LONG RUN, all 256 held-out pages a language (768 pages, holes of 103 to 256 tokens, mean 180;
    09:57 to 10:40, 43 minutes; evidence runs/prep/g3_stock256.json, copied to the evidence folder).
    Hole tokens right: Python 12.36, C 20.40, Rust 26.74, over all 19.90 percent. Spans exact: 2, 5
    and 33 (Rust 12.9 percent of its pages), 40 of 768 in all. Teacher-forced: 81.92 / 84.61 / 87.85,
    84.82 over all. The spread is two-hearted: median page 6.35 percent, a quarter of the pages under
    2.46, a quarter over 21.5; 102 pages at or above 50 percent, 70 at or above 90, 40 exact, 19 with
    nothing right. Tokens wrong a page 144. Time a page 3.20 s (0.14 read, 3.06 write), 58.7 tokens
    a second.
33. Reading: on a 180-token hole the raw body is right on one token in five and exact on one page in
    nineteen; on one page in eleven it is 90 percent right or better. Where it is right it is very
    right. The product's edit is far smaller than these holes; the size sweep (16 to 256 tokens) is
    the measurement that sets the bar for real edits.
34. THE WORDS, CONFIRMED WITH KOLKATA'S AGENT (room #124 and #125, 10:42 to 10:44). The codebook is
    the read side (ours v2.0: 48 levels, 1,024-token pages; the one in their record is our own
    November v1: 9 levels, 48-token windows). The NCM head is the write side, and three different
    builds carry that name in this campaign's record: pl001 of November, a separate 64M transformer
    cross-attending to the frozen body's states, trained on the v1 codes, 62.47 percent of codes
    right fed the truth and 8.0 writing alone, its bias never started at the prior; stage 5 of today,
    the frozen body as the generator with 860,208 trained parameters; and two designed and never
    trained (the 97M writer W1, a 153M head). The paper's generator is 88 to 120M trained 50,000 to
    350,000 updates. Their 8.0 and 62.47 count codes, not tokens after readout, so they are not on our
    token ruler. Their 8 percent is therefore not an independent track: it is this campaign's own
    earlier era.
35. WHERE THE RAW BODY STOPS BEING EXACT. The hole-size sweep (64 pages a language, one hole of each
    size a page at a seeded place, 960 holes, 10:42 to 11:12; evidence runs/prep/g3_sweep.json, copied).

```
 hole      tokens right       holes exact     median page    seconds
 tokens    py / c / rust      of 192                         a hole
 16          48 / 62 / 72         75            69 %          0.42
 32          42 / 56 / 54         48            48 %          0.69
 64          23 / 42 / 40         28            22 %          1.23
 128         11 / 38 / 32         16            12 %          2.32
 256          8 / 25 / 19           5             5 %          4.47
```

36. Reading: the teacher-forced rate hardly moves with size (83 to 90 percent at every size), so the
    fall is compounding alone. Halving the hole roughly doubles the chance of an exact one: 39, 25, 15,
    8 and 3 percent of holes exact from 16 to 256 tokens. Python is the weakest language at every size
    (27 percent of its 16-token holes exact, none at 128). A median real edit (49 tokens) sits between
    the 32 and the 64 rows: about one hole in five comes back exact, one sample at a time. The levers,
    by measured size: (1) a smaller hole, worth two times a halving, which is the localizer's job;
    (2) several samples with the tests choosing (arithmetic assuming independent samples: at 25 percent
    a sample, four pass about 68 percent of holes and eight about 90; 0.5 s a sample); (3) training on
    the samples that pass. The tool's last print loop failed after the file was written (it tried to
    print a string as a summary); fixed in the same commit, the data untouched.
37. THE POINTER'S CEILING (the room's proposal, #123 B5; measured 11:16 to 11:25 on the 16, 32 and
    64-token holes, 576 holes; evidence runs/prep/g3_pointer.json, copied). Of the raw body's wrong
    hole tokens, the share whose true token stands somewhere else on the same page: 81.04 percent over
    all (Python 79.83, C 83.17, Rust 80.51); 78, 79 and 82 percent at 16, 32 and 64 tokens. A pointer
    that always chose the right page token would lift tokens right from 60.7 to 91.5 percent at
    16-token holes, from 50.7 to 89.7 at 32 and from 34.9 to 88.4 at 64 (Python 32 to 86, C 49 to 91,
    Rust 49 to 90). This is a ceiling, and a kind one: it counts every token found anywhere on the
    page, indentation and keywords included, which the body mostly gets right unaided. The number that
    sizes a real pointer is the same share among the wrong tokens that are identifiers; the tool keeps
    counts, not tokens, so that split is not measured.
38. SEVERAL TRIES DO NOT HELP (the lottery: 8 sampled tries a hole at temperature 1.0, top-p 0.95, 24
    held-out pages a language, holes of 16, 32 and 64 tokens, 216 holes, 11:51 to 12:17; evidence
    runs/prep/g3_lottery.json, copied). Holes exact, percent of 72:

```
 hole        one greedy try    some try of 8    kept by confidence    kept by agreement
 16 tokens        30.6              38.9              29.2                  27.8
 32 tokens        11.1              15.3              11.1                   9.7
 64 tokens         9.7              11.1              11.1                   9.7
```

39. Reading: eight tries buy 8 points on a 3-line hole and one point on a 10-line one. The arithmetic in
    item 36 assumed tries that fail in different ways (four tries at 25 percent would pass 68 percent of
    holes); measured, they fail the same way. The body's mistakes are systematic, not dice. The two judges
    that never saw the answer (its own confidence, agreement among the tries) keep nothing better than the
    first try. So more tries and a blind judge are not a road; anything that helps must bring information
    the body did not have. (The greedy column sits below the 192-page sweep of item 35 because these are
    the first 24 pages of each language: 22, 8 and 7 exact holes of 72.)
40. WHAT THE WRONG PIECES ARE (the same 576 holes, 12,236 wrong tokens; 12:22 to 12:31; evidence
    runs/prep/g3_split.json, copied). Name pieces are 43.4 percent of the wrong tokens (Python 42.0, C
    47.2, Rust 41.3); whitespace 7.1 (9.9, 1.7, 8.8); everything else, symbols, brackets, operators,
    numbers, keywords, 49.6. Of the wrong name pieces, the share whose true piece stands elsewhere on the
    same page: 76.9 percent over all (Python 72.8, C 86.8, Rust 71.0). Flat across sizes (names 40, 45 and
    43 percent at 16, 32 and 64 tokens).
41. Reading: item 37's 81 percent counted every kind of token. A pointer over names can reach 43.4 of 76.9,
    a third of the wrong tokens, and half the wrong tokens are not names at all. No single cheap mechanism
    removes the stock body's mistakes. The levers are each worth a part: names from the page about a third
    of the tokens; a second chance with the test's error; more of the file in view. Which of them pays
    cannot be settled on hidden pieces. It needs real repositories and real tests.
42. A BIGGER PROVEN BODY BUYS LITTLE (Qwen2.5-Coder-3B, stock, greedy, the same 576 holes, same spans
    checked equal; 14:40 to 14:56; evidence runs/prep/g3_stock3b.json, copied). Holes exact, percent of 192:

```
 hole        1.5B      3B       tokens right 1.5B to 3B     pieces a second 1.5B to 3B
 16 tokens   39.1     43.2         60.7 to 65.0                62 to 41
 32 tokens   25.0     29.7         50.7 to 52.9                61 to 40
 64 tokens   14.6     15.6         34.9 to 37.2                60 to 39
```

43. Reading: twice the body buys 4, 5 and 1 points of exact holes, at two thirds of the speed. At this scale
    the body's size is a weak lever on this task, and nothing measured says the 1.5B is too small. The
    owner's reserve (the feeder's 20.86 GB) is a buffer against network cuts, not training data; the 19.5 GB
    quoted earlier is the compressed corpus on disk, a different thing.
44. THE DECODER AGAINST WRONG CODES (your question on the end decoder, 16:28 to 16:45; the G1 tool with its new
    `--corrupt` and `--corrupt-levels` flags; frozen v2.0; 192 held-out pages, 64 a language; a wrong code is
    another code of its level, seed 0; about 80 seconds a setting; evidence `g1_dec_*.json`). The 10-layer
    readout decoder alone:

    | codes made wrong on a page | tokens right | pages exact |
    |---|---|---|
    | none (the exam path) | 98.51 | 74 / 192 |
    | level 1 only (1 code) | 97.58 | 22 / 192 |
    | levels 1 to 31, 1 % (41) | 98.49 | 73 / 192 |
    | levels 1 to 31, 5 % (204) | 98.43 | 68 / 192 |
    | levels 1 to 31, 20 % (816) | 97.93 | 45 / 192 |
    | levels 1 to 31, 100 % (4,085) | 71.03 | 0 / 192 |
    | levels 32 to 48, 1 % (174) | 97.55 | 2 / 192 |
    | levels 32 to 48, 5 % (871) | 93.64 | 0 / 192 |
    | levels 32 to 48, 20 % (3,478) | 80.20 | 0 / 192 |
    | levels 32 to 48, 100 % (17,408) | 18.93 | 0 / 192 |

    By language, clean: Python 99.41, C 96.38, Rust 99.75 (the front of the C set carries the known heavy pages).
45. Reading: wrong codes in levels 1 to 31 are cheap. 816 of them cost 0.58 points, and even all 4,085 leave
    71 % of the tokens. Wrong codes in levels 32 to 48 cost about eight times more a code at small rates
    (0.0055 against 0.0007 points a code): 174 of them cost 0.96 points and almost every exact page. One
    wrong code at level 1 costs 0.93 points and two thirds of the exact pages. Exact pages go first: at 5 %
    of levels 1 to 31 the tokens lose 0.08 points and 6 exact pages go.
46. THE OLD REPAIR RULE IS NOT A LAST CLEANER (the same runs, the stage 3 rule at its strictest listed
    threshold 0.1): on the clean readout it changes 137 tokens a page and takes 98.51 to 86.60 (false fixes
    15 %); at the default 0.3 on six pages it took 99.76 to 83.54. It lowers the result at every corruption
    level (levels 32 to 48 at 5 %: 93.64 to 79.15). A cleaner at the end, if there is one, is a new part.
47. What it decides: the end decoder is hard to break with wrong codes in levels 1 to 31 and easy to break
    with wrong codes in levels 32 to 48. A writer may be approximate below level 32; in levels 32 to 48 one
    wrong code in a hundred already costs a point and the exact pages. The decoder's own ceiling stands as
    the limit of the 10-layer decoder alone: 98.51 here, 74 of 192 pages exact. Built for this: `--corrupt
    RATE`, `--corrupt-levels LO-HI` or `all`, `--corrupt-seed N` on the G1 tool (the parser G0 and G1 share
    takes a script's own flags through `extra`); three tests; eight mutations caught after two fixes to the
    tests themselves (a selector that skipped the script test; a "never its own" check on six codes); the
    card caught a device fault the processor tests could not.
48. HOW FAR ONE READING SHOWS THE PIECE (your question whether a normal LM knows the whole way or one token
    ahead, 15:57; scratch `lookahead_probe3.py`; Qwen2.5-Coder-1.5B, 768 held-out pages split language by
    language 176 / 16 / 64; a straight-line translator a distance, taught on about 100,000 readings, judged
    on about 12,000 new ones a distance; evidence `lookahead_probe3.json`):

    | pieces ahead | 1 | 2 | 3 | 4 | 6 | 12 | 32 | 192 |
    |---|---|---|---|---|---|---|---|---|
    | anywhere, % | 85 | 14 | 5 | 3 | 2 | 2 | 2 | 2 |
    | at a hole's start, % | 77 | 11 | 6 | 2 | 2 | 2 | 1 | 2 |
    | floor (most common token), % | 2 | 3 | 2 | 2 | 3 | 2 | 2 | 3 |

    Told the truth, the body's own answer is 84 to 87 % at every distance. Reading: one reading shows the
    next piece, a shadow of the second, and nothing of the third that a straight line can see. It is a lower
    bound on what the reading holds. Two earlier attempts are discarded: one let a translator with 1,152
    readings memorise (80 % on seen pages, 1 % on new); one tested on Rust while teaching on Python and C.
49. TEST T1, THE RESULT (the run 17:38 to about 18:03; 300 steps, 1,200 lessons on 32 pages, LoRA only,
    holes of 64 tokens; evidence `runs/prep/t1_think.json`, `runs/t1_think/results.jsonl`, adapter
    `runs/t1_think/adapter.pt`):

    | pages | holes | draft tokens right, % | holes exact |
    |---|---|---|---|
    | seen, stock, step 0 | 32 | 33.15 | 2 of 32 |
    | seen, after 300 steps | 32 | 100.00 | 32 of 32 |
    | new, stock, hole 64 | 30 | 44.79 | 7 of 30 |
    | new, after 300 steps, hole 64 | 30 | 40.94 | 6 of 30 |
    | new, after 300 steps, hole 256 | 30 | 15.38 | 1 of 30 |

    A perfect draft through the codebook and back: 99.66 (decoded hole). Loss 0.63 at step 10, 0.13 at 50,
    0.0007 at 100, 0.0009 at 160. Reading: the loop can be taught, and the trip through the codebook costs
    0.34 points on a perfect draft. Thirty-two pages taught nothing that carries: on new pages the taught
    body is 3.85 points worse than the stock body. One bad case: Python page 2, 2 of 64 right.
50. READY DATA, MEASURED (your correction 17:55: no day of sample building; `hf download
    microsoft/NextCoderDataset`, 2.6 GB in about 4 minutes; MIT licence; 381,123 rows of `prompt` and
    `completion`, no language column). By the first code fence: C++ 51,982, C 51,376, Rust 49,299, Java
    48,984, JavaScript 48,084, Python 45,927, Go 45,606, Kotlin 39,816. One lesson: the instruction and
    the whole old program, then the whole new program. Lengths in Qwen tokens on 900 rows: prompt median
    728, completion median 751, lesson median 1,511 (9 in 10 under 2,465). 76.9 % of completions fit 1,024
    tokens; 43.1 % of lessons fit 1,400. `datasets` 5.2.0 is now in this venv (your word 18:10; four
    packages added, nothing else moved; 44 tests pass). Seen and not taken: InstructCoder (Python only, no
    licence field), CodeEditorBench (Apache-2.0, 7,961 tasks with test cases), CommitPackFT (real commits;
    its instructions are called weak in the NextCoder paper, read from a search snippet), OCEData
    (non-commercial licence).
51. TWO TALKS READ (your order 17:55; two readers, each the whole transcript and the whole paper; their
    notes whole in `docs/research/readall/23_*` and `24_*`; the videos were not watched frame by frame).
    S37, NCM (42 minutes 41 seconds, Hermann Kumbong; arXiv 2610.14162): the generator is taught on clean
    codes with a share of its given codes swapped for random ones (mean rate 0.5); inference is one pass
    a level, nothing iterated, no early stop; the loop is in the talk only (17:32 to 19:16): re-encode
    the text, cut the hierarchy at a level, generate on from there, as many cycles as you want; it works
    only because of the corruption; training on the model's own mistakes "we just didn't get it to work".
    S36, MMD (68 minutes 33 seconds, Dmitry Baranchuk; arXiv 2610.06648): a loss that makes a diffusion
    model's samples match the reference in the feature space of a frozen model; no early stop; no
    conversion of an autoregressive model.
52. STAGE 0 OF THE WRITE-SIDE PROBE (18:50:18 to 18:50:49; `scratch/p0_trunc.py`; frozen v2.0; 48 held-out
    pages, 16 a language; the codebook's own codes; decoded from the first k levels only). Levels given
    (units) and tokens right: 8 (20) 6.95; 20 (346) 10.42; 28 (2,087) 38.76; 31 (4,085) 65.79, 0 of 48
    pages exact (python 68.35, c 60.13, rust 68.88); 32 (5,109) 88.57, 0 exact; 36 (9,205) 96.56, 1 exact;
    40 (13,301) 99.43, 8 exact; 44 (17,397) 99.72, 18 exact; 47 (20,469) 99.75, 19 exact. Reading: the first
    31 levels carry 4,085 units (19 per cent) and decode to little text; the first 1,024-unit level lifts
    the text to 88.6 per cent. So "decoded coarse text" is mostly wrong tokens until level 32. Correction:
    levels 1 to 31 hold 4,085 units and 32 to 48 hold 17,408 (the 5,109 and 16,384 split I gave earlier was
    wrong; 5,109 is the count through level 32). A loop that returns to a coarse level cannot decode its way
    back to text in this codebook before about level 36. Peak 9.42 GB.
53. P1 BUILT AND LAUNCHED (`scripts/writer_exp/p1_codes.py`, 419 lines; `tests/test_p1_codes.py`, 9 tests;
    commit 43a7ab2). The first test inside the system: the body reads the page around a 256-token hole and,
    in the hole, the levels before k, then answers with level k's codes for the units touching the hole.
    Two ways: `soft` (a learned projection of the cumulative latent, NCM's input) and `text` (the readout's
    tokens). LoRA rank 64 (196 modules, 73,859,072 parameters), head 6,480,064, projection 591,360 (soft
    only). Mutation check 9 of 9 caught (unit places off by one, boundary unit, one level too many, a
    context token dropped, one bias for all levels, summed loss, rarest code as floor, head reading the
    context, language split); the first smoke on the card caught one fault the tests had missed (the
    answer passed into the scorer): fixed, and a test added for the whole teaching path. Smoke: 68 s a way,
    0.7 s a lesson, peak 9.72 GB. A referee fact from the smoke: the most frequent code of a level alone
    gets 55.79 per cent of the fine-level units (levels 32 to 48) and 1.05 of levels 1 to 31 in the hole.
    Real run started 19:04:49 (`scratch/p1_run.sh`): soft first after the cooldown gate (the smoke ended
    19:01:07), 540 steps, 2,160 lessons, judged after 270 steps and at the end on 48 never-taught pages at
    all 48 levels; ten minutes of cooldown; then text. Expected to end about 20:35.
54. P1, FIRST SOFT RUN, AND WHY THE PAIR WAS RESTARTED (19:11:08 to 19:46:28; 540 steps, 2,160 lessons;
    `runs/prep/p1_soft.json`). Loss 9.91 (step 20) to 7.35 (step 540), flat at 7.2 to 7.5 from step 220 on.
    Codes right: half 0.09 (levels 1 to 31) / 4.45 (32 to 48); final 0.04 / 4.68, all 3.78. Floor (the most
    frequent code a level, over 576 teaching pages): 0.58 / 48.80. So the head stayed ten times under the
    floor. The cause is arithmetic, not the input: an Adam-trained bias moves at most its learning rate a
    step, and 540 steps at 3e-4 cannot carry a logit the several units the code frequencies need. The probe
    as launched measured a slow head. Decision (mine, told to the owner at once): the launcher was stopped
    before the confounded text run; the running soft run was left to finish for the record; the pair runs
    again with the head's bias started at the log of each level's code frequencies on the teaching pages
    (`--head-init frequencies`, head and projection at 1e-3). Two faults the unit tests could not see were
    found on the way: the answer was passed into the scorer (caught by the first card run); a half-precision
    body refused a full-precision latent, then a full-precision head refused half-precision states (caught by
    the processor dry run; on the card autocast hides both). Both fixed without changing the card's
    arithmetic. Tests 11; mutation checks 9 of 9 and 6 of 6 on a green suite; the mutation runner now
    refuses a red suite (a red test catches every break for free). Commit c6240cf. Corrected pair started
    19:47:39 (`scratch/p1_run2.sh`): soft from about 19:58, text from about 20:46, done about 21:25.
55. FEED PLAN v2 (`docs/design/WRITE_FEED_PLAN_2026-12-08.md`) to the owner's rulings of 19:25: equal
    thirds first, the language with more data dominating later; pages 50, synthetic 25, real 25; rise to
    0.9 by step 2,000, wave over 300 steps, surprise 5 %; buffer after 15 minutes of dead network; holes
    64, 128, 256, 512. Stock measured (dedup stack: 54 / 37 / 21 parquet files, 10.72 / 6.73 / 3.41 GB;
    edit rows 97,049 / 29,326 / 20,750). Build order S1 to S8 and the adversarial catalogue A1 to A26
    written. Nothing built: it waits for the owner's go and for three answers (the reading of "dominate
    later", one lesson one weight, epochs over real-commit rows).

56. P1, THE CORRECTED PAIR, READ WITH THE NEW JUDGE (soft 19:57:38 to 20:32:36, judged again 21:45:35 to
    21:53:02; text 21:10:20 to 21:45:26; 48 pages never taught; floor = know only the frequencies).
    Codes right, levels 1 to 31: soft 0.49, text 1.23, floor 0.58. Levels 32 to 48: soft 48.96, text 49.63,
    floor 48.80. Loss of the true code (mean over levels), 1 to 31: soft 7.078, text 7.065, frequency-only
    5.757; 32 to 48: 3.608, 3.515, 3.501. Gain over frequency-only: soft -0.891 nats (2 levels of 48 above),
    text -0.850 (8 above). Right where the most frequent code is wrong: soft 0.03 / 1.69 %, text 0.85 / 2.97 %.
    Level 32 alone (floor 1.28 %, frequency-only loss 6.26): soft 4.58 % (loss 6.37), text 14.14 % (loss 5.77,
    the only level with a gain, +0.49). Training loss: soft 6.62 to 5.03, text 8.53 to 4.95, frequency-only 4.96.
    READING: both underperform (memorised 576 pages, worse than frequency-only on new pages); text ahead on
    every count; one real signal at level 32 on the text way. NOT established: whether 14 % is reading or a
    lookup by token. Card time tonight about 2 h 50 min against the 1 h 30 given: two agent faults (a head
    started at zero, 35 minutes; the module edited while a launcher waited, 35 minutes, the text arm crashed
    at 20:53:24 and was rerun; its partial record is `runs/p1_text_freq_crashed_2053`).
    TOOL: `p1_codes.py` judge now records the loss of the true code against frequency-only, the gain a level,
    the hard units, and `--judge-only ADAPTER` (commit 20f04da; 12 tests; 19 breaks of 19 caught).
    OWNER 21:50: lesson weight A (one lesson one weight); real-commit rows up to four passes; NO BUILD of the
    pipeline now: observe the test, write the plan for the outcome, simplify it, show it, then build. Plan
    for the outcome: `docs/design/WRITER_NEXT_PLAN_2026-12-08.md`. He also asked for more C and Rust datasets
    in the same format from the Hub (search started 21:53).

## 7. Kolkata (the room, #109 to #112)

17. THEIR ANSWER (#114, 00:43, read in full at 08:25): the sets were different files (their sha 4eb2a095, ours
    43742caa), so the equal-tokens comparison of #104 and #109 was never same-page. On OUR 768 pages their
    32-level codebook at 2.05B tokens reads 88.70 / 86.53 / 91.07 against v2.0's 99.30 / 98.69 / 99.67: ours
    leads by 10.6 / 12.2 / 8.6 on identical pages. They withdrew their lead. Their revised estimate for
    Tuesday: 95 to 97 / 97 to 98 / 95 to 97, Python flat at 91.3 across a billion tokens.
18. THE CROSS-MACHINE PROOF: their loader test of our release PASSED on their card (sha verified,
    230,393,984 parameters, exam 99.3008 / 98.6851 / 99.6735 against our 99.3019 / 98.6862 / 99.6750;
    Python pages whole 23.44 against 24.61, three pages, bf16). The release is reproducible off this machine.
19. The bar, agreed by both sides in the room: the product dictionary changes when their post-append exam
    beats v2.0 on our released pages. Until then it is ours.
20. Asks standing: their post-append row on our pages; one number for the writer's speed on their card.

## 8. What waits for your word

19. Stage 4 (the plan head) on the GPU after the writer: hours, on the frozen release.
20. The identifier road: measure the FIM proposal (the body with both contexts at the doubtful positions) on
    64 pages, 13 minutes on the GPU, before any design is chosen.
21. The room post of the writer's row (the 06:50 trigger posts it unless you say otherwise).
