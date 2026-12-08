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
12. The design question has moved to identifiers: three roads, none measured yet (names through the body's
    own head with both contexts; a pointer over the page's identifier set at the write side; the span as the
    unit the product feels). The dictionary's doubt is the one usable piece: a per-position confidence with
    false-fix under 0.003, the mask for any later repair. The full sheet:
    docs/research/LOOP_GATE_2026-12-08.md.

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

17. Two candidate causes; the overfit test (one page, 240 steps) tells them apart, running from 08:20.
    a. Optimisation: the gradient norm was 24 to 35 against a clip of 1.0, so the first steps moved at
       1/25 of the nominal learning rate (it fell to 3.5 by the end, still clipped).
    b. The task: the dictionary's fine codes carry residual detail that the page outside the span does not
       determine. If so, the writer needs a signal that says WHAT to write (the plan, the body's own token
       head, or a diffusion head), not more steps.
    c. What the night rules out: "more steps" alone. Ten thousand steps is 85 hours and the held-out line
       was flat for 700.

## 6. Kolkata (the room, #109 to #112)

17. Their Stage-1 is at 1.935B tokens: 91.30 / 95.07 / 90.79 at 1.87B, Python flat since 0.93B. Ours at
    1.815B read 98.96 / 98.46 / 99.48 and at 2.256B 99.30 / 98.69 / 99.67: at equal tokens ours leads by
    7.7 / 3.4 / 8.7. The lead they had at 0.93B has turned. The writer therefore trains on our v2.0 tonight.
    Their estimate for Tuesday: 97 to 98 / 99 / 97, Python at risk. Their append-16 comes at Stage-1's end.
18. Asks standing: the sha256 of their eval_v2.npz (equal hashes make the comparison same-page), their loader's
    test of our release, their post-append row.

## 7. What waits for your word

19. Stage 4 (the plan head) on the GPU after the writer: hours, on the frozen release.
20. The identifier road: measure the FIM proposal (the body with both contexts at the doubtful positions) on
    64 pages, 13 minutes on the GPU, before any design is chosen.
21. The room post of the writer's row (the 06:50 trigger posts it unless you say otherwise).
