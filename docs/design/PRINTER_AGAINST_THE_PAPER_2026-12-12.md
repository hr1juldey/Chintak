# The printer against the paper: what is here, what is missing

12 December 2026. Read by tool, line by line, before anything was built.

## The question

Does a trainer in this repo run the Next Concept Modeling paper's training recipe as written?
The owner's order: the printer follows the paper, and the gym follows the live gym plan, "to the letter".

## The answer in one sentence

No. The nearest trainer has the paper's SHAPE and none of the paper's TEACHING.

## The sources read

1. The paper's own text, tracked in the repo: `docs/research/lit/ncm_2610.14162v1.txt` (2,469 lines).
   Line numbers below are of this file.
2. The paper's verified read of 3 Dec: `docs/research/lit/ncm_verified_read.md`.
3. The reference code: `reference/ncm/models/next_concept.py`.
4. Our trainer: `scripts/writer_exp/predictor_train.py` (583 lines) and its network
   `scripts/writer_exp/predictor.py` (441 lines).
5. The four runs already made with it: `runs/predictor/{r1,r1b,r1g,r2}/summary.json`.

One limit, told plainly: the rows of the paper's Table 6 do not survive as text. Its numbers are
quoted from the verified read of 3 Dec, which read the table itself.

## What already matches the paper

1. Built from nothing. `CodePredictor` is made fresh, with no pretrained weight (`predictor.py:122-149`).
2. The head is the reference's distance form over the frozen codebook tables
   (`predictor.py:167-172`, the reference `next_concept.py:9-35`).
3. Attention stays inside one level. Every unit of a level sees every unit of that level
   (`predictor.py:15-18` of its own docstring). The paper: line 493 to 495.
4. Rotary positions that restart at zero in every level, base 100,000 (`predictor.py:42, 59`).
5. Levels talk only through the reconstruction. The input is the reconstruction of the lower levels
   plus a level embedding (`predictor.py:154-156`). The paper: `ncm_verified_read.md:26-29`.
6. Teacher forcing. The true codes of the lower levels are shown (`predictor.py:234-241`).
7. AdamW with betas 0.9 and 0.95 (`predictor_train.py:544`), clip 1.0 (`:336`), peak 3e-4 (`:75`),
   a fall to a tenth (`t1_think.py:92-97`). The paper: `ncm_verified_read.md:33-35`.
8. The codebook and the reader stay frozen.

## What is missing, against the paper

G1. WHAT IS ASKED. The paper asks all K levels and every code position with the same weight
    (Algorithm 1, lines 626 to 627; line 494; line 614: "With alpha = 0, all code positions have
    equal weight"). Ours asks the HOLE's units only, at 13 levels, 28 to 40
    (`predictor.py:256-265`: "a clear unit's code is never asked for"; `writer_train.py:76`;
    `predictor_train.py:335`). The coarse levels 1 to 27 are never asked at all.

G2. CODE CORRUPTION. The paper replaces a share of the conditioning codes by other codes of the
    same level, and keeps the true codes as labels (line 604 to 607; Algorithm 1, step 2, line 620;
    F.3, lines 1832 to 1837). The rate falls in a line across levels (line 1849 to 1850), with mean
    0.50 (`ncm_verified_read.md:35-37`). Ours has none: the conditioning is the clean teacher codes
    (`predictor.py:238`), and the trainer says so, "trains one small predictor on clean pages"
    (`predictor_train.py:4`).

G3. SIZE. The paper's generator is 12 blocks, width 768, 12 heads, 88 to 120M parameters
    (`ncm_verified_read.md:14-15`). Ours: 3,545,648 in rung 1 and 25,822,256 in rung 2
    (`predictor_train.py:51-52`; the four summaries).

G4. HOW MUCH IT IS TAUGHT. The paper: batch 256 to 2,048, 50,000 to 350,000 updates, 10.24M
    examples at its smallest (`ncm_verified_read.md:34-35`). Ours: 8 pages a step
    (`predictor_train.py:74`), 2,000 or 4,000 steps, which is 16,000 or 32,000 pages seen.

G5. THE DATA. Ours draws 6,240 clean pages from a local folder and holds out every 26th
    (`predictor_train.py:57, 71`). Not streamed. No broken code, no fill in the middle, no
    confused instruction.

G6. WEIGHT DECAY. The paper: 0.1. Ours: 0.0 (`predictor_train.py:544`).

G7. DROPOUT. The paper: 0.1. Ours: none, in the network or the blocks
    (`predictor.py:95-120, 127-149`).

G8. WARM-UP. The paper: 500 to 1,000 steps. Ours: 100 (`predictor_train.py:76`).

G9. COMPILE. The paper trains with torch.compile. Ours does not (no such call in either file).

G10. SOFT DECISIONS. The reference code builds the conditioning from the expected codebook
    embedding at every level, on by default (`next_concept.py:510-518, 733, 760-769`). Ours feeds
    its own best code, hard (`predictor.py:356-374`, `argmax` at `:367`).

G11. THE HEAD'S BIAS. The reference's head has no bias by default (`next_concept.py:10`). Ours adds
    a trainable bias for every code of every level (`predictor.py:143, 172`). Small, and told.

G12. ONE PASS. The paper predicts all levels in one forward pass (Algorithm 1, step 8). Ours calls
    the network once a level and sends each level's part backward at once for the card's memory
    (`predictor.py:274-291`). Under teacher forcing the gradients are the same. This differs in the
    letter, not in the math.

## The condition: one choice that is ours, not the paper's

The paper's conditional recipe is a PREFIX: the prompt's tokens, a prefix attention pattern
(lines 631 to 634). A hole has text on both its sides, so a prefix cannot see the right side.
Ours conditions on the frame, the encoder's reading of the page with the hole blanked
(`predictor.py:207-232`). That stays. It is the one place where the letter of the paper cannot do
our job.

## Arithmetic that follows from the codebook's own table

The level lengths are in the release's `config.json`: 1, 1, 2, 2, 2, 3, ... up to 1,024, and then
1,024 sixteen times.

1. A page holds 21,493 code positions: 5,109 in levels 1 to 32, and 16,384 in levels 33 to 48.
2. With the paper's default weight (every position the same) the fine levels carry 76.2 percent of
   the loss, and the sketch levels 1 to 32 carry 23.8 percent.
3. The coarsest levels 1 to 16 hold 139 positions a page, and levels 17 to 32 hold 4,970.
4. The paper also gives the other end: with alpha = 1 every level has the same weight (line 614).

## What the paper does not give

1. The two ends of the corruption line. It gives the shape (a line), the direction (falling across
   levels) and the mean (0.50). The ends are seen only in its figure.
2. The general rule for alpha between its two ends. It states the ends only.
3. The weight of a code position outside the hole, for a hole task. It has no hole task.

## What was measured, and what was not

1. Measured, on this card, with the small trainer: rung 1 takes 0.487 seconds a step of 8 pages,
   and rung 2 (25.8M) takes 1.684 seconds a step of 8 pages (the summaries).
2. Computed from that, NOT measured: at rung 2's pace a page costs about 0.21 seconds, so the
   paper's smallest teaching of 10.24M pages is about 25 days of card. The paper's model is
   larger, and a larger batch may cost less a page. The true number comes from the smoke of the
   new trainer, which measures pages a second at its own batch.

## Where the plan is

The trainer that follows the paper is planned task by task, test first, in
`~/.hermes/plans/2026-12-12_205701-chintak-printer-trainer.md`. Nothing of it is built.
