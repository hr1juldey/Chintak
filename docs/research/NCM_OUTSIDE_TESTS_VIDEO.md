# NCM outside tests: one creator's DGX Spark measurements

Source: YouTube `_87vrjxx1EE`, "Next Concept Models Explained: AI That Predicts Ideas, Not Words" (posted
2026-10-28, 14:44, transcript read whole on 2026-12-06). The same creator made `pqUwAFhHUIs`, "Reproducing
Next-Concept Modeling (NCM)", where a small NCM-style Sudoku model is trained from scratch. Every number in
section 1 is the creator's, measured on the paper's release models on a DGX Spark. Nothing here was reproduced
by us. Sections 2 and 3 are ours and the literature's.

## 1. What he found (his claims)

1. Speed against a same-size word-by-word model, same prompt, same output length: about 4x faster for one
   request (translation), about 2x for one request with a long prompt (news summary). At 64 requests at once
   the ordinary model wins (video description: 4 to 8x slower). His reasons: one request at a time is bound by
   reading the weights, so few passes win; a full batch is bound by arithmetic, and across all levels NCM works
   on about four times more positions than the words it writes; in the release code the whole prompt goes
   through the model again on every pass.
2. Nothing is readable before the last pass: the whole board is redrawn every pass, and early passes get even
   the given clues wrong before the board snaps into place. An answer cannot be streamed.
3. Sudoku: the paper's 86 percent held for him. He trained a diffusion model of the same size on the same
   puzzles: random-order filling about 25 percent; filling the most confident cell first, close to NCM; with
   more passes, 95 percent. His reading: the gap comes mostly from the order the cells are filled in; NCM has
   the coarse-to-fine order built in, the diffusion model needs the extra rule.
4. The paper's own tables: on translation and open writing the word-by-word model still reads better.
5. Names and numbers are sometimes swapped by the compressor (stated, no counts).
6. Every answer is written into a fixed-size box, so a one-line answer pays for every level.
7. Scale: the largest released model is under one billion parameters. Code: evaluation only, no training code,
   and the prompt-cache option is broken in his tests.

## 2. The literature on the Sudoku point (read as abstracts and summaries, 2026-12-06)

- `arXiv 2604.24832` (blockwise locality of masked diffusion): word-by-word models stay at 0 percent on Sudoku
  at every size up to 134 million parameters ("factorization curse": a wrong early cell cannot be taken back);
  masked diffusion reaches near 100 percent; its "Jigsaw" variant is confidence-guided planning.
- `arXiv 2610.29255` (hierarchical masked diffusion): levels defined by rounds of constraint propagation; at
  6 million parameters 71.69 percent of hard boards against 63.07 for flat masked diffusion. The levels are
  worth about 8.6 points as an ordering signal.
- `arXiv 2605.29123` ("the confidence shortcut"): confidence-first filling is also a failure mode where the
  order itself is the reasoning (zero exact match on addition under confidence decoding at every chain length
  tried). It helps where constraints are local and checkable, as in Sudoku.
- Harry Brown's solver notes: a model trained on easy puzzles learns deduction; hard puzzles need search.

## 3. Where we stand, by our own measurements

- Names: 77 / 87 / 81 percent of our exam errors (Python / C / Rust). Numbers: never wrong in reconstruction
  (0 per 1,000 in all three). Cause measured: the codebook's input table starts as noise and the rows of rare
  names barely move (16.6 to 20.1 after 1.28 billion tokens). Fix under test, not trained: `--body-tables`.
- Fixed box: our writer's box is 48-token windows, count in the header (1 to 16). Library functions (114,012
  parsed from 39 repos): median 46 tokens; 51.6 percent fit one window, 69.3 percent two, 75.9 percent three.
  The teacher's edits: median 49 tokens, half in one window. So half of the work pays the smallest box.
- Training code: ours exists and is the live run; item 1.7 does not bind us.

## 4. Reading (not a decision)

1. The advantage is a single-stream advantage. For one model on one card it holds; for many agents served
  together it does not, at these sizes. The prompt re-run per pass is an implementation cost to check in the
  release code; the extra positions are structural.
2. Order matters as much as architecture. A cheap test for the writer later: a second pass inside a level
  with most-confident-first filling (the self-conditioning arm already on the list, not started).
3. The context should be computed once per turn and reused across levels (the body), with only the levels
  written by the head. This is the owner's body-head split; his batch measurement is the reason.
4. Validation can only happen after the last level; the ruler "whole window exact" matches that reality.
