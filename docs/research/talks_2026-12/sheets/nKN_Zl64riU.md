# Sheet: nKN_Zl64riU

STATE: complete. Transcript read whole (1,133 lines); paper read end to end as PDF text (paper.txt lines 1-1528, incl. Apps A-F). Talk pins are timestamps "12:34"; paper pins are "paper.txt line N", tables, or sections. Where talk and paper disagree, the paper wins and the mismatch is listed in section 15.

## 1. The talk
1. Id: nKN_Zl64riU. Title as YouTube prints: "Classical Energies Learn to Reason 1000x Faster than Looped Models". Channel: Ben Hoover.
2. Speaker as heard: Ben Hoover, "my first work here at Prefrontal with James Whittington and an intern named Hugh Blaney" (0:30-2:45). Paper prints the name as Hugh Blayney (paper.txt line 5).
3. Length: last transcript timestamp 36:35. Upload date: not stated in transcript.

## 2. The paper
1. Title: "Classical Energies Learn to Reason 1,000× Faster than Looped Models".
2. Authors: Benjamin Hoover, Hugh Blayney, James C. R. Whittington — Prefrontal, London (paper.txt lines 5, 54).
3. arXiv:2611.17309. v1 12 Nov 2026; v3 4 Dec 2026 (checked on the abstract page https://arxiv.org/abs/2611.17309). Venue: arXiv preprint, cs.AI.
4. How read: PDF fetched with curl from https://arxiv.org/pdf/2611.17309 → papers/2611.17309.pdf → `pdftotext -layout` → papers/2611.17309.txt, read end to end, lines 1-1528 (through Appendix F and references).
5. Identity check (step D): abstract-page title and authors match the PDF's title block and the citation the repo prints (arXiv 2611.17309). Code: github.com/Prefrontal-AI/CRAM (paper.txt line 858).
6. Note: papers/ also holds 2610.14162 from another task; not touched.

## 3. The idea in plain words
1. Looped models re-apply one network many times; training needs backprop through 16+ steps and takes hours.
2. CRAM instead learns a tiny explicit energy (a Hopfield-Tank-style pairwise cost over answer cells) from solved puzzles only.
3. Training is pseudolikelihood: pull down the energy of true solutions, push it up on single-cell corruptions of them. No loop is unrolled during training.
4. Inference is noisy single-cell search (focused Gibbs) that descends the energy; several parallel chains run at once.
5. A stopping threshold fitted from training solutions ends the search; the energy also makes compute adapt to difficulty.

## 4. TRAINING
1. Objective (Eq. 5, paper.txt 1155-1162): J_PL = E(x) + (1/|F|) Σ_i log Σ_a exp[−E(x_i←a)] — the energy of the labeled solution plus the log-sum-exp of its single-cell changes; F = cells the input leaves free. Each conditional is an exact softmax (Eq. 6, 1177-1188); the approximation is replacing the joint likelihood with a sum of conditionals (1187-1188).
2. Corruption: single-cell changes of the TRUE solution. These are the negative samples (10:28-10:53 talk; Eq. 5). No model-drawn negatives in the headline results.
3. Self-conditioning: NO. Training never feeds the model its own predictions — the objective is evaluated only at labeled solutions and their corruptions, and no gradient flows through any relaxation (paper.txt 225-227, 1196-1197). Teacher-forcing style. Contrast FRM, which "self-conditions the model to be a fixed point at the correct answer" (talk 19:19-19:24).
4. Recipes (Table 5, paper.txt 941-962): Sudoku-Extreme — 1,000 training rows, PL + L1 (λ=3.33e-4), 32 full-batch updates, learning rate 540; Maze-Unique — 1,000 rows, 20 updates of batch 64, lr 1; N-Queens 4,000 updates; graph coloring 1,024 (256). All fits: zero init, SGD momentum 0.5, cosine schedule (304-305, 942).
5. Priors (Table 1, 235-249): Sudoku gets digit augmentation only ("the cells are opaque indices", 936-937); Maze gets locality + translation invariance (3×3 window of shared 2×2 costs); N-Queens relative position only; graph coloring none. "In no task is the energy told the rules of a puzzle" (294).
6. Twelve objectives compared (Table 6, 1208-1224; Table 7, 1280-1293). On Sudoku, T99 (time to 99% dev): PL 50 ms, masked PL 198 ms, min probability flow 225 ms, denoising score matching 1.6 s, contrastive Hebbian 348 ms, one-step BPTT 4.6 s, tBPTT(5) 2.9 min, CD 33.7 s, persistent CD 30.2 s; full BPTT, EqProp, implicit differentiation never reach 99% — full BPTT solves 48.82±3.73% after 3,840,000 updates ≈ 5 h (1293, 1297). On Maze-Unique EVERY method solves every test maze (1251).

## 5. INFERENCE
1. Search = focused Gibbs (206-209): pick a uniformly random free cell whose local energy exceeds its training-solution mean by >0.45h̄ (any free cell if none), sample its value from its belief (975-977). Temperature falls geometrically 0.40h̄→0.31h̄ over 524,288 moves, then restarts (978). Cached fields recomputed exactly every 4,096 moves (978-979).
2. Parallelism: 4 independent chains per Sudoku puzzle (Table 1; 873-874); N chains (1 or 20) for N-Queens/graph coloring; Maze-Unique: 1 chain, zero-temperature single-cell moves from an all-open board, stopping at a fixed point ≤290 moves (995-997) — which is exactly dead-end filling.
3. Early stop (yes, central): stop the whole search at the first board of ANY chain with energy ≤ τ + 1e-3, where τ = the highest energy of a training solution of that split (979-980, Table 5); otherwise return the lowest-energy board at the flop budget (6.3e11 for Sudoku). Threshold tuned on development puzzles (981-982).
4. Adaptivity: median compute grows 22× from the easiest to the hardest difficulty bin, at no accuracy loss (433-435, Fig 3a).

## 6. THE LOOP
1. Yes: repeated single-cell Gibbs passes until the stop test fires.
2. NEW on each pass: a freshly sampled cell value and the random choice of which cell to touch (975-977). No new observations enter; no output is fed through a network and re-trained. The loop exists only at inference.
3. Proven: deterministic continuous-time descent never increases the energy, dE/dt ≤ 0 (Eq. 10, App. E, 1350-1356). The paper itself bounds the claim: it "does not show convergence to a unique minimum, rule out saddles, or say that a minimum is a correct solution. Discrete steps and finite precision need their own analysis" (1356-1358).
4. Measured about the loop: compute follows difficulty (22×, 433-435); the stop test never fires on a wrong board (Table 4); 51 of 1,238,358 Sudoku searches reached the budget (982-983).

## 7. EARLY ERRORS
1. Repair is by noise and redundancy: chains are noisy, so they "escape spurious local minima" (Fig. 1 caption, 86-87; 205-206), and 4 chains run independently with the best board winning.
2. No controlled repair study (corrupt the input, measure final accuracy) appears in the paper — not stated.
3. Related failure the paper does report: in the low-data regime CRAM "converged to many incorrect solutions" (509-510).

## 8. COST
1. Parameters (Table 2, 274-275; Table 3): learned CRAM 7.7K (Sudoku), 18 (Maze), 113/181 (N-Queens 8×8/10×10), 869/475 (graph coloring 8/10 vertices). Hand-set energies: 1, 3, 2, 1 unique weight values (Fig. 5, 1065-1097). Available Sudoku parameters 263,169 (967-968).
2. Training cost: 42 ms (Sudoku) and 132 ms (Maze) wall-clock on one H200, warm = median of seven fits (Table 2; App. C.2, 913-918). Baselines: 1.2-23.2 h. Updates: 32 (Sudoku), 20 (Maze) — Table 5.
3. Hardware honesty: every experiment on one NVIDIA H200 on a shared cluster; CRAM reported warm because its one-time start-up (0.2-0.9 s) would dominate; baselines cold, start-up ≤2.2-3.5% of fit (App. B 850-858; Discussion 555-559; App. C.2 913-923).
4. Inference: 2.02e9 FLOPs/puzzle (Sudoku), 8.37e5 (Maze) — Table 2. At matched best accuracy: 282× fewer FLOPs than EBR (1.9e9 vs 5.4e11), up to 128,000× fewer than EqR (371-373).
5. Tokens trained: not stated (the paper counts updates and FLOPs, not tokens). GPU-hours: not aggregated; only per-fit wall-clock. Money or joules: nowhere in the paper.

## 9. KEY NUMBERS (each with its pin)
1. 99.996% of 412,786 Sudoku-Extreme test puzzles; 100% of 1,000 Maze-Unique test mazes (abstract, paper.txt 23-24; Table 4, 836-846; test-split sizes, 865-866).
2. Training: 42 ms / 132 ms on one GPU — "at least 1,000× faster than looped models" (abstract, 24-25; Table 2). Slowest baseline on Maze: GRAM 23.2 h (Table 2).
3. Inference: at each baseline's most accurate setting, CRAM uses 282× (EBR) to 128,000× (EqR) fewer FLOPs (371-372); vs EBR at 99.86%: 1.9e9 vs 5.4e11 FLOPs/puzzle (372-373).
4. Baselines, Sudoku / Maze accuracy (Table 2, 267-273): HRM 54.62±4.18 / 39.97±33.90; TRM 85.73±0.74 / 92.23±13.37; GRAM 96.10† / 98.63±1.31; EqR 99.49±0.14 / 93.00†; FRM 99.13±0.29 / 97.27±2.80; TRMP 99.87±0.08 / 99.23±0.31; EBR 99.85±0.05 / 89.80±6.35.
5. Wrong early stops, Sudoku (Table 4, 840-846): HRM 0.62%, TRM 2.37%, EqR 1.61%, TRMP 0.05%, EBR 0.21%; CRAM 0.00%. Maze: TRM 3.54% worst; EBR has no stopping rule there; CRAM 0.00%.
6. Objectives (Table 7, 1282-1293): PL reaches 99% dev in 50 ms; full BPTT never does — 48.82% test after ~5 h.
7. Data efficiency (504-508): 30 unique puzzles (CRAM) vs 700 (EBR) to reach 98%; each puzzle augmented 99× (1128-1129).
8. Hand-set energies (511-514, 562-564): 1 unique weight solves every Sudoku test puzzle; 3 values every maze; up to 19× fewer inference FLOPs than learned CRAM.
9. Difficulty scaling (433-435): median compute grows 22× easiest→hardest bin (bins 0…64+, Fig 3a).
10. Maze-Hard extension (App. F, Table 8, 1332-1346): CRAM+z, 29 learned parameters, 99.9% (999/1,000, each of 3 runs), <30 s training; baselines: HRM 74.5, TRM 85.3, EBR 88.3.
11. EqR was scored on the first 10,000 Sudoku test puzzles; the full set "would take about 10^5 GPU-hours per seed" (1110-1111).

## 10. JUDGING
1. Metric: exact match of the full solved board on the official test splits (412,786 / 1,000 / N-Queens rows / GC graphs — 865-866); mean ± stdev over 3 training seeds (863-864).
2. Judge: none needed and none used — answers are checked by the puzzle's rules; N-Queens/graph coloring also report Cov@20 diversity and conflict counts (Table 3, 387-425). No LLM judge anywhere.
3. Metric misjudging, flagged by the authors themselves: hand-set CRAM energies with 1-3 unique weights solve EVERY test puzzle of every benchmark (511-514, Table 2 gray rows), so "a high score on these benchmarks only shows that a model has learned a few pairwise rules" (515-517); the abstract's own second conclusion is that these puzzles "may not assess scalability" (28-30).
4. Scoring hygiene: baselines retrained with authors' code; published accuracies shown (dagger) where reproduction fell >2 points below — GRAM 93.61 vs 96.1 published; EqR's repo config gave 100/99.6/0% across seeds; TRM/HRM 10×10 N-Queens 6.90/22.72 vs published 17.5/37.8 (864-870, 1112-1118). EqR scored on a 10,000-puzzle subset (1110). CRAM tuned temperatures and threshold on 10,000 dev puzzles drawn from the TEST split (936) — the remaining 412,786 are untouched, but the dev set is not from a separate pool.

## 11. LIMITATIONS (stated by the authors)
1. The benchmarks are trivially solvable — a hand-set 1-parameter energy gets 100% (562-564); high accuracy does not indicate scalability (28-30, 562-565).
2. Plain CRAM solves ZERO Maze-Hard test mazes (1373-1375); the CRAM+z fix needs foreknowledge of the task ("distance to the goal"), with 11 extra parameters, and is not extensible (1365-1378, 568-570).
3. "CRAM's simple energy on its own would struggle to learn more complex reasoning tasks like ARC-AGI" (109-111).
4. Theory gaps: dE/dt ≤ 0 does not prove convergence, exclude saddles, or guarantee the minimum is correct; discrete steps and finite precision unanalyzed (1356-1358); a small PL loss does not guarantee every cell prefers its label (1359-1361); focused Gibbs can pass through higher-energy boards and can stop before reaching a local minimum (1362-1363).
5. Maze-Unique quirk: the empty board has LOWER energy than the solution on every dev maze, so the all-open start is required and exact solvers like toulbar2 fail (997-999).
6. Low-data regime: CRAM converged to many incorrect solutions (509-510). All three CRAM+z runs fail on the same Maze-Hard maze (a 6-cell dead end stays on, 1516-1519).
7. Timing caveats: warm-vs-cold asymmetry, shared cluster wall-clock (555-559, 913-923). N-Queens 10×10 recipe "a choice made after seeing the test results" (1019-1020).

## 12. FOR OUR DESIGN
1. Verdict: UNTESTED for the whole claim — with the early-stop half strongly supported by the paper's mechanism, and the new-information half actively at odds with how CRAM works.
2. The claim's first half (a loop whose every turn brings NEW information improves a code model): CRAM's turns bring only a fresh random cell sample plus noise (975-977); no new evidence enters, and nothing accumulates. Stronger, the paper's cleanest result cuts AGAINST training through a loop: every objective that differentiates through the loop fails or is slow (full BPTT 48.82% after 5 h, Table 7), while training with NO loop (PL, 50 ms) is best. The loop helped as an inference-time search only. That says: in our level-by-level codebook writer, the profitable analogue is not training the body through repeated turns, but adding a cheap calibrated acceptance test around an inference loop.
3. The claim's second half (stop early when confident): SUPPORTED as a mechanism, with a twist. CRAM does not use the model's own confidence (halting heads) — those are wrong on 0.05-3.54% of halted puzzles (Table 4, 840-846) — it uses an ABSOLUTE energy threshold τ fitted from true training solutions (979-980) plus a few parallel chains, and never stops wrong (846). This maps directly onto our fact 6: our body's confidence cannot pick better drafts among 25 redraws, but a threshold calibrated against the teacher's true code paths is exactly the CRAM alternative. Pins: paper.txt 979-980, 846; talk 26:00-26:36.
4. Caveats before import: (a) every CRAM number is measured at ceiling on puzzles a 1-parameter energy solves exactly (562-564), so the margin over baselines says little about transfer to our harder pages; (b) "reasoning" here is grid constraint satisfaction — the paper contains no code, no language, no autoregressive baseline of any kind; (c) our failure mode differs: our argmax walk (20.28) already beats all 25 redraws (16.15, our fact 5), which CRAM never faces because its random starts are far worse than its solutions.
5. Bottom line: the paper supports "loop + calibrated early stop" as an inference-time scaffold around a fixed model, and rejects "train through the loop". Whether each of our turns can bring genuinely new information (e.g., teacher codes for coarse levels as evidence for fine levels — our fact 4) is not tested by this paper.

## 13. THE CHEAPEST TEST (ours: no training, ≤1 h on the 12 GB card)
1. Score: define E(path) = −Σ_levels log p_head(true code | context) over the codes the body writes for levels 28→40 on a page. This is the same shape as CRAM's energy: one number per candidate solution.
2. Calibrate: on ~200 held-out pages, compute E at the teacher's true code path; set τ = max over pages + small tolerance (mirror of paper.txt 979-980; we already store teacher codes — our fact 3).
3. Search: rerun our existing 25-redraw loop (our fact 5); accept the first redraw whose whole-page E ≤ τ; if none, keep the lowest-E redraw (mirror of 979-981). Also record E of the argmax walk.
4. Read-out: answer-key accuracy of threshold-stopped selection vs the one-argmax-walk baseline (20.28) and vs oracle best-of-25 (16.15; our fact 5); plus mean number of draws before stopping (early-stop benefit).
5. Success/falsification: if E-threshold selection beats 20.28 and stops early on easy pages, the CRAM stop mechanism transfers; if it picks redraws no better than the body's confidence did (our fact 6), record that CRAM's calibration does not survive our setting. Cost: inference passes on an existing checkpoint only; well under an hour.

## 14. QUOTES (verbatim, ≤25 words, each with its pin)
1. "It's 1,000 times faster in training" — talk 4:11.
2. "there is no inference or reasoning trajectory you need to back propagate through" — talk 9:07.
3. "I am only ever training the basin and the rim of the basin" — talk 14:16.
4. "we are five orders of magnitude faster at inference time than EQR, two orders of magnitude than EBR" — talk 22:01.
5. "less than 1000 parameters to learn all of these tasks" — talk 24:16 (paper says 7.7K for Sudoku, Table 2).
6. "these benchmarks are just too easy to test um techniques that scale" — talk 36:23.
7. "CRAM never returns a wrong answer, it only 'misses'" — paper.txt 374-375.
8. "only CRAM never stops at an incorrect board" — paper.txt 828-829.
9. "solves 99.996% of Sudoku-Extreme and 100% of Maze-Unique test puzzles after 42 ms and 132 ms of training on one GPU" — paper.txt 23-24.
10. "using only 30 unique puzzles to EBR's 700" — paper.txt 507-508.
11. "high accuracy on these logic benchmarks therefore does not indicate that a model can scale to harder tasks such as ARC-AGI-1" — paper.txt 562-565.
12. "Full BPTT ... fails to solve more than 48.8% after 5 h of training" — paper.txt 502-503.
13. "In no task is the energy told the rules of a puzzle." — paper.txt 294.

## 15. NOT STATED / NOT READ / UNVERIFIED
1. Not stated anywhere in the paper: tokens trained; GPU-hours (only per-fit wall-clock); joules, watts, carbon, or money — the "1000x" counts training wall-clock seconds and inference FLOPs, nothing else; inference latency in seconds; any autoregressive text or code baseline.
2. Not read: the seven baseline papers (HRM 2506.21734, TRM 2510.04871, GRAM 2605.19376, EqR 2605.21488, FRM 2606.29150, TRMP 2610.18649, EBR 2611.08977 — known only as cited in this PDF); the CRAM repository code; figure-internal data beyond captions.
3. Verified talk→paper matches: 42 ms/132 ms; ≥1,000×; ~280×→282× vs EBR; HRM 54.62% Sudoku / 39.97±33.90 Maze / 27.0M / 1.2-7.1 h; TRM 2.5 h; 5 orders vs EqR; 512 dev puzzles; 4 chains; 30 vs 700 puzzles; hand-set 1/3/2/1 unique weights; 18 maze parameters; maze-hard ≈30 (29) parameters; ARC not solvable; 0.62/2.37 wrong halts (talk's "0.6%... 2.3%").
4. Talk numbers the paper CORRECTS (paper wins): "250,000 CRAM models per TRM run" (talk 22:46) → 2.5 h / 42 ms ≈ 214,000 (Table 2); talk's "215,000 times faster" (22:55) is the right one. "Less than 1000 parameters" (24:16) → 7.7K learned on Sudoku (Table 2). BPTT "110 s, never past 40-50%" (28:47-28:53) → Fig. 4: mean 27% at 245 s; 48.8% only after ~5 h. CD "~20 s to just over 99%" (28:59) → Table 7: T99 33.7 s. EQR "~100 tera flops" (24:47) → 2.11e14 = 211 TFLOPs (Table 2). EQR "1,000 randomly sampled subset" (21:46) → first 10,000 test puzzles (1110). "Within 0.5% above" dev energy (26:20) → τ + 1e-3 (Table 5). "Just over 10^9 flops at hardest" (27:17) → 22× growth across bins (434); Table 2 CRAM Sudoku mean 2.02e9.
5. Talk claim not in the paper: "on these four tasks pseudo likelihood works as well as the full contrastive divergence" (13:03-13:11) — Table 7 refines this: PL is fastest, CD reaches 99.99% but 600× slower; on Maze every method solves everything, so "as well" holds only in accuracy, not cost.
6. Unverified beyond the paper's own word: all baseline retrainings (the paper ran them itself); the 22× difficulty-scaling figure (read from caption/text, not raw data).
