# Sheet: Hb5mCdy03n8

STATE: complete — transcript read whole (1,299 lines); paper fetched as PDF and read end to end as text (2,429 lines, sha256 708a029c…); authors' eval-only code read at the cited lines; our prior lit notes read and agreed with.

## 1. The talk
1. Id: Hb5mCdy03n8.
2. Title: "S37 | Next-Concept Modeling: Fast, Parallel Coarse-to-Fine Text Generation".
3. Channel: Discrete Diffusion Reading Group.
4. Speakers as heard: "Herman" (Hermann Kumbong, paper line 3) presenting; work "co-led by Herman and Ishan from Stanford" (0:15); Ishan = Ishan S. Khare (paper line 3).
5. Length: last caption timestamp 42:36.
6. Upload date: not stated in the transcript; not looked up (not required by the brief; treat as not found).

## 2. The paper
1. Title: "NCM: Next-Concept Modeling: Fast, Parallel Coarse-to-Fine Text Generation" (paper.txt lines 1-2).
2. Authors: Hermann Kumbong*, Ishan S. Khare*, Iddah Mlauzi, Andrew Woen, Charles Ding, E. Kelly Buchanan, Simran Arora†, Azalia Mirhoseini†, Christopher Ré†; Stanford CS, Stanford EE, Together AI (lines 3-17).
3. arXiv: 2610.14162v1 [cs.CL], submitted 9 Oct 2026 (line 10). Identity checked on the abstract page via web_search (title, authors, date all match).
4. Link: https://arxiv.org/abs/2610.14162; code github.com/HazyResearch/ncm (line 17).
5. How read: PDF fetched with curl to papers/2610.14162.pdf, `pdftotext -layout`; text read end to end, lines 1-2429. Its sha256 matches the copy our lit notes verified (ncm_verified_read.md header).
6. Our earlier notes read (naming them): ncm_verified_read.md (paper+repo second read; recipes with pins), ncm_level1_paper.md (identity, tokenizer/generator recipes, β=0.25 in released config, α default UNVERIFIED), ncm_repo_read.md (eval-only clone; released decode differs from paper), ncm_blog.md (blog mirrors the paper), ncm_level2_lineage_raw.txt, ncm_level3_citing_and_degradation.md, ncm_level4_agentic_code.md. Nothing below contradicts them.
7. Code read for this sheet (read-only clone reference/ncm): models/next_concept.py, utils/generation.py, config/eval/lm1b-medium.yaml; grep for cycle/re-encode loops.

## 3. The idea in plain words
1. A multiscale residual VQ-VAE encodes L tokens into K levels of discrete codes, coarse to fine; ℓ1 < … < ℓK = L (Eq. 3, line 536-538).
2. Level k holds the residual the earlier levels could not represent; partial sums ẑ(k) are partial reconstructions (Eq. 2/8, lines 518-521, 567-572).
3. Nested dropout forces every prefix of levels to reconstruct on its own (lines 577-582).
4. A transformer generates one level per step, all ℓk codes of the level in parallel, conditioned on the resized cumulative reconstruction ẑ(k−1) (Eq. 4-5, lines 541-551).
5. Text comes out by decoding the final ẑ(K) at all L positions at once (line 553-554).

## 4. TRAINING (exact; transcript + paper + code)
1. Two stages, tokenizer first, then frozen while the generator trains (line 494-496; 1375-1376).
2. Tokenizer objective (Eq. 9, line 585): reconstruction cross-entropy at a sampled nested-dropout cutoff + β·commitment MSE + codebook MSE; straight-through estimator (line 591); codebooks by EMA (Table 5 line 1410; ncm_level1_paper.md adds β=0.25 from released config).
3. Nested dropout: keep only the first k levels for a sampled cutoff k ∈ {1..K}; both CE and VQ terms evaluated at the cutoff (lines 577-585). Drop probability 0.5; LM1B mixes full and truncated hierarchies 0.7/0.3 (Table 5 lines 1411-1416).
4. Tokenizer encoder is embedding lookup only, 0 encoder blocks, no mixing before quantization (Table 5 line 1395; talk 11:03-11:49). Decoder is 1 block, except LM1B with 4 (line 1396). Talk's "single transformer decoder layer" (12:23) is the common case, not LM1B.
5. Each level has its own codebook: 4,096 entries (8,192 LM1B; 16 Sudoku) (line 1393; talk 12:04-12:07).
6. Generator objective (Eq. 10, lines 603-608): cross-entropy on every code of every level, teacher forcing; level weight wk ∝ ℓk^(−α); α=0 = every code equal = the ELBO term (App. A.2, lines 1348-1354). Ablation: α 0→1.5 moves coarse loss share 19%→63%, Gen PPL flat 18.9-19.0 for α≤1, 19.4 at 1.5 (lines 1741-1745). Default α for main results: not stated in the paper (our ncm_level1_paper.md already marks it UNVERIFIED; ncm_verified_read.md says α=0).
7. YES corruption of the conditioning codes, with teacher forcing on clean targets: "we replace some input codes with entries sampled uniformly from the same level's codebook, at a different rate per level. Targets remain clean" (F.3, lines 1804-1811); Algorithm 1 line 2 "Uniformly replace codes to obtain r̃1:K", line 9 loss "against r1:K" (lines 611-622); talk 15:31-16:07.
8. Rate: mean 0.50, linearly decreasing across levels (line 1675 "mean rate 0.50"; line 1821 "linearly decreasing corruption rate across levels"); released LM1B eval config: mode uniform, rate drawn U[0,1] per example, level 0 skipped (config/eval/lm1b-medium.yaml:118-124). Training code itself is not in the released clone (eval-only; matches ncm_repo_read.md).
9. Rate sweep (Fig. 13, lines 1804-1823): 0 corruption bad; 0.25 better; 0.5 best; 0.75 close but worse — "moderate corruption greatly improves... excessive corruption weakens the conditioning signal". Matches the talk questioner's "50% is the best, 75% performs reasonably" (35:19-35:50).
10. Feeding the model its OWN errors instead: NOT done — "Corruption based on the model's actual errors may better match inference conditions; we leave this to future work" (lines 1822-1823); talk 28:03-28:15 "we just didn't get it to work". So: teacher forcing + random same-level corruption only; no self-conditioning on own predictions.
11. All K levels are predicted in ONE forward pass during training (Algorithm 1 line 8; Fig. 4 caption line 490). Each level's block attends only to itself (block-diagonal); earlier levels enter through the input reconstruction (lines 1676-1679, Fig. 11d lines 1712-1715). Code: the resized cumulative reconstruction is embedded as generator tokens plus a level embedding (models/next_concept.py:741).
12. Generator head is tied to the codebook as a distance classifier, the inverse of the quantizer argmin: logits = (2 z·Eᵀ − ||E||²)/scale (models/next_concept.py:9-35, esp. 30-33; also ncm_verified_read.md).
13. Conditional tasks: prefix-LM attention; prompt tokens embedded by the frozen VQ-VAE embedding table (lines 625-628). XSum/WMT14 generators first trained on unpaired text, then pairs (lines 1376-1378).

## 5. INFERENCE (exact)
1. Algorithm 2 (lines 611-622): ẑ(0)=0; for k=1..K: resize ẑ(k−1) to ℓk positions, project to hidden width, predict all ℓk codes in one forward pass, sample them in parallel, ẑ(k) ← ẑ(k−1) + Rk(ek(rk)); finally decode ẑ(K) at all L positions and select tokens by argmax (line 622).
2. Nothing inside a level is iterated; each level is exactly one generator call. Whole page = K calls. K=12 LM1B/TinyStories/Sudoku, 8 XSum, 11 WMT14, 32 OWT (Table 5 line 1392; Table 2 line 770; Table 8 line 1545).
3. Codes within a level are independent given the conditioning (Eq. 5, lines 545-551). The level sequence is sequential, coarse to fine.
4. Re-done or refined? Within one pass: no re-draw, no per-level retry, no verifier. After the pass: two optional loops, see section 6.
5. Early stopping or confidence rule: NOT STATED anywhere in paper or talk. K and ℓk are fixed per model; Appendix I names this as a limitation (lines 2103-2104).
6. Paper says argmax token selection (line 622). The released code differs: generation defaults are temperature 1.0, top_k 0, top_p 1.0 (config/eval/lm1b-medium.yaml:126-128), sampling via _sample_level_raw (models/next_concept.py:520-535), and LM1B/XSum add a sequential token picker — per-position argmax minus frequency/deficit/adjacency penalties (utils/generation.py:14-45; penalties 11.5/2.0/"10,4,0.5" at yaml:130-132). Already flagged in ncm_repo_read.md.
7. Test-time loop: draw multiple full candidates and pick one by MBR (sections 4.5, F.4). Conditional decoding extras: CFG doubles NFE (line 750-751); MBR budgets: K=16 XSum (128 NFE), K=12 WMT14 (132 NFE) (lines 1858-1862).
8. Soft decisions ("sub decisions" in the talk, 22:06): replace the hard VQ embedding by the softmax-weighted average of nearby codebook entries (models/next_concept.py:510-521). In code only, not in the paper (also ncm_verified_read.md section 2).

## 6. THE LOOP
1. Paper loop 1 — test-time scaling by redraw+select (MBR): every turn is a NEW full random draw; the selector is average similarity to the other candidates, not the model's confidence (lines 858-869). Measured: all metrics rise monotonically K=1→256, +4.48 ROUGE-1 total on XSum (Fig. 15, lines 1858-1862); NCM+MBR beats the strongest guided diffusion baseline on all three XSum ROUGE with fewer NFE (Table 2 lines 773-778: 29.6 vs 28.6 R-L at 128 vs 184 NFE).
2. Paper loop 2 — the level sequence itself: each level adds NEW information (the residual), and Figure 3/Table 12 show errors being corrected as levels advance. What is proven: final BLEU 77.8 after level 11 (lines 2159-2188), Sudoku reaching 81/81 correct (Fig. 20, lines 2400-2424). Not a repeated pass over the same codes; no rejection or re-draw inside.
3. Talk-only loop 3 — re-encode refinement cycles: decode the text, re-encode it back to a chosen level j, regenerate levels j..K, repeat; talk claims LM1B "GPT score" 95→82→75→67 over cycles, entropy preserved (17:53-19:01), and that conditioning corruption is what makes it work (28:19-28:54). This experiment is NOT in the paper (no re-encode/cycle anywhere in its text) and NOT in the released code (grep: only kmeans n_iters and benchmark vcycles). Treat as an unverified authors' claim.
4. What would make loop turns bring new information per the authors: fresh draws (loop 1), residuals (loop 2), re-encoded state + fresh draw (loop 3, unverified). Feeding the model's own previous codes back as conditioning was deliberately NOT done in training (section 4 line 10).

## 7. EARLY ERRORS
1. The fear is named: teacher forcing vs own codes mismatch lets errors accumulate; parallel-within-level lets MULTIPLE errors enter one reconstruction (F.3, lines 1784-1799).
2. Repair mechanism 1: conditioning corruption trains later levels to ignore wrong earlier codes (lines 1804-1811).
3. Repair mechanism 2: residual structure — a wrong code perturbs the cumulative latent slightly; "Residual quantization corrects for errors made at previous steps" (related work, lines 422-424); talk 41:27-42:07.
4. Measured repair: yes, later levels fix earlier ones. Translation: level 8 BLEU 51.7 → level 9 drops to 38.9 → level 10 56.3 → level 11 77.8 ("Intermediate quality is not monotonic", line 2157; Table 12). Sudoku hard: step 1 16/81 correct, step 2 WORSE at 15/81, ends 81/81 (Fig. 20, lines 2372-2424).
5. Without corruption the fix fails: the ablations of F.1 ran with no corruption and the paper notes errors can accumulate there (lines 1617-1619); talk: without corruption, re-encode cycles "either stays the same or gets worse" (28:45-28:54).
6. The authors' own early design (no residuals; per-level text or LLM summaries) failed because raw-token errors are unfixable; talk 40:53-41:25. Not in the paper.

## 8. COST
1. Parameters. Generators: 94.65M OWT, 97.07M LM1B, 88.61M TinyStories, 88.02M XSum, 119.96M WMT14, 25.46M Sudoku (Table 6 line 1426); ~100M is the headline scale (line 653). Scaling run 97M/317M/725M on LM1B (line 862). Tokenizers 14.90M-144.00M (Table 5 line 1399).
2. Training tokens (paper's accounting, App. C.2 lines 1450-1455): LM1B total 13.36B positions (tokenizer 6.80B + generator 6.55B), ≈4.9× fewer than the baselines' 66B (lines 896-900); OWT total 127.22B, ≈4× fewer than MDLM/DUO's 500B+ (lines 1452-1454). Counted as token exposure, not FLOPs (line 1454-1455).
3. GPU hours: not stated anywhere. Inference benchmarked on one H100 80GB (line 880).
4. Inference vs baselines: 12 NFE on LM1B vs 128 for baselines (Table 8 line 1545, Table 7 line 1516); 8 NFE XSum, 11 WMT14 (Table 2 line 770); 32 OWT (Table 8 line 1545). Wall-clock: 21× faster than DUO on LM1B, 31× faster than AURORA-LM on XSum, 10× on OWT (abstract lines 27-29; lines 881-883).
5. Update counts/batch: Table 6 lines 1434-1435 (e.g., LM1B generator 100k updates, batch 512); Table 5 line 1401-1402.

## 9. KEY NUMBERS (each with its pin)
1. Corruption mean 0.50, linearly decreasing, labels clean — paper.txt 1675, 1821, 1804-1811; config/eval/lm1b-medium.yaml:118-124.
2. Gen PPL vs mean corruption (TinyStories): 0 → ~40 (H=4.06), 0.25 → ~30, 0.5 → best (~15-16, H=3.97), 0.75 → ~20 — Fig. 13, lines 1804-1823 (values read off the bar labels; exact figures are plotted, not tabulated).
3. Block-diagonal 15.41 Gen PPL vs block-causal 19.63 and 2-level window 17.84, and fastest (5.65 s) — Table 9, lines 1681-1689.
4. LM1B Gen PPL 93.05 at 12 NFE with H=4.31 (data: 53.51, H=4.31) vs DUO 97.30 at 128 — Table 8, lines 1531, 1545.
5. Under 4 other judge LLMs NCM avg 83.24 vs DUO 92.52, both 97-139M; baselines 128 steps, NCM 12 — Table 7, lines 1506-1518.
6. XSum ROUGE-1/2/L 35.0/12.8/28.0 at 8 NFE; +MBR 37.3/14.0/29.6 at 128 NFE vs AURORA-LM+CFG 36.3/13.4/28.6 at 184 — Table 2, lines 769-778.
7. WMT14 BLEU 22.6 at 11 NFE unguided; 25.2 with MBR; E2D2 24.8 at 64 — Table 2, lines 765, 770, 778.
8. Sudoku solved: easy/med/hard 99.5/96.5/86.1 at 12 NFE vs FMLM+ 97.7/92.8/81.3 at 16 — Table 3, lines 799-801.
9. MBR sweep: monotone gains K=1→256, +4.48 ROUGE-1 — Fig. 15, lines 1858-1862.
10. Training tokens: 13.36B LM1B (4.9× fewer than 66B); 127.22B OWT (~4× fewer than 500B+) — lines 1451-1454.
11. Reconstruction accuracy: 99.99 OWT, 99.86 LM1B, 99.98 TinyStories, 99.79 XSum, 98.79 WMT14, 100.00 Sudoku — Table 1, line 662.
12. Scaling: 97M→725M improves Gen PPL at fixed token budget — Fig. 6a, lines 848-864.
13. Level-count ablation: K=4→32 improves, diminishing returns — Fig. 9, lines 1610-1619.
14. Schedule ablation: quadratic/sqrt/log/exp beat linear (57.7-88.4 vs 168.2 Gen PPL) — Fig. 10, lines 1627-1660.
15. Talk-only, unverified by paper: refinement cycles "GPT score" 95→82→75→67 (18:30-19:01); MazeHard ~97%, Sudoku ~98% "close to state of the art, higher than TRM" (38:26-38:35); D-Fast accepts 6-8 tokens, NCM could draft 16-32 in 4 steps (33:21-33:30).

## 10. JUDGING
1. Unconditional: generative perplexity with GPT-2-large as reference on TinyStories/LM1B/OWT (lines 726-728). Reported alongside mean per-sample unigram entropy H because lower Gen PPL can just mean less diversity (lines 728-731).
2. Metric misjudging, stated by the authors: "Lower Gen. PPL at an entropy below that of the data... partly reflects reduced diversity" (Table 8 note, lines 1549-1551); greedy AR gets OWT Gen PPL 1.07 with H=1.65 — degenerate repetition scores "perfect" (line 1534).
3. Judge robustness check: same checkpoints rescored under Mistral-7B, Llama-3.1-8B, Gemma-2-9B, Qwen-3-14B; ranking holds (Table 7, lines 1501-1518). Five sampling seeds, 256 samples each (lines 1503-1504).
4. Conditional: BLEU (Post-2018 protocol) for WMT14, ROUGE-1/2/L for XSum (lines 739-741); CFG counted as 2 NFE per step (lines 750-751).
5. MBR judge: candidate with highest average similarity to the others (line 869-870) — an external selector, not model confidence.
6. For us: NCM never grades its own samples by its own confidence; every selection rule in the paper is external (MBR similarity, argmax penalties). Our failure is exactly that our own confidence cannot pick drafts (our fact 6) — the paper gives no counter-example.

## 11. LIMITATIONS (authors' own; App. I lines 2100-2111, plus stated elsewhere)
1. Fixed K and fixed ℓk: "even short continuations traverse the full hierarchy; an input-dependent schedule would adapt compute to example complexity" (lines 2103-2104). This is the early-stop gap, named but unsolved.
2. Separate tokenizer, decoupled from the generative objective; end-to-end training left open (lines 2105-2107).
3. Scale proven only to 725M on LM1B (lines 2107-2108).
4. "Generations... exhibit occasional artifacts at coarse-level transitions" (lines 2109-2110).
5. Tokenizer reconstruction is not perfect except Sudoku: 98.79-99.99% elsewhere (Table 1, line 662); error classes: entities, numerals, diacritics, markup, word boundaries (Table 11, lines 1914-1930); "one wrong digit can invalidate a Sudoku solution" (line 671).
6. Corruption based on the model's own errors not implemented (lines 1822-1823).
7. Talk-only limitations (not in paper): Arc-AGI fails so far due to input/output shape mismatch (38:55-39:29); GSM8K not benchmarked (39:31-40:05); the re-encode loop needs corruption training, otherwise it does not help (28:19-28:54).

## 12. FOR OUR DESIGN
1. Claim to grade: "a loop whose every turn brings NEW information improves a code-writing model like ours, and the model can stop early when confident."
2. Verdict: SUPPORTS the loop half; the early-stop half is UNTESTED here (no experiment, and named as an open limitation). Overall on the two-part claim: SUPPORTS, conditionally.
3. Why SUPPORTS: (a) their redraw+select loop improves monotonically with turns, each turn a new draw, +4.48 ROUGE-1 K=1→256 (Fig. 15, lines 1858-1862) and beats guided diffusion baselines at matched NFE (Table 2, lines 773-778); (b) their level walk is itself a loop where each turn adds a residual and repairs earlier errors (Table 12; Fig. 20, lines 2157, 2372-2424) — direct evidence that "later steps repair earlier errors" when training made them robust (F.3, lines 1804-1811), which is exactly our hole: 5/100 coarse codes correct, 82/100 given true codes (our facts 2-3).
4. The condition, and where it bites us: their loop works because samples carry data-level entropy (H=3.98 vs data 3.96, Table 8 line 1545) and because selection is external (MBR, section 10 line 5). Our 25 redraws are all worse than one argmax walk (16.15 vs 20.28, our fact 5): our sampler has no diversity worth selecting, and our own confidence cannot pick (our fact 6). So the paper supports the loop for a model whose draws are diverse; for ours it is UNTESTED until draws or selector are fixed. NCM contradicts none of our measurements; it points at the missing piece (diversity + external judge).
5. Corruption detail that maps 1:1 to us: corrupt the conditioning codes with random same-level codes at mean rate 0.5, linearly decreasing, labels clean (section 4 lines 7-9). We could retrain our LoRA with this in ≤1 GPU-hour scale experiments; but see section 13 for the no-training test first.
6. Design comforts for our architecture: block-diagonal attention (each level sees only its conditioning input) BEATS attending to earlier blocks (15.41 vs 19.63, Table 9 lines 1681-1684) — matches our per-level conditioning; per-level vocabularies (line 1393) match our 4,096 codes a level; loss weighting across levels is nearly irrelevant (α≤1 flat, lines 1741-1745), so our equal-weight CE is fine.
7. Early stopping: nothing to import — no confidence rule exists in the paper; the authors flag fixed-K as their limitation (line 2103-2104). Our "stop when confident" would be novel relative to this paper, not supported or contradicted by it.

## 13. THE CHEAPEST TEST (no training; one 12 GB card, ≤1 hour)
1. Test the loop claim, NCM-style, zero training: on ~50 held-out pages, run our body's normal walk to get a page; then run the talk's re-encode loop with our frozen encoder: re-encode the decoded page to level 28 (our first written level), redraw levels 28-40 by SAMPLING at temperature 1 (not argmax), 3 turns, and score every turn against the answer key. Reading: if the best-of-turns page beats the single argmax walk (20.28), the loop-with-new-information claim holds for us once a judge exists; if every turn is worse, the failure is sample diversity, as our fact 5 suggests.
2. Same hour, second arm — MBR arm: redraw 16 full pages at temperature 1 and select by our fixed reference scorer instead of the body's confidence; compares directly against our fact 5 (best-of-25 by answer key 16.15) and tells us whether the selector or the sampler is the blocker.
3. Test the early-stop half, zero training: log per-level head entropy (or margin) along the argmax walk on the same 50 pages; correlate early-level entropy with final-page correctness under the answer key. If |corr| is material, a confidence early-stop rule is learnable from logs alone — the paper offers none, so even a weak signal is new.
4. Cost check: each page walk is ≤13 level-forward passes of a 1.5B body in bf16; 50 pages × (1 walk + 16 redraws + 3 loop turns) ≈ 1,000 walks; feasible in the hour by batching 8-16 sequences, no GPU training, no cuda state touched.

## 14. QUOTES (verbatim, <25 words, each pinned)
1. "During training, NCM uses teacher forcing and conditions on clean input codes; during inference, it conditions on its own generated codes." — paper.txt 1784-1786.
2. "we replace some input codes with entries sampled uniformly from the same level's codebook... Targets remain clean." — paper.txt 1804-1811.
3. "We use a linearly decreasing corruption rate across levels." — paper.txt 1821.
4. "Select output tokens by argmax" — paper.txt 622 (Algorithm 2, step 10).
5. "Intermediate quality is not monotonic." — paper.txt 2157.
6. "NCM fixes both the hierarchy depth K and the per-level lengths ℓk, so even short continuations traverse the full hierarchy" — paper.txt 2103-2104.
7. "moderate corruption greatly improves generation quality, while excessive corruption weakens the conditioning signal and degrades quality" — paper.txt 1818-1820.
8. "Block-diagonal attention is the best option for generating low PPL and fast sampling time" — paper.txt 1677-1679.
9. "Corruption based on the model's actual errors may better match inference conditions; we leave this to future work." — paper.txt 1822-1823.
10. "NCM iteratively refines the decoded board until it reaches the correct solution." — paper.txt 2423-2424.
11. "we tend to corrupt the input condition like the conditioning codes a lot" — talk 15:31.
12. "you can re-encode this text back and pick some level of the hierarchy" — talk 18:11.
13. "let the model see its own mistakes... we just didn't get it to work" — talk 28:01-28:13.
14. "you have like many codes that are very close to that" (soft decisions) — talk 22:06-22:10.

## 15. NOT STATED / NOT READ / UNVERIFIED
1. Refinement/re-encode cycles (loop 3): in the talk only (17:53-19:01, 28:19-28:54); NOT in the paper, NOT in the released code. Its numbers (95→82→75→67) are UNVERIFIED.
2. Talk-only results, not in the paper: MazeHard ~97%, biology at smallest scale, Sudoku "~98%, higher than TRM" (paper's Table 3 says 99.5/96.5/86.1 vs FMLM+ — same direction, different framing), D-Fast 6-8 acceptance, speculative-decoding plans (33:06-35:15).
3. Soft decisions (sub-decisions): code-only (next_concept.py:510-521), not in the paper; its quality gain is claimed in the talk (22:24-22:22 context) and our ncm_repo_read.md, not measured in the paper.
4. Paper prints argmax decode (line 622); released code samples at temperature 1 and adds a penalty token picker on LM1B/XSum (yaml:126-132, generation.py:14-45). Which decode produced Table 8's numbers is not reconciled in the paper.
5. GPU hours, energy, dataset shuffles: not stated. Video upload date: not found.
6. Training code (corruption loop, loss, sampler used in training): not in the released clone (eval-only); corruption verified from paper text + eval yaml config only.
7. Default α for main results: not stated in the paper (our ncm_level1_paper.md already marks it UNVERIFIED; ncm_verified_read.md assumes α=0).
8. β (commitment weight) = 0.25 comes from our ncm_level1_paper.md's released-config read; the paper prints only "β weights the commitment term" (line 590) — value not in paper.
9. Fig. 13 bar values in section 9 item 2 are read off plotted labels; the paper tabulates no exact corruption-sweep numbers.
10. Not read: the HF checkpoints, the datasets, the blog in full beyond greps, and the remaining ~15 lit files beyond the seven named in section 2 (out of scope for this sheet).
