# Sheet: x1chemjCwB8

STATE: complete (transcript read whole, 1,191 lines; paper PDF fetched, converted, read end to end, 2,893 lines)

## 1. The talk
1. id: x1chemjCwB8.
2. title: "S20 | Entropy-Gated Continuous Bitstream Diffusion for Language".
3. channel: Discrete Diffusion Reading Group.
4. speakers as heard: "Georgios" (addressed at 25:24); no surname spoken; paper first author is Georgios Batzolis (paper.txt line 4).
5. length: last timestamp 44:37.
6. upload date: not found (not in transcript; not printed on the YouTube snippet either).

## 2. The paper
1. title (v3): "CoBit: Language Modeling with Bitstream Diffusion". v1 title: "Towards Closing the Autoregressive Gap in Language Modeling via Entropy-Gated Continuous Bitstream Diffusion" (arXiv listing).
2. authors: Georgios Batzolis, Mark Girolami, Luca Ambrogioni (paper.txt lines 4-7).
3. arXiv id: 2605.07013, v3 dated 6 Nov 2026, first submitted 7 May 2026; NeurIPS 2026 (paper.txt line 8, 57).
4. link: https://arxiv.org/abs/2605.07013
5. how read: PDF via curl, `pdftotext -layout`, text read END TO END in pages: lines 1-2894, all read.
6. identity checked on the abstract page (title, authors, id, dates): confirmed.

## 3. The idea in plain words
1. A "continuous bitstream" here: every token is replaced by a fixed-width binary code (m bits per token, m = ceil(log2 V)); the whole sequence is one long vector of 0/1 bits treated as continuous reals (paper.txt lines 122-124, 181-183).
2. Variance-exploding Gaussian diffusion runs on those bits: x_sigma = x0 + sigma*eps (Eq 1, line 182).
3. The network predicts clean bitwise posterior means; a "matched filter" adds the analytic isolated-bit posterior for free, so the network learns only the contextual residual (Eq 3-4, lines 196-206).
4. An entropy-rate profile says at which noise levels information is actually resolved; it places both the solver steps and the stochastic noise (Section 3.3-3.4).
5. The sampler is the biggest gain: EDM-style "churn" on the entropy-rate grid beats the deterministic sampler at the same NFE (Table 1).

## 4. TRAINING
1. Objective: weighted denoising MSE (Eq 5) with the EDM weight w(sigma) = (sigma^2 + sigma_data^2)/(sigma^2 sigma_data^2), sigma_data = 0.5 (Eq 6, paper.txt lines 210-219). Via Eq 2 this is weighted denoising score matching.
2. Corruption: variance-exploding Gaussian on the 0/1 bits, sigma in [0.002, 80] (Eq 1 line 182; B.4 line 912).
3. Data: LM1B (bert-base-uncased IDs, 128 tokens, 15 bits/token, 1M steps, batch 512) (lines 294, 905-914); OWT (65,536-entry second-stage BPE codec, 16 bits/code, 1,024 code tokens, 750K steps) (lines 295-297, 920-931).
4. Self-conditioning: YES, the model is fed its OWN predictions: with probability 0.5 an auxiliary no-gradient pass supplies detached posterior probabilities as x_sc; at sampling, carry-mode reuses the preceding denoised prediction (lines 220-222). Not only teacher forcing.
5. Entropy-rate schedule: online proxy h_log(sigma) = e(sigma)/(sigma^2 + eps) from the unweighted per-bit denoising error in a FIFO buffer (Eq 17, lines 828-840); density p_alpha with alpha = 1/2, c = 0.1, n = 3 (Eq 7, line 237); 40K steps EDM noise, then 10K linear transition, then entropy-rate noise sampling (lines 865-867). The talk's "40,000 steps" (28:49) matches.

## 5. INFERENCE
1. All positions are updated in parallel at semantic length T; DDIM-style Euler integration of the probability-flow ODE on the entropy-rate grid (lines 244-249).
2. Default 256 NFEs; sweeps 64-512 for language (line 307, Table 7); 180 NFEs for Sudoku (line 488); 1,024 NFEs for GSM8K (line 1921).
3. Churn step: raise noise to sigma_hat_i = (1 + gamma_i) sigma_i, add Gaussian noise of std S_noise*sqrt(sigma_hat^2 - sigma^2) with S_noise = 1.003, then the deterministic step to sigma_{i+1} (lines 251-254).
4. Full-band churn: gamma_i = min(S_churn / N, sqrt(2) - 1) (line 255). Used values: gamma = 0.13 (CoBit-S OWT 256 NFE, S_churn = 33.15, Table 26 line 2250); gamma = 0.21 (CoBit-M 256 NFE, S_churn = 53.55, line 948); sweep range 0.11-0.20 in ablations (Table 5 line 538); gamma = 0.41 on GSM8K (line 1939).
5. Decoding: one-shot threshold of the final bit probabilities; no per-token anything (A.4, lines 796-800).
6. WHAT THE GATE DECIDES: the gate is the entropy-rate grid plus Eq 49, lambda_ent(sigma) = S_churn * p_alpha(log sigma) (lines 1292-1293). It decides WHERE in noise-level space (a) solver points go and (b) how strong the effective Langevin correction is at each step. It is a function of sigma only, the same for every token.
7. WHAT THE GATE DOES NOT DECIDE: it does NOT decide when to stop refining a token. There is no per-token early stop, no confidence rule, no halting test anywhere in the paper. Every bit takes all N steps; stopping is only the fixed terminal sigma (0.08, line 943) and the final readout. So the title's "entropy-gated" is noise-and-resolution placement, NOT an early-stop rule by entropy.

## 6. THE LOOP
1. Repeated pass: yes, the reverse integration runs N times over the whole bitstream (Section 3.4).
2. NEW on each pass: (a) a fresh Gaussian noise draw at churn strength gamma_i (Eq 22, line 1145); (b) the previous denoised prediction fed back via carry-mode self-conditioning (line 306); (c) more compute if NFE is raised. Not an independent redraw: each turn starts from the previous state.
3. What the paper proves: in the small-step limit the churn split-step equals a probability-flow step plus a Langevin correction of strength lambda_i = gamma_i sigma_i / (sigma_i - sigma_{i+1}) (Eq 40, lines 1224-1228); leading order ONLY, drift- and noise-matched lambdas differ at finite gamma (E.5, lines 1234-1258).
4. What the paper measures: on the entropy grid constant churn becomes lambda_ent(sigma) = S_churn * p_alpha(log sigma) (Eq 49), i.e., correction concentrated where information is resolved (lines 1295-1299). Numbers on what the gate saves or costs:
5. Same trained model, same 256-NFE budget: LM1B GenPPL 82.90 -> 59.76 (entropy 4.30 -> 4.31); OWT 46.32 -> 27.06 (5.13 -> 5.26) (Table 1, lines 330-331). Zero extra denoiser evaluations.
6. Grid alone (deterministic): entropy-rate grid beats Karras, mostly at low NFE; no exact numbers printed (Figure 5, lines 1423-1427).
7. Churn on the WRONG grid costs: at 256 NFEs Karras-grid stochastic stays worse than or near Karras deterministic; entropy-rate stochastic reaches the GenPPL-60 regime (lines 1430-1434). GSM8K: entropic grid 28.1% vs Karras 26.0% at tau=1 (lines 2073-2075).
8. Too much churn costs: excessive churn keeps raising entropy but worsens GenPPL (Figure 4 caption, lines 1353-1355; Figure 7, lines 1578-1580).
9. Narrow gating costs: full entropy band q in [0,1] gives the best GenPPL; narrow 25% windows are weaker and location-sensitive (lines 1404-1409, 1447-1464).
10. Cheap at high NFE, expensive at low NFE: CoBit-S 64 NFEs = 102.40 GenPPL vs 27.06 at 256 (Table 7, line 977).
11. Sudoku dose-response at fixed 180 NFEs: hard accuracy 40.2% (gamma=0) -> 65.9% (gamma=0.40) (Table 19, lines 1908-1911).

## 7. EARLY ERRORS
1. Yes, the paper names the failure and the repair. Discretization or score error can push coordinates toward wrong hypercube vertices, "after which the matched-filter term and contextual denoiser can reinforce premature commitments" (lines 1312-1314).
2. Repair: the churn correction "locally re-randomiz[es] ambiguous coordinates and allow[s] the denoiser to refreeze them under updated global context" (lines 1315-1316). Later steps do repair early mistakes, if noise lets them.
3. Measured repair: Sudoku hard 40.2 -> 65.9 with churn (Table 19); LM1B/OWT GenPPL improvements above.
4. Reverse case: a temperature-sharpened drift can "overshoot and flip already-decided bits" at the final step (lines 509-511); they leave the last step untempered to stop that (lines 510-512). So late steps can also DAMAGE decided bits, which is why the final step is protected.
5. Talk-only: redundancy/error-correction augmentation experiments (37:49-38:08) are not in the paper (not stated there).

## 8. COST
1. Parameters: CoBit-S 130M (12 blocks, width 768); CoBit-M 462M (24 blocks, width 1024) (lines 299-300, 938-939).
2. Training: LM1B 1M steps, OWT 750K steps, batch 512 (lines 914, 931, 940); Sudoku backbone 20K steps (line 1875); GSM8K checkpoints 250K/425K/500K steps (lines 1930-1937).
3. GPU: a 10,000 GPU-hour ALLOCATION on Isambard-AI is acknowledged; actual hours used are not stated (lines 638-639).
4. Inference: 256 NFEs default (line 307); low-NFE weak (64 NFEs: 102.40 GenPPL, line 977).
5. Systems, matched 12-layer trunk, one GH200, synthetic batches (H.1): training peak memory 1.64x lower and throughput 2.31x higher (LM1B); 2.46x / 3.29x (OWT) (Table 4, lines 522-523). Generation at 128 NFEs: 10.02x / 2.00x (LM1B), 19.25x / 2.65x (OWT) (Tables 14-15).
6. Not a latency comparison against autoregressive generation: the paper says so explicitly (line 1759-1760). No wall-clock AR comparison exists.
7. Boundary-only: 18.1x memory and 81.2x step speedup at T=4096, V=128,000 (lines 1810-1812); raw logit reduction V/m = 2035x at LM1B (line 1842).

## 9. KEY NUMBERS (each with pin)
1. CoBit-S stochastic 256 NFE, LM1B: GenPPL 59.76 +- 0.57 at entropy 4.31; deterministic 82.90 +- 1.11 at 4.30 (Table 1, lines 330-331).
2. CoBit-S OWT: 27.06 +- 0.57 at 5.26; deterministic 46.32 +- 0.93 at 5.13 (Table 1).
3. CoBit-M OWT: 19.48 at 5.396 (256 NFE); 13.06 at 5.326 (384); 9.87 at 5.254 (512) (lines 354-355, Table 7 line 987).
4. Real data: 53.06/4.34 (LM1B), 15.06/5.44 (OWT) (Table 1, line 320).
5. AR references: GPT-S (trained from scratch) p=0.95: 52.80/4.327, better than CoBit-S on BOTH coordinates (line 345); GPT-2 Small p=0.90: 23.91/5.374 (Table 1 line 324); GPT-2 Medium p=0.86: 15.54/5.386, "remains stronger at nearby entropy" (line 357).
6. Matched filter removal: deterministic 85.37 -> 105.96; stochastic 59.93 -> 66.18 (Table 5, lines 534-537).
7. SEDD on bits 285.09 vs SEDD on tokens 126.28 at 256 NFEs (Table 10, line 1111); MDM-Prime-v2 270.88/5.400 (Table 9, line 1033).
8. Sudoku: 98.5/91.7/65.9 (stochastic) vs 93.2/76.7/40.2 (deterministic); Duo hard 58.4 (Tables 2, line 467-489).
9. GSM8K: 28.1 -> 35.3 at tau=0.3 with untempered final step; executable rate 63.5 -> 75.4 (Table 20, lines 1991-2000); temperature sweep uses ONE generation seed (line 1975).
10. Bits: 15 (LM1B), 16 (OWT) (line 123). Sigma range [0.002, 80] (line 912). Schedule warmup 40K + 10K (lines 865-866).
11. Churn budgets: gamma 0.13 -> S_churn 33.15 (line 2250); gamma 0.21 -> S_churn 53.55 (line 948); ablation sweep 0.11-0.20 (Table 5); S_noise = 1.003 (line 253); per-step cap sqrt(2)-1 (line 255).
12. Uncertainty: ten sampling seeds for main CoBit-S rows (Table 1 caption, line 334).

## 10. JUDGING
1. Metric: generative perplexity of 1,024 unconditional samples per operating point under external gpt2-large; plus mean per-sample unigram entropy in nats on recovered tokens (lines 302-304).
2. Judge model: gpt2-large, the community-standard protocol (talk 4:36-4:41; paper line 303).
3. Misjudging, stated by the authors: GenPPL alone "can improve through concentration on frequent tokens" (line 304); the deterministic sampler is "over-contractive: it can obtain good GenPPL by undershooting real-data token entropy" (lines 64-66).
4. Metrics "cannot establish whether a generation is correct", hence Sudoku and GSM8K (lines 75-78).
5. Fairness caveats: external rows are "reference settings, not optimized fixed-budget comparisons" (Table 1 caption, lines 337); comparisons "differ in tokenizer, model size, training budget, and decoding settings" (lines 622-623).
6. Talk-only critique (NOT in the paper): the negative VLB equals the integrated L2 score error, part of which (solenoidal) is invisible to generation, so VLB comparisons between continuous diffusion and AR are unfair (talk 6:16-9:34). Unverified against any paper.
7. The judge is GPT-2-family, so GPT-2-medium trained on WebText may have an advantage under this judge; the authors acknowledge this for OWT and plan no retraining-based fix in the paper (talk 16:02-16:23; not addressed in paper text).

## 11. LIMITATIONS (authors' statements)
1. Largest model 462M, longest context 1,024 positions; larger models, multilingual vocabularies, alternative codes untested (lines 618-620).
2. Uncurated samples "still contain repetition and inconsistency"; no corpus-level coherence or factuality measured (lines 620-621).
3. Baselines not matched in tokenizer, size, budget, decoding; GSM8K checkpoint 500K vs baselines' 250K updates (lines 622-624).
4. Temperature sweep: one generation seed; score scaling "without guaranteeing an exactly tempered sequence distribution"; strong scaling destabilizes integration (lines 624-627).
5. Low-NFE quality "remains a limitation"; systems gains "not been validated at billion-parameter trunk scale" (lines 627-629).
6. Churn values unavailable for some NFE points, "limiting exact reproduction" (lines 964-965).
7. GSM8K temperature gain is partly execution-rate, not correctness ("does not uniquely attribute the gain to syntax repair", lines 2016-2018).
8. A 425K checkpoint was excluded for "anomalous failures... unexplained" (lines 1984-1986).

## 12. FOR OUR DESIGN
1. Claim to grade: "a loop whose every turn brings NEW information improves a code-writing model like ours, and the model can stop early when confident."
2. VERDICT: SUPPORTS the loop half; the early-stop half is UNTESTED (absent, not contradicted).
3. Loop half, SUPPORTS: each churn turn brings genuinely new information (fresh noise draw + self-conditioning carry + full-context re-denoising), and it measurably improves at zero extra NFE: LM1B 82.90 -> 59.76, OWT 46.32 -> 27.06 (Table 1, pins above). Sudoku hard 40.2 -> 65.9 shows repair of early wrong commitments (Table 19; E.7 lines 1312-1316).
4. Why it does not contradict our 25-redraw failure: CoBit's turns are CORRECTIONS from the previous state, not independent redraws; and the model was trained as an iterative denoiser with self-conditioning (Section 4). Our 25 whole-page redraws have neither property. So the paper is evidence FOR a corrector loop and against reading our redraw result as a verdict on loops.
5. Early-stop half, UNTESTED: the gate decides where noise and solver steps concentrate in sigma space; it never decides when a token is finished (Section 5, items 6-7). No per-token stopping, no confidence rule exists in the paper. The paper gives us NO evidence that a model can stop early when confident, and none that it cannot.
6. Warning for us: their gains need 256-512 NFEs; at 64 NFEs the loop is worse than competitors (102.40, Table 7). A loop is not free; budget the turns.
7. Also relevant: their own coarse-to-fine information profile (entropy rate) allocates a GLOBAL budget across noise levels, never a per-token budget. For our 13-level codebook the analogue would be per-level, not per-token, stopping.

## 13. THE CHEAPEST TEST on our setup (no training, at most one hour on the 12 GB card)
1. Test the corrector loop: on the 216 small text holes we already have (25 drafts each), run a churn-style corrector from the body's argmax draft: 8-16 turns; each turn add small Gaussian noise to a few token embeddings, re-run the frozen body, keep the turn only if total nats improve. Compare exact match against the argmax walk (20.28) and the best-of-25 oracle (16.15 by the answer key).
2. Cost: 216 holes x 16 turns x one 1.5B forward pass each fits well inside one hour on the 12 GB card; no gradients, no training.
3. Success rule: corrector beats 20.28 toward the oracle gain; if noise injection does not help, the CoBit mechanism does not transfer to our body.
4. Zero-GPU companion: compute the paper's entropy-rate proxy (unweighted per-level denoising error, paper.txt line 831) for our levels 28-40 on held-out pages; it predicts where refinement compute belongs, the analogue of their p_alpha grid. Analysis only.

## 14. QUOTES (verbatim, each under 25 words, with pin)
1. "the grid allocates both solver resolution and effective Langevin correction to noise levels where information is resolved" - abstract, paper.txt lines 19-21.
2. "it is over-contractive: it can obtain good GenPPL by undershooting real-data token entropy" - lines 64-65.
3. "The entropy-rate grid therefore has a dual role" - line 266.
4. "the raw churn parameter gamma_i is not itself the effective continuous-time stochasticity" - lines 1229-1230.
5. "discretization or score error may push coordinates toward incorrect hypercube vertices" - lines 1312-1313.
6. "locally re-randomizing ambiguous coordinates and allowing the denoiser to refreeze them under updated global context" - lines 1315-1316.
7. "S_churn is best understood as a test-time frontier knob" - lines 1390-1391.
8. "the uncurated samples still contain repetition and inconsistency" - lines 620-621.
9. "low-NFE quality remains a limitation" - line 628.
10. "This modification retains the original grid and the 1,024-evaluation budget" - lines 511-512.

## 15. NOT STATED / NOT READ / UNVERIFIED
1. GPU hours actually used: not stated (only the 10,000-hour allocation, lines 638-639).
2. Talk upload date: not found.
3. Talk's "22 genetic perplexity points" for the match filter (27:36-27:42): UNVERIFIED against the paper; Table 5 prints 85.37 vs 105.96 (about 21 points, deterministic) and 59.93 vs 66.18 (about 6 points, stochastic). Numbers do not exactly match.
4. Talk's redundancy-augmentation and "couple of decibels" active-band shift (37:49-38:08): not stated in the paper. Talk-only.
5. Talk's VLB / solenoidal-error critique and the name "Nile Khalifa" (6:16-9:34): not in the paper; name garbled by captions; unverified.
6. Talk's "350 and 650" for ELF medium/large (15:18-15:22): paper prints ELF-M 342M, ELF-L 652M (lines 416-417, 988-990); talk numbers are caption-garbled.
7. Talk's "460 million" medium model (15:29): paper prints 462M (line 939). Consistent, approximate in talk.
8. Not read: the ancillary files with full trajectory data (line 958).
9. Not stated anywhere: inference wall-clock latency against autoregressive decoding.
10. Not stated: GPT-S baseline parameter count; exact number of entropy-rate buffer/bins beyond "log-spaced bins" (line 844).
11. Figure-only (no printed numbers): entropy-rate vs Karras deterministic gap (Figure 5), window sweep values (Figure 6), OWT churn sweep points (Figure 7).
