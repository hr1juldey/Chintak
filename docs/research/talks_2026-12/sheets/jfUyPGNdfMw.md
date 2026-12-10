# SHEET jfUyPGNdfMw

STATE: complete. Transcript read whole (1,506 lines). All three papers fetched as PDF, converted with pdftotext -layout, and read end to end: papers/2605.26106.txt (1,373 lines), papers/2605.31215.txt (2,859 lines), papers/2606.18022.txt (3,931 lines). This talk has NO single paper: three concurrent works, one per speaker. The talk itself has no single PDF; it is three authors presenting their own three papers.

## 1. The talk
1. id: jfUyPGNdfMw.
2. Title: "S28 | Connecting Looped Models and Masked Diffusion Models". Channel: Discrete Diffusion Reading Group (989 subscribers, 625 views, 14 likes; YouTube page).
3. Posted: 2026-09-07 (YouTube description).
4. Speakers (YouTube description, matching the audio): Alba Carballo-Castro (EPFL), Andrea Miele (University of Basel), Sanghyun Lee (KAIST). Captions garble names ("San Heung", "Song Yun", "Sam Hyun" all = Sanghyun Lee).
5. Length: last transcript timestamp 55:43.
6. Format: three concurrent papers, one per speaker, all reusing transformer weights inside a single denoising step; a third scaling axis beyond parameters and denoising steps (YouTube description).

## 2. The papers
1. Paper A (Sanghyun Lee): "Looped Diffusion Language Models" (LoopMDM). Sanghyun Lee, Chunsan Hong, Seungryong Kim (KAIST), Jonghyun Lee, Dongmin Park (KRAFTON), Jongho Park (UC Berkeley). arXiv:2605.26106v1, 25 May 2026, 23 pages, NeurIPS 2026 poster. Read as PDF text, end to end (papers/2605.26106.txt, 1,373 lines). Identity checked on arxiv.org/abs/2605.26106.
2. Paper B (Andrea Miele): "Fixed-Point Masked Generative Modeling" (FP-MGM / CoFRe). Andrea Miele, Yiming Qin, Alba Carballo-Castro, Justin Deschenaux, Pascal Frossard (LTS4/CLAIRE, EPFL). arXiv:2605.31215v1, 29 May 2026. Read as PDF text, end to end (papers/2605.31215.txt, 2,859 lines). Identity checked via arXiv abstract page metadata.
3. Paper C (Alba Carballo-Castro): "Recursive Scaling in Masked Diffusion Models" (R-MDM). Alba Carballo-Castro, Pascal Frossard (EPFL), Julianna Piskorz, Paulius Rauba, Mihaela van der Schaar (Cambridge). arXiv:2606.18022v2, 28 Sep 2026, under review. Read as PDF text, end to end (papers/2606.18022.txt, 3,931 lines). Identity checked via arXiv abstract page metadata.
4. The three papers cite each other as concurrent work: 2606.18022.txt lines 121-137 and 1608-1624; LoopMDM is "Lee et al., 2026b", CoFRe is "Miele et al., 2026".

## 3. The idea in plain words
1. A masked diffusion model already loops over denoising steps; each step runs a fixed-depth denoiser.
2. All three works add an INNER loop: run some or all transformer weights again on the hidden state before any token is committed.
3. Cost becomes steps x loops x block depth; parameters stay fixed (LoopMDM 4:06, 5:16; R-MDM eq. 1, 2606.18022.txt line 157).
4. Claim, measured: at matched compute the inner loop buys quality, mostly when the outer budget is small.
5. With adaptive loop stopping, quality holds at a fraction of the compute.

## 4. TRAINING
1. All three use the standard masked-diffusion cross-entropy/NELBO on the truth; none feeds the model its own SAMPLED tokens as input (self-conditioning absent).
2. LoopMDM: at each update, sample loop count S uniformly from 1..Smax, repeat the shared mid-block, apply NELBO to the FINAL loop output only (eq. 5, 2605.26106.txt lines 222-235).
3. LoopMDM sizes: 170M DiT, 12 layers, hidden 768, 12 heads; loops two mid-layers 1-2 (zero-based); Smax=12; baseline 1M steps, batch 512; corpora OpenWebText, LM1B (seq 128), FineWeb-Edu (seq 1024) (lines 264-274, 1098-1106). Math: 125M, 14 layers, hidden 512, 8 heads, TinyGSM (11.8M problems), loops layers 1-2, Smax=8, 900k iterations (lines 431-439, 1110-1126).
4. LoopMDM training FLOPs: per-step F_loop = F_base + (E[S]-1)·n_m·F_layer with E[S]=(Smax+1)/2; total FLOPs matched by proportionally fewer steps (eq. 6, lines 237-246).
5. CoFRe: MDLM/MaskGIT objective unchanged; replaces middle stack with a fixed-point block (eq. 2-3, 2605.31215.txt lines 239-255). Backprop via stochastic Jacobian-free backprop: N_ng ~ U{0..4} no-gradient iterations then N_g ~ U{3..6} gradient iterations (lines 299-306).
6. CoFRe adds a post-training consistency loss L_CONS: correlated NESTED masks (shared uniform draws, noise gap U[0.05,0.30]) define a noisier student and cleaner teacher; MSE between their final hidden states, stop-gradient on teacher (lines 318-326, 1407-1428). Ablation: hidden-state MSE beat logit-KL and cosine variants on FID/GenPPL (Table 20-21, lines 2434-2530).
7. CoFRe checkpoint rule: stop the consistency stage at the FIRST checkpoint whose validation PPL exceeds the pre-L_CONS value by 15%, to avoid entropy collapse (lines 2326-2343).
8. R-MDM: masked cross-entropy; three design choices ablated (2606.18022.txt lines 179-187): learned step embedding v(l)=W2·SiLU(W1·s_l+b1) of normalized loop progress (lines 179-181, 2085-2144); supervision averaged over ALL loops' logits wins (deep supervision; D.4, lines 2193-2201, 2295-2301); training loop schedule: reverse curriculum 10->1 wins big (T=1, Ls=5: 63.6% vs 21.2% fixed, 21.0% Poisson, 8.0% forward curriculum; lines 2062-2083).
9. Teacher forcing: all losses are against the ground-truth clean tokens. The model's own predictions return only at the hidden-state level (loop iteration, warm start) or as distillation targets (CoFRe L_CONS), never as re-read sampled tokens.

## 5. INFERENCE
1. LoopMDM: sweep loop count S on the same checkpoint, including beyond Smax; S=24 (trained Smax=12) keeps improving (lines 323-325, 421).
2. LoopMDM adaptive stop: stop looping when relative hidden-state change ||H(k)-H(k-1)||/||H(k)|| < eps=0.1; average loops drop 12 -> 5.1 (zero-shot), 5.2 (GenPPL), 4.9 (downstream) at nearly unchanged quality (Table 5, lines 575-588; eps sweep Table 6, lines 1158-1176).
3. CoFRe: per denoising step, iterate the fixed-point block N times (decreasing schedule across steps is best; F.10 Table 22, lines 2627-2648). Warm start: three-state reuse (3SR), h0 = gamma*h*_prev + (1-gamma)*h_pre: gamma=1 for unchanged visible tokens, gamma_mask=0.75->0.90 scaled by visible fraction for still-masked, gamma=0.2 for newly revealed (lines 373-389, C.2 1090-1095, Algorithm 1 lines 1106-1150).
4. CoFRe residual evidence: mean relative residual falls 75.97 -> 0.0180 within 4 iterations without reuse; with full reuse the initial residual is ~1984x closer (median 76.68 -> 0.0385); but "lower residual does not necessarily imply better generation" (F.12, lines 2780-2792). Full reuse alone can DEGRADE badly (entropy collapse to 2.209 at budget 768; Table 9, lines 1826-1827).
5. R-MDM: per denoising step run up to L loops with state FROZEN, emit logits after every loop, then commit (eq. 1 lines 153-161; Figure 6 lines 467-482). Decoding is a two-axis decision: how many loops, which tokens to commit.
6. R-MDM loop-stopping rules (F.2, lines 2509-2537): fixed; sched (linear L->1); entropy-gain stop when mean masked entropy gain < lambda (Sudoku lambda=0.01, Countdown-3 0.1, Countdown-5 0.05, Table 6 lines 2784-2793); hidden-drift stop (eps; Sudoku 0.20) — the hidden rule is cited to LoopMDM and "achieves similar quality at higher NFE cost" (lines 589-591).
7. R-MDM commit rules (F.3, lines 2546-2561): uniform; confidence (MaskGIT); entropy (greedy lowest-entropy set with sum H <= delta). Their entropy-entropy decoder (Algorithm 2, lines 2563-2575) uses entropy for BOTH axes; no T needs to be specified.
8. Entropy quality: pooled error rate rises 7% (near-zero entropy) to 85% (high entropy), AUROC 0.86; the first loop accounts for 60% of the entropy drop over ten loops (lines 564-578).
9. Caveat stated by the authors: a small entropy gain does NOT imply the two loops produce similar distributions — entropy is a scalar summary; the rule is empirical, not a convergence certificate (lines 575-576, 2532-2537).

## 6. THE LOOP (what is NEW each turn)
1. In all three works, during the inner loop the tokens and the mask pattern are FIXED; only the hidden state evolves. No new noise draw, no new tokens, no feedback of sampled tokens.
2. LoopMDM: input tokens and mask patterns stay fixed during the loop; only the hidden representation evolves (talk 12:43; paper eq. 4, H(k)=mid(H(k-1)), 2605.26106.txt lines 193-206). What each turn adds is MORE COMPUTE per token, spent as marginal sharpening.
3. R-MDM proves the precise sense: at a fixed state and commit set, extra loops "cannot change the dependence term" D_dep — they act only on the fidelity term D_fid (Lemma 4.1 + Remark A.8, 2606.18022.txt lines 323-338, 1424-1439). Measured: D_fid falls 6-43x from L=1 to L=5, then PLATEAUS (lines 429-431).
4. So the loop is NOT fed new information per turn; new information enters only across denoising steps (newly committed tokens change the state). The only "previous output fed back" is the hidden state: within a turn (all three), and across steps (CoFRe 3SR warm start, lines 342-346).
5. CoFRe consistency loss is self-distillation between noise levels of the same model (teacher stop-gradient), not the model eating its own samples (lines 318-326).
6. Measured loop gains: LoopMDM matches baseline NLL with 3.34x (FineWeb-Edu), 2.95x (OWT), 2.34x (LM1B) fewer training FLOPs at S>=6 (lines 276-279); beats its 14-layer baseline on GSM8K by +8.5/+8.1 points at S=16, and a 21-layer per-step-matched control by +2.7 (S=8) and +3.4 (S=16) (lines 441-448). R-MDM: Sudoku T=5 65.2%->93.6% VPR (L=5); Countdown-3 T=10 59.4%->92.4% (L=3); Countdown-5 T=30 15.6%->56.4% (L=10) (lines 265-272).
7. Loops also can HURT: LoopMDM's counterexample E — a correctly predicted token drifts to wrong under more loops, its NLL rising 0.75 -> 6.69 (Figure 8E, lines 1296-1301); oversmoothing at large loop counts (lines 1259-1262).
8. PROVEN vs MEASURED vs ARGUED. Proven: R-MDM Lemma 4.1/Theorem A.5/Corollary A.7 (decomposition; splitting commits lowers D_dep; loops cannot touch D_dep) (lines 323-334, 1331-1420); LoopMDM Example 1, the k-Clique separation — masked workspace + constant loops decides CLIQUE_k while a padding-free constant-loop model provably cannot, via AC0 circuit lower bounds (Appendix B, lines 929-1083) — explicitly framed as an illustrative separation, "we use this perspective only as an explanatory tool" (lines 966-970). Measured: all quality numbers, D_fid reductions, residual decreases, survival rates, entropy AUROC, Pareto fronts. Argued: the Sudoku intuition and the "masked positions as a workspace" reading; entropy as a stopping signal.
9. 'Equivalence' between looped and masked diffusion: no paper claims a looped model EQUALS an MDM. The only equivalence-like statement is cited theory — MDMs and padded looped transformers simulate each other in the finite-precision log-width setting (Svete & Sabharwal, cited at 2605.26106.txt lines 944-958) — used as intuition, with the authors stressing their architecture does not satisfy all its assumptions (lines 960-970). What the papers DO claim is compute-matched superiority or Pareto improvement, never identity.
10. R-MDM scope remark: Theorem A.5 is an identity plus a bound, "not an optimality result"; that loops monotonically reduce D_fid is an EMPIRICAL question and it fails beyond L=5 (Remark A.8, lines 1424-1429).

## 7. EARLY ERRORS
1. R-MDM error anatomy on Sudoku with exactly enumerable solution sets (Appendix E, lines 2304-2448): at small T, errors are fidelity errors amplified by big commits; recursion cuts them.
2. On unique-solution boards, one-shot decoding (T=1) completes 0.4% at L=1 but 97.9% at L=10 (Table 4, lines 2419-2432).
3. On multi-solution boards, recursion hits a DEPENDENCE FLOOR: at L=5 the model's joint-failure probability is 93-98% of a perfect-marginal sampler that still commits in parallel, and L=10 does not move it (lines 2420-2423). 83-88% of remaining parallel clashes are dependence errors — individually valid, jointly impossible values (lines 436-437).
4. Committed errors are NOT repaired: there is no remasking; a run dies at its first rule violation. Old-cell clashes are almost never the original mistake — in 97-100% of them the board was already uncompletable earlier (lines 2401-2402).
5. Once the dependence floor is reached, smaller commit steps beat more loops (Takeaway, lines 452-453; Figure 5a).
6. LoopMDM's drift counterexample (Figure 8E, lines 1296-1301) shows loops can also CREATE a late error from an early correct token; their adaptive stop is the mitigation.
7. LoopMDM attention: mask-to-mask attention rises with S and saturates near Smax=12 (Figure 5, lines 553-566); NLL gains from loops concentrate at INTERMEDIATE timesteps (lines 568-574) — consistent with CoFRe allocating more iterations early (F.10).

## 8. COST
1. LoopMDM: same parameters (170M / 125M); total training FLOPs matched by fewer updates (lines 264-266, 245-246). Baseline quality at 43% of training FLOPs on GSM8K (line 445). Hardware: 4x A100 for language; A100s for math (lines 1102, 1118). GPU hours: not stated.
2. CoFRe vs MDLM on OWT: params 104M vs 170M (-38.8%), training time ~123h vs ~139h (-11.5%), VRAM 93.44 vs 112.4 GiB/GPU (-16.9%); text trained on 8x H200 141GB (abstract lines 31-33; Table 7 lines 1766-1770; hardware lines 1588-1592).
3. CoFRe wall-clock: 1.12x-1.45x SLOWER than MDLM+SDTT at equal transformer-block budget (budget 96: 1.71s -> 2.47s), but reaches GenPPL<100 in 4.40-14.01s while MDLM+SDTT never does (F.11 Table 23, lines 2726-2744).
4. CoFRe conversion: 40k adaptation steps = 4% of the 1M-step pretraining; initialized from layer mapping (layer 1 -> pre, layer 6 -> shared block, layer 12 -> post), beats the from-scratch 1M-step FP-MDLM at every budget (lines 155-169, 478-509, 1352-1358, Table 8 lines 1787-1807).
5. CoFRe trade-off stated plainly: validation PPL is WORSE than MDLM (27.45 vs 23.07); the win is low-budget generation, not likelihood (Table 7, lines 1741-1744).
6. R-MDM sizes: Sudoku 6 layers/10.8M; Countdown 3 layers/5.5M; RNA 12 layers/33.7M (1x H200); TinyGSM 12 layers/161M (8x H200); Sudoku/Countdown on 1x A100-80GB (Table 2 lines 1975-1980; lines 1956-1958). GPU hours: not stated.
7. R-MDM compute accounting is NFE = sum of loops; at fixed forward-pass budget x=T*L, recursion beats steps: x=10 looped reaches 94.2% vs baseline 85.0%; x=15 matches the baseline's x=40 result (2.7x less compute); ceiling rises to 99.8% (lines 3104-3112).
8. R-MDM TinyGSM: fixed-entropy commit rule gets 24.0% GSM8K accuracy at 68.8 NFE instead of 768 — an 11x saving at equal accuracy (lines 3674-3679).

## 9. KEY NUMBERS (pin = paper txt line; talk pin = timestamp)
1. LoopMDM: 3.3x fewer training FLOPs to match NLL; +8.5 GSM8K points (abstract, 2605.26106.txt lines 26-28; 3.34x/2.95x/2.34x per corpus at lines 276-279).
2. LoopMDM ablation: baseline NLL 3.798; looping layers 1-2 gives 3.729; repeating ALL 12 layers gives 3.933 — WORSE than baseline (Table 4, lines 361-370). The talk garbled this as "3.97/3.798/3.933" (14:06-14:25); the paper's point is selective looping beats full looping.
3. LoopMDM zero-shot: PTB 108.5 -> 90.2 at S=12; gains on all 7 corpora, 0.3-18.3 points (Table 2, lines 316-319, 336-338).
4. LoopMDM downstream: 9 benchmarks, avg 40.0 -> 41.4 at S=12; BoolQ +10.8 (Table 3 lines 350-353, line 378).
5. LoopMDM Sudoku control: 1-layer baseline 10.9%, looped S=1 10.6%, errors 24 -> 7 -> 0 at S=1,2,3 (lines 508-517). Talk pins: 11:40-11:59.
6. CoFRe: GenPPL at budget 96: MDLM 830.82, FP-MDLM 375.63, MDLM+SDTT 193.05, CoFRe 101.79 (entropy 5.43 vs 5.58); at 768: 37.85 vs 47.04 (abstract lines 31-33; Table 2 lines 407-410; Table 9 lines 1822-1841; Table 13 lines 1950-1959).
7. CoFRe components: L_CONS is the main driver (375.63 -> 104.15 at budget 96); reuse alone is unstable and can collapse entropy to 2.209 (Table 9, lines 1826-1835, 1849-1856).
8. CoFRe images (ImageNette 256x256, 256 tokens): FID 174.1 -> 96.7 at budget 48; 30.0 -> 22.8 at 384; training 17h46m -> 9h08m; VRAM 72.45 -> 35.74 GiB (Table 2 lines 404-410; Table 15 lines 2081-2091). Talk said "ImageNet subset" (29:28); the dataset is ImageNette.
9. CoFRe 3SR movement distances: newly revealed 3.569, still-masked 0.253, already-visible 0.098 (Figure 3, lines 353-370). Talk pin 27:58-28:06.
10. R-MDM: Sudoku 9x9 VPR at T=5: 65.2% (baseline) -> 93.6% (L=5); Countdown-5 at T=30: 15.6% -> 56.4% (L=10) (lines 267-272, Table 12 lines 3272-3278).
11. R-MDM iso-FLOP: Sudoku T=5, 93.6% VPR with 10.8M params vs 77.8% with 53.1M; Countdown-4: (3x5)=70.2%, (3x10)=74.4% vs 69.4%/69.6% with 5-10x fewer params (lines 273-278; Table 13 lines 3313-3338).
12. R-MDM 25x25 Sudoku: 90% masked, T=100: 2.0% (baseline) -> 52.2% (L=3); at 70% masked, L=3 solves 100% at T=1 (lines 282-283, 3117-3130, Table 11 lines 3159-3183).
13. R-MDM decoding: best recursive beats non-recursive everywhere — Sudoku 80.7%->100% VPR, Countdown-4 50.0%->82.0%, RNA dZ 0.453->0.140 (69% of gap closed), TinyGSM 13.7%->24.0% (lines 689-694).
14. R-MDM entropy: AUROC 0.86 for entropy->error; first loop = 60% of the ten-loop entropy drop; D_fid cut 6-43x to L=5 then plateau (lines 429-431, 564-578).
15. LoopMDM adaptive stop: S 12 -> ~5 at eps=0.1 with quality held (Table 5, lines 578-581). Talk pin 44:02-45:03 (as one of the stopping rules).
16. Context (not their results): Ouro 1.4B/2.6B match up to 12B; "Loopy" 20B/2B active, 6B/0.6B active; Huginn-class 3.5B vs 50B (talk 1:41-2:40; identified as Ouro [81], Huginn [19] at 2605.26106.txt lines 885-892).

## 10. JUDGING
1. Fit metrics: NLL through the ELBO/NELBO, not the AR factorization (talk 6:40-7:01; LoopMDM eq. 3, lines 176-183).
2. Sample metrics: generative perplexity from GPT-2 Large; unigram entropy for diversity (CoFRe eq. 4-5, lines 1598-1636). CoFRe casts logits to float64 because low-precision sampling can make GenPPL "look better than it really is" (lines 1580-1584) — an explicit metric-integrity rule.
3. CoFRe also reports MAUVE (CoFRe beats MDLM at all budgets: 0.0138 vs 0.0106 at 96) and notes IDLM-MDLM beats CoFRe on GenPPL but with lower entropy (5.53->4.78), i.e., a quality-diversity trade (Table 10 lines 1876-1882; Table 14 lines 2031-2050).
4. Task metrics: Sudoku VPR (all rows/cols/blocks valid), Countdown RTR, RNA ViennaRNA dZ vs native, GSM8K EXECUTION accuracy (run the Python) (2606.18022.txt lines 602-613, 681-684, C.1-C.4).
5. Metric warning from the authors themselves: GenPPL can improve while entropy collapses to degenerate text; hence the +15% val-PPL stop rule and entropy reporting (CoFRe lines 2326-2343; talk 26:45-27:08).
6. Q&A warning: a good generation frontier does NOT imply reasoning strength (Andrea, talk 50:17-51:04); puzzle tasks and language modeling test different capabilities.
7. R-MDM metric caveat: task metrics are not monotone in the KL they analyze; parallel-clash rate is only a proxy for D_dep (Remark A.9, lines 1440-1451).

## 11. LIMITATIONS (authors' own)
1. LoopMDM: loop placement and stopping rule are manual; only 125-170M scale tested; WHY early-middle looping works is open; not yet combined with remasking/search (Appendix E, lines 1311-1363).
2. LoopMDM: input injection (Gaussian noise into mask embeddings, the AR recurrent trick) DEGRADES performance in MDMs (D.2, lines 1214-1231); log-normal Poisson loop sampling underperforms uniform (lines 1234-1246).
3. CoFRe: OWT/ImageNette scale only; recipe "partly heuristic"; consistency stage must be stopped to avoid entropy collapse; 3SR assumes monotonic decoding — remasking samplers need different rules; forward-pass counts do not translate to wall-clock (solver overhead) (Appendix A, lines 988-1011).
4. CoFRe: fixed-point architecture alone loses to plain MDLM at large budgets; the consistency loss is required (F.1.2, lines 1735-1737; Table 9).
5. R-MDM: established on structured tasks only; scaling to larger models and LESS STRUCTURED settings (open-ended language generation) is future work (lines 733-736).
6. R-MDM: loops cannot remove dependence error; beyond the floor, shrink the commit set instead (Takeaway, lines 452-453).
7. Q&A open problem: with left-to-right confidence samplers, unclear what looping does for late tokens when nothing unmasks early (Sanghyun, talk 51:49-52:36).
8. Alba in Q&A: cannot fully explain why weight reuse matched or beat distinct-weight baselines of equal depth on easy tasks (talk 52:41-54:08).
9. Andrea in Q&A: activation-similarity blocks inside a pre-trained MDLM (CKA: layers 6-12 nearly identical, similarity 0.998 within block, 0.060 across) are surprising and unexplained (talk 54:13-55:39; CoFRe Figure 6, lines 1326-1348).

## 12. FOR OUR DESIGN
1. Verdict: UNTESTED for our exact claim (no paper tests a code-writing model), with the "new information" premise CONTRADICTED and the early-stop half SUPPORTED by measurement.
2. The claim says each loop turn brings NEW information. All three papers design the opposite: state frozen, tokens and masks fixed; a turn adds only compute that sharpens marginals (2605.26106.txt lines 193-206; 2606.18022.txt eq. 1 + Lemma 4.1 discussion, lines 323-338, 369-374). Nothing new enters per turn.
3. PROVEN: at a fixed state and commit set, loops cannot reduce dependence error between co-committed tokens (R-MDM Theorem A.5; Remark A.8, lines 1424-1439). MEASURED: returns saturate — D_fid improves 6-43x to L=5, then plateaus (lines 429-431); LoopMDM's Smax ablation peaks at moderate values (Table 4c, line 367-370).
4. What loops demonstrably buy: better marginals per unit compute at TIGHT budgets — matched-FLOP NLL wins (lines 276-279), GSM8K +8.5 (lines 441-448), Countdown-5 15.6%->56.4% (lines 269-272), and a 2.7x compute reduction at equal quality (lines 3104-3112). Closest thing to our setting: R-MDM's TinyGSM writes executable Python; recursion lifted GSM8K execution accuracy 15.0%->24.2% and the entropy commit rule saved 11x NFE at equal accuracy (lines 3674-3679).
5. Early stop when confident: SUPPORTED, with a specific signal — stop on the ENTROPY GAIN between loops (dH < lambda), not on absolute confidence; entropy-entropy sits on or near the Pareto front on all four tasks (lines 579-593, 695-708); the hidden-state drift rule works too but costs more NFE (lines 589-591). LoopMDM's eps=0.1 drift rule halves average loops at held quality (Table 5, lines 578-581).
6. Two warnings for us. First, our own data says the body's confidence cannot PICK better drafts among 25 redraws; these papers use entropy to stop refinement and to pick commit SETS — never to pick among whole candidates; that use is untested anywhere. Second, loops can break an already-correct token (LoopMDM Figure 8E, lines 1296-1301), so an unbounded loop is unsafe without a stop rule.
7. What transfers most directly to our NCM/levels stack: CoFRe's checkpoint-conversion recipe — measure CKA between adjacent layers of our frozen body, find the redundant block, reuse one layer as a looped block, short KL-to-teacher adaptation (lines 1326-1358, 391-423). Our one-level-at-a-time decoder is a masked-generative walk, so R-MDM's two-axis decoding (loop-then-commit per level) is the drop-in frame (Figure 6, lines 467-482).
8. Net: our claim's first half should be REWORDED — the loop that works here brings no new information per turn, only more compute per token on a fixed state; new information comes from committing tokens between turns. The second half (early stop on confidence) is supported in the entropy-gain form, on Sudoku/Countdown/TinyGSM, not yet on code.

## 13. THE CHEAPEST TEST on our setup
1. Minute-scale, zero training: CKA analysis of our frozen Qwen2.5-Coder-1.5B body's 28 layers (CoFRe recipe, lines 1326-1358) to find whether a redundant late-layer block exists at all.
2. Under one hour, still zero training: at level 28, re-run the last 4 transformer layers L in {2,4,8} times on the hidden state before the head, codes and mask fixed (LoopMDM/R-MDM inference pattern, eq. 4 / eq. 1).
3. Measure: exact-match on 100 held-out pages (baseline 21/100) and teacher-forced nats given true codes to level 32; record mean head-entropy H_bar and its per-loop gain dH.
4. Decision rule to test their claim on OUR data: does accuracy saturate exactly when dH < lambda? If accuracy keeps rising while dH ~ 0, their stopping signal is broken for us — that is the specific claim to falsify.
5. If the no-train loop helps, the one-hour budget goes to a LoRA (rank 64) update of only the looped block with the standard loss on the final output (LoopMDM eq. 5 recipe, lines 222-235), then re-measure.
6. Readout against our known failure: also check whether looping creates a BETTER argmax walk than the current 20.28 answer-key score — the papers never test loop-as-draft-generator; if it fails, that matches our redraw result (best of 25 = 16.15) and confines loops to sharpening, not searching.

## 14. QUOTES (verbatim; paper quotes with txt line pins, talk with timestamps)
1. "we reuse these internal blocks uh multiple times during a single forward pass" — talk, 0:35.
2. "During the inner loop, the input token and mask patterns stay fixed while the hidden representation evolves" — talk, 12:43 (matches 2605.26106.txt lines 193-206).
3. "looping... cannot affect D_dep" (paraphrase of: "A loop leaves s and U untouched and changes only the marginals, so it cannot affect Ddep") — 2606.18022.txt lines 369-374.
4. "it is not an optimality result" — 2606.18022.txt line 1425.
5. "we use this perspective only as an explanatory tool" — 2605.26106.txt lines 966-967.
6. "MSE distance between these hidden states was the best metric" — talk, 26:19 (paper: hidden-state MSE best, Table 20, 2605.31215.txt lines 2418-2424).
7. "you cannot converge fully" — talk, 21:14 (paper: residual 0.0180 after 4 iterations, lines 2785-2788).
8. "adaptive looping reduces the average loop count from S = 12 to roughly five iterations" — 2605.26106.txt lines 583-585.
9. "the more looping were actually resulting in less errors" — talk, 39:48 (paper: D_fid down 6-43x to L=5, lines 429-430).
10. "spend computation only where further refinement remains useful" — talk, 49:03.
11. "lower residual does not necessarily imply better generation" — 2605.31215.txt lines 2790-2791.
12. "a small entropy gain does not imply that the two loops produce similar distributions" — 2606.18022.txt lines 2532-2537.

## 15. NOT STATED / NOT READ / UNVERIFIED
1. GPU hours for any of the three works: not stated (hardware and run lengths only).
2. YouTube "likes/views" checked only from the page snippet; no transcript beyond 55:43 exists.
3. The claimed GPT-6 "Astra" loop transformer (talk 2:57): rumor by the speaker's own admission ("no technical report available yet") — unverified, not a paper claim.
4. Talk's "survival rate in almost 90% with five loops at five decoding steps" (42:30-42:43): no matching number found in 2606.18022 (paper's survival figures: 14%->36% at T=8, 30%->65% at T=16, lines 440-441) — treat the 90% as talk-only.
5. Talk's "adaptive methods reach 100% Sudoku at the same or fewer passes" (47:01): paper best on 9x9 is 99.8% (lines 3111-3112); 100% occurs on 25x25 at 70/80% masking (Table 11, lines 3170-3176) and entropy-entropy is "(near-)perfect at single-digit NFE" (line 3401) — close but the talk overstates 9x9.
6. Talk's Countdown-5 "almost 50% with fewer passes via entropy-based methods" (47:54-48:07): paper's 56.4% best is fixed uniform L=10 at T=30; entropy-entropy is NOT the absolute best on Countdown-5 (lines 3272-3278, 3409-3413) — talk simplifies.
7. QA benchmark name in the talk's metrics slide ("Reading the N question answering", 7:17): not identified in any of the three papers; LoopMDM's downstream suite is the nine benchmarks of Table 3 — unresolved.
8. Speaker affiliations from the YouTube description (Alba EPFL, Andrea University of Basel, Sanghyun KAIST); the papers list Andrea Miele at LTS4, EPFL — affiliation differs between page and paper (Basel per YouTube description); unresolved.
9. Code availability: LoopMDM "code and weights will be publicly released" (abstract); CoFRe code at github.com/andreamiele/fp-mgm (line 77); R-MDM: no release statement found.
10. Nothing outside the three PDFs and the two web pages was read; no repository files were touched.
