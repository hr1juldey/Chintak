# Sheet: 3hBcmYkDXlE

STATE: complete — transcript read whole (1,943 lines) and paper read end to end (paper.txt lines 1-3,172; tail is generated samples).

## 1. The talk
1. id: 3hBcmYkDXlE.
2. Title: "S39 | Binary Discrete Diffusion: Candidate-set Diffusion for Logic and Planning Tasks".
3. Channel: Discrete Diffusion Reading Group; 39th session (0:03).
4. Speaker as heard: Rodrigo; collaborators Dimitri, Bernhard, Thomas, Aaron (0:44-0:50). Paper confirms: Rodrigo Casado Noguerales, Dimitri von Rütte, Bernhard Schölkopf, Thomas Hofmann, Aran Raoufi.
5. Length: last transcript timestamp 1:04:01 (Q&A included). Upload date: not found.

## 2. The paper
1. Title: "Binary Discrete Diffusion: Candidate-Set Diffusion for Logic and Planning Tasks" (paper.txt line 6-7).
2. Authors: Rodrigo Casado Noguerales, Dimitri von Rütte, Bernhard Schölkopf, Thomas Hofmann, Aran Raoufi; ETH Zurich, MPI for Intelligent Systems, ELLIS Institute Tübingen (paper.txt line 8-11).
3. arXiv:2610.28543v1 [cs.LG], 20 Oct 2026; 42 pages, 7 figures, 12 tables (paper.txt line 18; abs page Comments). Identity checked on https://arxiv.org/abs/2610.28543.
4. Read as PDF text: curl https://arxiv.org/pdf/2610.28543 -> papers/2610.28543.pdf (706,880 bytes), pdftotext -layout -> papers/2610.28543.txt, 3,172 lines, read end to end in pages 1-500 ... 2501-3173.

## 3. The idea in plain words
1. Masked and uniform diffusion erase a token's identity in one corruption event, so a position cannot say "probably 7, maybe 9" (paper.txt line 26-28, 86-87).
2. Candidate sets: the noisy state of a position is a SET of still-plausible tokens, pruned and reopened over time, like Sudoku pencil marks (paper.txt line 87-98).
3. "Binary" = the set is a binary membership vector over the vocabulary, one bit per token, 1 = in the set; a clean token is a singleton, i.e. the usual one-hot (paper.txt line 195-201; talk 8:03-8:49).
4. Two kernels: symmetric (bits flip both ways, a bit differs from clean with prob t/2, prior = uniformly random subset) and absorbing (only adds candidates, prior = all-ones full vocabulary) (paper.txt line 222-233, 296-308).
5. Each state has only V single-bit Hamming neighbors, so one V-way clean-token prediction gives all reverse rates in O(V); no 2^V enumeration (paper.txt line 99-101, 325-335).

## 4. TRAINING
1. CTMC on the binary cube; network takes (Zt, t) and outputs a V-way clean-token distribution per position; model rates = forward rate times a denoiser average (cavity parameterization) (paper.txt line 162-193).
2. Objective: path term of the negative ELBO, i.e. matching reverse jump rates; Bregman divergence Phi(a,b) = a log(a/b) - a + b (paper.txt line 148-155).
3. Corruption: symmetric — each bit keeps its clean value with prob 1-t, else resampled; absorbing — each inactive bit activates with prob (t-s)/(1-s) (paper.txt line 222-224, 296-297).
4. Self-conditioning: NO. Input is only (Zt, t); training is teacher forcing against clean tokens. No model prediction is fed back during training (paper.txt line 162-163; talk 56:53-58:05 — such feedback called "a lot like simplex diffusion", future work).
5. Time schedule: binary kernels destroy information ~logarithmically in t vs ~linearly for masked/uniform (paper.txt line 354-356). Logarithmic schedule "substantially improved optimization" for V >= 1024; made no difference at V <= 9 (logic tasks) (paper.txt line 390-394). All models also use adaptive gradient-RMS time sampling (paper.txt line 1572-1612).
6. Data: logic — Sudoku-Extreme 3.8M boards, Boxoban 10x10 with A* solutions (936k+42k train), random 4-colorable graphs 64 vertices (paper.txt line 2024, 2079-2094). Text — Text8 L=256 V=27 chars, TinyStories L=512 V=1024 BPE, OpenWebText L=1024 V=1024 BPE (paper.txt line 610-614).

## 5. INFERENCE
1. Reverse CTMC on a time grid; ancestral step = denoiser-averaged bridge, sampled as: draw clean proposal, then corrupt bits (paper.txt line 408-432).
2. Re-corruption step: average the forward kernel qs|0 over the denoiser instead of the bridge — it forgets the current state, so "re-corruption makes every position revisable at every step" (paper.txt line 441-454).
3. Confidence-guided Ψ-sampler: per position, mix ancestral and re-corruption with kappa_i (eq. 21, paper.txt line 456-466). Position confidence gamma: uncertain positions re-corrupted more; ordering tilt lambda: uncertain positions sent to HIGHER noise level; candidate confidence beta: reopen candidates with probability proportional to their stored denoiser probability raised to beta (paper.txt line 466-478; Algorithm 1 paper.txt line 480-497; App D paper.txt line 1615-1694).
4. Candidate confidence uses MEMORY: p_{i,u} is the denoiser probability from the most recent step at which u was in the set, not the current step (paper.txt line 1682-1684).
5. Early stop: NONE. Budgets are fixed grids, reference NFE 256 (Sudoku, Boxoban) and 64 (graph coloring); final decoding from the tempered denoiser at t1 (paper.txt line 522-524, 1693-1694). Confidence routes revision, it never stops the process.

## 6. THE LOOP
1. The reverse pass is the loop: N grid steps, each position updated every step.
2. New on each pass: a fresh noise draw for re-corrupted positions (old state discarded, proposal re-corrupted to level s_i); plus newly stored per-candidate confidences from the previous step (paper.txt line 456-478, 1682-1684).
3. Measured (Table 10, paper.txt line 2113-2130, sampler-only ablation on the SAME trained model): binary symmetric Sudoku hard: ancestral 59.22 -> re-corrupt 87.78 -> +candidate confidence 92.66. Uniform Sudoku hard: 60.37 -> 88.27 -> 89.90 -> 89.81. Boxoban binary symmetric hard: 64.17 -> 81.89 -> 84.14. Graph coloring binary symmetric hard: 4.70 -> 55.00 -> 64.13. So re-corruption alone is most of the gain on Sudoku/Boxoban; confidence matters most on graph coloring.
4. Proof status: gains are measured on models TRAINED under each kernel; the sampler stages change at inference only, but no model trained outside this family was tested.

## 7. EARLY ERRORS
1. Yes, by design: re-corruption biases the sampler away from earlier mistakes, since it drops the current-state term (paper.txt line 441-444).
2. Kernels with native revision (symmetric, uniform) beat absorbing and masked on all three tasks (paper.txt line 592-596; Table 1).
3. Largest margins on the hardest instances: masked diffusion nearly fails on 640-vertex graphs — 4.85 vs 64.13 for binary symmetric (paper.txt line 534, 596; talk 50:13-50:46: models are "a really good guesser" that keeps correct positions and revises errors over many passes).

## 8. COST
1. Logic models: 43M parameters, 12 layers, width 512, dense attention; 5 training seeds per kernel and task (paper.txt line 517-519; Table 3 paper.txt line 1801-1830).
2. Training steps: Sudoku 1M, Boxoban 2.5M, graph coloring 300k; batch 512; AdamW lr 1e-4 (Table 3). Text: 92M params (214M OpenWebText), 131B tokens each, steps 1M/500k/250k, batch 512 (paper.txt line 612, 2178-2180; Table 4).
3. Inference: reference 256 NFE (64 graph coloring); text MAUVE at NFE = L (paper.txt line 522-524, 1948-1949). Latency vs autoregressive: not stated; no AR baseline compared.
4. GPU hours: not stated.
5. Training and sampling are linear in V, O(L*V) per step (paper.txt line 99-101, 325-335).

## 9. KEY NUMBERS (each with pin)
1. Table 1 solve rates, full/hard (paper.txt line 531-534): binary symmetric 96.27/92.66 Sudoku, 94.29/84.65 Boxoban, 99.35/64.13 graph coloring; uniform 95.47/89.81, 92.38/78.73, 99.01/61.41; binary absorbing 91.24/81.08, 87.30/69.13, 98.83/54.77; masked 87.96/76.12, 91.26/75.47, 97.44/4.85.
2. Table 10 sampler ablation (paper.txt line 2114-2130): ancestral -> re-corrupt on Sudoku hard: binary symmetric 59.22 -> 87.78; uniform 60.37 -> 88.27; masked 50.75 -> 64.39. Graph coloring hard, masked: 0.00 -> 4.85 with confidence stages.
3. Hard subsets (paper.txt line 2077, 2085, 2093-2094): Sudoku <= 22 clues (4.1% of test); Boxoban >= 40 moves (19.8%); graphs 640 vertices, edge prob 0.02.
4. Text, 131B tokens per model (paper.txt line 612); MAUVE Table 2 (paper.txt line 630-632): Text8 binary symmetric 0.913 best; TinyStories uniform 0.904 best (binary symmetric 0.882); OpenWebText masked 0.871 best (binary symmetric 0.840).
5. Candidate-confidence memory ablation (paper.txt line 1685-1687): reopening by CURRENT denoiser probability drops binary symmetric Sudoku validation solve rate to 89.6%/85.2%, below position confidence alone at 95.2%.
6. Information schedule, V=1024 (paper.txt line 1564-1570): a linear schedule draws 95% of its times where less than half the information remains under binary symmetric (97% absorbing), vs 50% masked / 60% uniform; log schedule lowers this to 39%/46%.

## 10. JUDGING
1. Logic: solve rate, a sample counts only if it satisfies every constraint, one attempt per instance, no verifier, no selection (paper.txt line 520-522, 1913-1914).
2. Hard subsets chosen to de-saturate the benchmarks (paper.txt line 519-520); means with standard errors over 5 training seeds (paper.txt line 525).
3. Text: MAUVE primary, GPT-2 Large features, because GenPPL has "known failure modes" (paper.txt line 616-620); ELBO reported only for completeness since it "need not track the quality of the final samples, especially under non-ancestral samplers" (paper.txt line 503-506).
4. Metric misjudging: the authors themselves flag GenPPL and the ELBO as misleading under tuned samplers (paper.txt line 503-506, 616-620).

## 11. LIMITATIONS (stated by the authors)
1. Text: "No kernel leads on all three corpora" — binary symmetric best only on Text8, small margins (paper.txt line 623-627).
2. Binary absorbing underperforms throughout (Table 1, paper.txt line 533).
3. Candidate confidence helps only binary symmetric on Sudoku and binary absorbing on large graphs (paper.txt line 1958-1960); masked has no candidate to reopen (paper.txt line 1690-1691).
4. Embedding a set as a normalized sum may be too weak at larger scales; richer representations suggested (paper.txt line 710-711).
5. Scaling to larger models and "code, mathematics, and biological sequence design" is future work — no code experiments here (paper.txt line 711-713).
6. No comparison with recurrent reasoners (HRM, TRM) — different axis, "we do not compare against them directly" (paper.txt line 685-690, 1764-1770).

## 12. FOR OUR DESIGN
1. Verdict: SUPPORTS the loop half of the claim; UNTESTED the early-stop half. One-line verdict: SUPPORTS, with the stop rule untested.
2. Why SUPPORTS: the sampler-only loop whose turns bring NEW information (fresh re-corruption draws plus newly recorded confidences) is the biggest measured factor, on models trained just like our teacher-forced setups: Sudoku hard uniform 60.37 -> 88.27, masked 50.75 -> 64.39, graph coloring hard binary symmetric 4.70 -> 55.00 (Table 10, paper.txt line 2114-2130). The gains come from revising ONLY uncertain positions while keeping the rest — not whole-page redraws, which is why our 25 full-page redraws all lost to one argmax walk (our fact 5).
3. Why early-stop is untested: confidence enters only as routing (kappa_i, s_i, reopen weights); every run uses a fixed NFE grid and a final decode (paper.txt line 522-524, 1693-1694). The paper never stops when confident.
4. Warning pins for us: confidence must be accumulated across turns — one-step confidence fails to pick candidates (89.6/85.2 vs 95.2, paper.txt line 1685-1687), which matches our fact 6 (the body's one-shot confidence cannot pick its better drafts). And V matters: at V=1024 the wrong time schedule wastes 95% of training (paper.txt line 1564-1570) — a caveat if we ever train a candidate-set kernel over our 4,096 codes.
5. Committing early: the paper's core claim is that forced early commitment (masked/uniform/absorbing) is what loses; absorbing, which can only prune toward commitment, loses to symmetric everywhere (Table 1). Natural language IS in it (Text8/TinyStories/OpenWebText); code is NOT — named only as future work (paper.txt line 711-713).

## 13. THE CHEAPEST TEST (and: is anything usable for choosing among 4,096 codes at one level?)
1. Answer: yes, three training-free transplants; the full binary kernel is not usable without training.
2. Test A (target of the claim, <= 1 hour, 12 GB, no training): at levels 28-40 on ~100 new pages, keep top-k (k=8) codes per position as a candidate set instead of argmax; condition the NEXT level on the l2-normalized average of the candidates' code embeddings (the paper's set embedding, eq. 15, paper.txt line 336-343, needs no training since it reuses our codebook embeddings); commit a level only when its top-1 probability exceeds tau (stop-when-confident rule), else carry the set forward. Compare page accuracy and level accuracy against the argmax walk (21/100) and teacher-forced ceiling (82/100).
3. Test B (zero compute if draws are stored): on the existing 25 redraws of the 216 small holes, score candidate confidence WITH MEMORY — a code's confidence = its best or accumulated denoiser probability across the 25 turns — and check whether it picks the better drafts that one-shot confidence missed (our fact 6: better drafts exist on 154/216). The paper predicts memory is what makes confidence usable (paper.txt line 1685-1687).
4. Test C (optional, minutes): per-position remasking loop at one level — commit confident codes, re-decode only the uncertain ones, keep the rest fixed; this is the paper's re-corruption restricted to uncertain positions, and it is what the Table 10 gains actually reward (paper.txt line 441-454, 2114-2130).
5. What would falsify: Test A/B failing to beat the argmax walk / one-shot confidence would say the paper's loop effect needs a kernel trained for revisable states, i.e. UNTESTED territory for our frozen model.

## 14. QUOTES (verbatim, <= 25 words, each with pin)
1. "masked and uniform diffusion erase a token's identity in a single corruption event" (paper.txt line 26-28, abstract).
2. "a position cannot naturally express that several alternatives remain plausible" (paper.txt line 86-87).
3. "re-corruption makes every position revisable at every step" (paper.txt line 453-454).
4. "it need not track the quality of the final samples, especially under non-ancestral samplers" (paper.txt line 504-506).
5. "Without this memory, reopening in proportion to the current cavity or denoiser probability lowers binary symmetric diffusion's best Sudoku validation solve rate" (paper.txt line 1685-1687).
6. "they are like a very good heuristic guesser" (talk 50:25 — speaker on how the models solve logic tasks; not in paper text).

## 15. NOT STATED / NOT READ / UNVERIFIED
1. GPU hours, dataset download sizes, and wall-clock costs: not stated anywhere in the paper.
2. Latency or quality comparison against autoregressive decoding: not stated (only NFE budgets).
3. Talk-only claims not found in the paper text, hence unverified: the "correct token returns after being dropped" rate and the constraint-consistency metric (talk 39:00-40:00); App G (paper.txt line 2287-2290) shows trajectories qualitatively only.
4. Talk-heard "91%" (uniform Sudoku hard + confidence) and "88 to 93" (binary symmetric): paper prints 89.90/89.81 and 87.78 -> 92.66 (Table 10, paper.txt line 2114-2118) — talk roundings, superseded by paper numbers.
5. Companion theory paper "What does a discrete diffusion model learn?" (arXiv:2607.05381, paper.txt line 760-761): referenced, not read.
6. Figure 2/5/7 exact curves: read from captions and axis labels only.
7. Video upload date: not found in transcript; not searched online.
