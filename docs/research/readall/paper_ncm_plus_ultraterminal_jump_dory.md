# Batch: NCM paper text (2610.14162v1) + ULTRATERMINAL_STUDY + JUMP_RESEARCH + DORY_4B_BODY_ASSESSMENT

Read first-hand, every line. Repository read-only; this file is the only write. No GPU, no code run.

Files in this batch (paths relative to /home/riju279/Documents/code/Chintak):
1. docs/research/lit/ncm_2610.14162v1.txt — 2,430 lines (wc -l says 2,429: the last line is a bare form feed). Byte-identical to cache/papers/2610.14162.txt (cmp). Raw PDF-to-text of the arXiv v1 PDF; figure labels are triplicated by the extraction (L33-262) and equations are spread over several lines.
2. docs/research/ULTRATERMINAL_STUDY.md — 136 lines, 2026-12-02.
3. docs/research/JUMP_RESEARCH.md — 129 lines, 2026-12-01.
4. docs/research/DORY_4B_BODY_ASSESSMENT.md — 132 lines, 2026-12-02 (local receipt 22:58).
Total lines read: 2,827.

Tags: [measured] = a number produced by an instrument/benchmark that the file reports as its own measurement; [read] = a fact the file states (paper claim, model card, config, video) that this batch did not re-measure; [hypothesis] = a conjecture the file itself labels as unproven; [decision] = an owner ruling/choice recorded in the file. "L<n>" = the file's own line numbers. Paper equations: copied with the paper's symbols; where the extractor split an equation across lines I say "[reconstructed from layout]" and cite the raw lines. "absent" = the value is not in the text.

======================================================================
## A. docs/research/lit/ncm_2610.14162v1.txt — the NCM paper
======================================================================

### A.(a) What it is and scope
- Title: "Next-Concept Modeling: Fast, Parallel Coarse-to-Fine Text Generation" (L1-2). Authors: Hermann Kumbong*, Ishan S. Khare*, Iddah Mlauzi, Andrew Woen, Charles Ding, E. Kelly Buchanan, Simran Arora†, Azalia Mirhoseini†, Christopher Ré† (L3-5); * equal contribution, † equal senior authorship (L269-270); Stanford CS (1), Stanford EE (2), Together AI (3) (L6-16). arXiv:2610.14162v1 [cs.CL] 9 Oct 2026 (L10). Code: https://github.com/HazyResearch/ncm (L17). Correspondence {kumboh, iskhare}@stanford.edu (L271).
- Scope: a two-stage text-generation framework (multiscale residual VQ-VAE tokenizer + a transformer that generates code levels coarse-to-fine, all codes of a level in parallel). Evaluated at ~100M generator parameters on three unconditional datasets (TinyStories, LM1B, OpenWebText), two conditional tasks (WMT14 De–En translation, XSum summarization) and one reasoning task (Sudoku); scaling probe to 725M on LM1B. Text only — no code, no diffs, no editing benchmark anywhere in the paper.
- Structure: Abstract L19-31; Fig 1 L33-268; Fig 2 paradigm comparison L276-313; §1 L316-379; §2 L382-442; Fig 3/4 L394-491; §3 L493-628; §4 L634-946; §5 L952-965; Acknowledgments/funding L968-995; References [1]-[52] L1001-1210; Appendix contents L1216-1260; A ELBO L1266-1354; B Datasets L1357-1371; C Architecture L1374-1459; D Baselines L1462-1493; E Additional results L1496-1551; F Ablations L1554-1885; G Tokenizer analysis L1889-1930; H Probing the hierarchy L1936-2094; I Limitations L2100-2111; J Samples L2114-2424.

### A.(b) Method, in prose a non-reader can follow (with line refs)
**The problem it attacks (L316-356).** Diffusion language models (DLMs) promise parallel sampling but suffer from three things: (i) many sampling steps — cutting passes degrades quality (Fig 5); (ii) expensive steps — the full length-L sequence is processed at every step and bidirectional attention prevents AR-style KV caching [10,11]; (iii) large training budgets — DUO and MDLM are trained on OpenWebText for 1M steps processing over 500B tokens (L333-335). Existing fixes (few-step samplers, distillation [12,14,15]) add training stages and lose diversity (lower Gen-PPL bought with lower unigram entropy) (L337-343). Block-autoregressive diffusion gets KV caching back but pays with sequential blocks (L347-349).

**The idea (L350-356, Fig 2 L276-313).** Next-token prediction is L steps of one token; masked diffusion is T steps of all L positions; NCM is K steps of ℓk positions, K ≪ L. A tokenizer turns the text into K "levels" of discrete codes, level 1 short (coarse) and level K = L codes long (fine). A transformer then writes level 1 (all its codes at once), then level 2 (all at once, conditioned on what levels 1..k−1 reconstruct), and so on to level K. The final cumulative reconstruction is decoded to tokens. "The term concept here refers to the information carried by the coarse levels of the hierarchy" (L499-500).

**Stage 1 — the tokenizer (§3.3, L556-592; Fig 4a L448-486).** An encoder Eϕ maps the L tokens to L latent vectors of width d (eq 6). Starting from z(0)=z and ẑ(0)=0, each level k downsamples the current residual to ℓk vectors (eq 7), snaps each to the nearest entry of that level's codebook Vk (eq 7), maps the chosen vectors back to length L with a reconstruction operator Rk, adds that to the cumulative reconstruction and subtracts it from the residual (eq 8). Codebooks get progressively longer: ℓ1 < ℓ2 < … < ℓK = L (L538). The decoder turns any partial reconstruction ẑ(k) into token distributions at all L positions (L573-574). Training uses **nested dropout** [39]: for each sample a cutoff k ∈ {1..K} is drawn and only the first k levels are kept, so that early levels are forced to carry meaning rather than leaving it to the fine levels (L577-581). The loss (eq 9) is token cross-entropy at the sampled cutoff plus two MSE terms (commitment, weighted by β, and latent-quantization), both with stop-gradient; a straight-through estimator passes gradients through quantization to the encoder (L583-592). β's numeric value: absent in the text. The tokenizer is then **frozen** (L495-496, L1375).

**Stage 2 — the generator (§3.4, L594-628; Fig 4b).** With the tokenizer frozen, a plain transformer is trained from scratch (nothing in it is pretrained; "We train a separate tokenizer and generator for each dataset" L652-653) to predict every code of every level. The factorisation (eq 4-5): pθ(r1:K) = Πk pθ(rk | ẑ(k−1)), and within a level the codes are independent given the reconstruction, so all ℓk codes come out of one forward pass. Input at level k = the cumulative reconstruction ẑ(k−1) resized to ℓk positions and projected to the hidden width (Algorithm 1 line 5; L1456-1458). Attention is **block-diagonal** in the unconditional case: each level's input block attends only to itself, because the input already summarises all earlier levels (L489-490, Fig 11d L1712-1715). **Conditioning corruption**: during training a fraction of the *input* codes are replaced by uniformly drawn codes from the same level's codebook while the *labels* stay clean, with a different rate per level (L598-601); the ablation (F.3) finds a linearly decreasing rate across levels works and the mean rate used is 0.50 (L1675, L1821). Loss (eq 10): cross-entropy per code, weighted by wk ∝ ℓk^(−α); α=0 weights every code equally (what the ELBO gives), α=1 weights every level equally (L608). Training predicts all K levels in one forward pass (Algorithm 1); generation is K sequential passes (Algorithm 2). Output tokens are chosen by **argmax** over the decoder's distributions (Algorithm 2 line 10).

**Conditional generation (L625-628).** A prefix-LM pattern: prompt tokens are embedded with the frozen VQ-VAE encoder's own token-embedding table and projected; prompt positions attend to each other; each target block attends to the prompt and itself; prompt positions never attend to targets. For XSum and WMT14 the generator is first trained on unpaired text and then on source–target pairs, with the target-length and level schedules unchanged (L1376-1378).

**Test-time options (F.4, L1829-1885).** Classifier-free guidance uses VAR's per-scale mix of conditional and unconditional logits with weight w (L1833-1835); one CFG step is counted as two function evaluations (L750-751). MBR decoding draws K candidates and keeps the one with the highest average similarity to the rest (L1858-1859).

**Why the authors say it works.** (1) conditioning corruption, (2) block-diagonal attention (15.41 vs 19.63 Gen-PPL against block-causal, Table 9), (3) the ELBO form of the loss (Appendix A: with clean conditioning and α=0 the generator loss is the negative generation term of the ELBO divided by the total number of codes N = Σk ℓk, L1348-1352). The bound does not include nested dropout or the quantization losses, and corruption or nonuniform weights change the objective (L1352-1354).

### A.(b) Equations, copied exactly
- Eq (1) L503-506: zqi = arg min_{e∈V} ‖zi − e‖²₂ ; V = {e1,…,e_|V|}, ej ∈ Rd, z ∈ R^{L×d}.
- Eq (2) L511-521: ẑ(k) = ẑ(k−1) + ek(rk), z(k) = z − ẑ(k), with z(0) = z, ẑ(0) = 0; ek(rk)i = ek,ri. Then ẑ(K) = Σ_{k=1}^{K} ek(rk) approximates z (L524).
- Eq (3) L534-536: r1:K = (r1, …, rK), rk ∈ {1, …, |Vk|}^{ℓk}, with ℓ1 < ℓ2 < ··· < ℓK = L.
- Eq (4) L539-544: pθ(r1:K) = Π_{k=1}^{K} pθ(rk | ẑ(k−1)).
- Eq (5) L545-551: pθ(rk | ẑ(k−1)) = Π_{i=1}^{ℓk} pθ(rki | ẑ(k−1)).
- Eq (6) L558-560: z = Eϕ(x) ∈ R^{L×d}.
- Eq (7) L561-565: uk = Downk(z(k−1)) ∈ R^{ℓk×d}, rki = arg min_{j∈{1,…,|Vk|}} ‖uik − ek,j‖²₂.
- Eq (8) L567-569: ẑ(k) = ẑ(k−1) + Rk(ek(rk)), z(k) = z − ẑ(k); ek(rk) ∈ R^{ℓk×d}; ẑ(k), z(k) have shape L × d (L571-572).
- Eq (9) L577-592 [reconstructed from layout]: Ltok = −(1/L) Σ_{i=1}^{L} log pψ(xi | ẑ(k)) + β MSE(z, sg[ẑ(k)]) + MSE(sg[z], ẑ(k)). "The VQ terms combine a commitment loss and a latent quantization loss, both measured by mean squared error (MSE). Here sg denotes stop-gradient and β weights the commitment term." Straight-through estimator to the encoder (L589-592). β value: absent.
- Eq (10) L602-608 [reconstructed from layout]: LNCM = − Σ_{k=1}^{K} Σ_{i=1}^{ℓk} wk log pθ(rki | z̃(k−1)), wk = ℓk^{−α} / Σ_{j=1}^{K} ℓj^{1−α}. z̃(k−1) = the cumulative reconstruction from corrupted codes. "With α = 0, all code positions have equal weight, and with α = 1, each level has equal weight."
- Algorithm 1 (training step) L611-622, verbatim: Require: Text x, frozen tokenizer, θ / 1: Encode x into target codes r1:K / 2: Uniformly replace codes to obtain r̃1:K / 3: z̃(0) ← 0 / 4: for k = 1,…,K do / 5: Resize and project z̃(k−1) to ℓk inputs / 6: z̃(k) ← z̃(k−1) + Rk(ek(r̃k)) / 7: end for / 8: Predict all levels in one forward pass / 9: Compute LNCM against r1:K / 10: Update θ using the loss gradient.
- Algorithm 2 (generation) L611-622, verbatim: Require: Frozen tokenizer, generator pθ / 1: ẑ(0) ← 0 / 2: for k = 1,…,K do / 3: Resize ẑ(k−1) to ℓk positions / 4: Project the resized vectors to the hidden width / 5: Predict code distributions in one forward pass / 6: Sample all ℓk codes rki in parallel / 7: ẑ(k) ← ẑ(k−1) + Rk(ek(rk)) / 8: end for / 9: Decode ẑ(K) to token distributions / 10: Select output tokens by argmax.
- Eq (11) L1277-1284 [reconstructed]: ẑ(0) = 0, ẑ(k)(r1:k) = Σ_{j=1}^{k} Rj(ej(rj)).
- Eq (12) L1287-1293: pψ(x | r1:K) = Π_{n=1}^{L} pψ(xn | ẑ(K)(r1:K)).
- Eq (13) L1294-1302: pθ(r1:K) = Π_{k=1}^{K} pθ(rk | ẑ(k−1)) = Π_{k=1}^{K} Π_{i=1}^{ℓk} pθ(rki | ẑ(k−1)), with ẑ(k−1) = ẑ(k−1)(r1:k−1).
- Eq (14) L1307-1309: pθ,ψ(x, r1:K) = pψ(x | r1:K) pθ(r1:K); pθ,ψ(x) = Σ_{r1:K} pψ(x | r1:K) pθ(r1:K).
- Eq (15) L1313-1315: q(r1:K | x) = 1{r1:K = r*1:K(x)} (deterministic nearest-neighbour assignment with a fixed tie-break rule, zero entropy).
- Eq (16) L1318-1323: LELBO(x) ≡ E_{q(r1:K|x)}[log pθ,ψ(x, r1:K) − log q(r1:K | x)] = log pψ(x | r*1:K) + log pθ(r*1:K) ≤ log Σ_{r1:K} pψ(x | r1:K) pθ(r1:K) = log pθ,ψ(x).
- Eq (17) L1329-1336: LELBO(x) = Σ_{n=1}^{L} log pψ(xn | ẑ*(K)) + Σ_{k=1}^{K} Σ_{i=1}^{ℓk} log pθ(r*ki | ẑ*(k−1)) (labelled "reconstruction" + "generation").
- Eq (18) L1342-1344: log pθ,ψ(x) − LELBO(x) = DKL(q(r1:K | x) ‖ pθ,ψ(r1:K | x)) = −log pθ,ψ(r*1:K | x) ≥ 0. Tight iff the posterior puts probability one on the tokenizer's hierarchy (L1345-1346).
- Loss-weight identity L1741: wk ∝ ℓk^(−α).

### A.(c) Every number in the paper (unit, hardware, condition)
**Headline claims (Abstract L26-31; §1 L361-376; §5 L956-965):**
- [read] Better Gen-PPL than the strongest DLM on LM1B while running 21× faster, matched parameter scale (L26-28); competitive with strongest DLM on OpenWebText at 10× faster (L28-29); matches strongest DLM ROUGE-L on XSum at 31× faster (L29-30); Sudoku beats AR and diffusion at all difficulties with fewer NFE (L30-31).
- [read] 4–11× fewer NFE on the three unconditional datasets; ~6–16× fewer NFE than unguided baselines on WMT14/XSum (L363-366); 10–31× faster generation (L370-371); MBR gives "about 7% higher ROUGE-L than the strongest summarization baseline within the same sampling-time budget" (L371-373); 4–5× fewer training tokens than strong diffusion baselines on LM1B and OWT, tokenizer included (L374-376). Generators ≈100M parameters (L357, L653).

**Table 1 — tokenizer quality (L660-668), [read], held-out text, full hierarchy:**
| | OWT | LM1B | TinyStories | XSum | WMT14 | Sudoku Easy | Med | Hard |
| Recon. acc. (%) ↑ | 99.99 | 99.86 | 99.98 | 99.79 | 98.79 | 100.00 | 100.00 | 100.00 |
| Utilization (%) | 83.10 | 89.31 | 90.12 | 86.20 | 61.89 | 80.73 | 83.85 | 80.73 |
Utilization = mean percentage of codebook entries used across levels; range "62% to 90%" (L676). Reconstruction errors "often involve substitutions of related words or entities" (L674-675).

**Table 8 — unconditional generation, Gen-PPL under GPT-2-large (lower better), H = mean per-sample unigram entropy (L1529-1551), [read]:**
| Type | Method | TinyStories NFE / PPL / H | LM1B NFE / PPL / H | OWT NFE / PPL / H |
| – | Data | – / 9.67 / 3.96 | – / 53.51 / 4.31 | – / 14.15 / 5.44 |
| AR | Sample | 128 / 8.89 / 4.01 | – | 1024 / 35.45 / 5.58 |
| AR | Greedy | 128 / 5.34 / 4.06 | – | 1024 / 1.07 / 1.65 |
| Disc. | MDLM | 128 / 17.89 / 4.03 | 128 / 115.45 / 4.33 | 1024 / 105.15 / 5.63 |
| Disc. | Duo | 128 / 19.63 / 4.01 | 128 / 97.30 / 4.30 | 1024 / 77.69 / 5.55 |
| Disc. | SEDD | – | – | 1024 / 101.43 / 5.61 |
| Disc. | Eso-LM | – | – | 1024 / 131.96 / 5.65 |
| Cont. | RDLM | – | 128 / 295.40 / 4.35 | – |
| Cont. | CANDI | 128 / 22.74 / 4.03 | 128 / 124.64 / 4.34 | 1024 / 143.13 / 5.71 |
| Cont. | FLM | 128 / 57.50 / 4.17 | 128 / 112.33 / 4.33 | 1024 / 62.23 / 5.33 |
| Cont. | S-FLM | 128 / 95.25 / 4.08 | – | 1024 / 123.87 / 5.52 |
| Cont. | FMLM+ | 128 / 15.43 / 3.90 | – | 128 / 66.60 / 5.21 |
| Ours | NCM | 12 / 15.41 / 3.98 | 12 / 93.05 / 4.31 | 32 / 83.12 / 5.42 |
Caption: "Lower Gen. PPL at an entropy below that of the data, as for FLM and FMLM+ on OpenWebText, partly reflects reduced diversity." Reading the table straight: on OWT, NCM (83.12) is behind Duo (77.69), FLM (62.23) and FMLM+ (66.60) — "competitive" is the paper's word, not "better"; on LM1B NCM (93.05) beats Duo (97.30); on TinyStories NCM (15.41) ties FMLM+ (15.43). AR at 128 NFE is far lower on TinyStories (8.89) and AR greedy collapses entropy (1.65 on OWT).
- Fig 5 labels (L685-718): "11× fewer NFE" on TinyStories and LM1B; "10× faster" on OWT; OWT x-axis = seconds per 1,024-token sequence, batch 16.
- Reference model check, Table 7 (L1506-1518), [read], five seeds × 256 samples, LM1B: RDLM 108M/66B: 179.54 / 315.40 / 1293.67 / 379.00 / avg 541.90; CANDI 139M/66B: 67.75 / 99.96 / 208.59 / 125.87 / 125.54; MDLM 139M/66B: 63.63 / 91.84 / 186.53 / 115.25 / 114.31; DUO 139M/66B: 55.08 / 77.24 / 141.16 / 96.59 / 92.52; FLM 139M/66B: 68.08 / 89.20 / 150.11 / 110.98 / 104.59; NCM 97M/13.36B: 59.69 / 75.23 / 106.41 / 91.64 / 83.24 (columns Mistral-7B, Llama-3.1-8B, Gemma-2-9B, Qwen-3-14B, Avg). Baselines 128 steps, NCM 12 steps (L1516). Under Mistral-7B DUO (55.08) is below NCM (59.69); NCM is lowest on the other three and on the average. Text: "NCM has the lowest average Gen. PPL, using approximately 5× fewer training tokens and 12 sampling steps rather than 128" (L1503-1504).

**Table 2 — conditional generation (L757-784), [read]; Size = task-specific generator parameters; NFE = generator calls per output; † = results from Hu et al. [13]:**
| Type | Method | WMT14 Size | BLEU↑ | NFE↓ | XSum Size | R-1↑ | R-2↑ | R-L↑ | NFE↓ |
| – | AR† | 99M | 25.2 | 64 | 99M | 30.5 | 10.2 | 24.4 | 64 |
| Diff. | MDLM† | 99M | 18.4 | 64 | 99M | 33.4 | 11.6 | 25.8 | 64 |
| Diff. | DUO† | 205M | 21.3 | 64 | 205M | 31.4 | 10.1 | 25.0 | 64 |
| Diff. | E2D2† | 99M | 24.8 | 64 | 99M | 28.4 | 8.3 | 22.0 | 64 |
| Diff. | SeqDiffuSeq† | – | 21.3 | 64 | – | 19.3 | 1.7 | 14.1 | 64 |
| Flow | ELF | 140M | 17.2 | 64 | 140M | 34.2 | 11.1 | 26.4 | 64 |
| Flow | AURORA-LM | – | – | – | 130M | 34.7 | 12.2 | 26.6 | 128 |
| Ours | NCM | 120M | 22.6 | 11 | 88M | 35.0 | 12.8 | 28.0 | 8 |
| With guidance / MBR | ELF | 140M | 26.4 | 128 | 140M | 36.0 | 12.2 | 27.8 | 128 |
| | AURORA-LM | – | – | – | 130M | 36.3 | 13.4 | 28.6 | 184 |
| | NCM + CFG | 120M | 23.9 | 22 | 88M | 35.3 | 13.0 | 28.2 | 16 |
| | NCM + MBR | 120M | 25.2 | 132 | 88M | 37.3 | 14.0 | 29.6 | 128 |
Prose (L743-751): without guidance NCM beats AURORA-LM on all three XSum ROUGE with 16× fewer NFE; on WMT14 it trails only E2D2 while using 5.8× fewer NFE; NCM+MBR beats AURORA-LM+CFG on all three XSum metrics with fewer NFE (128 vs 184). CFG counts as two NFE per step (L750-751).

**Table 3 — Sudoku, completely solved boards (%) (L788-806), [read]; easy/medium/hard = 40/35/30 clues; baselines from Agarwal et al. [49]:**
| Type | Method | Size | NFE↓ | Easy | Med. | Hard |
| AR | Sample | 25M | 128 | 13.9 | 5.1 | 0.6 |
| AR | Greedy | 25M | 128 | 14.6 | 5.1 | 1.0 |
| Disc. | MDLM | 29M | 128 | 92.0 | 77.1 | 30.2 |
| Disc. | DUO | 29M | 128 | 96.3 | 84.7 | 58.4 |
| Disc. | CANDI | – | 128 | 79.3 | 45.9 | 16.7 |
| Cont. | FLM | 29M | 128 | 94.2 | 82.7 | 44.5 |
| Cont. | S-FLM | 29M | 128 | 94.8 | 85.2 | 45.0 |
| Cont. | FMLM+ | 29M | 16 | 97.7 | 92.8 | 81.3 |
| Ours | NCM | 25M | 12 | 99.5 | 96.5 | 86.1 |
- Fig 1c labels (L62-73): NCM 100% solved; FMLM+ ~75; DUO, MDLM, ELF+CFG, AURORA-LM ~25-50 at Hard.

**Scaling (§4.5, Fig 6a, L812-864):** [read] generators of 97M, 317M and 725M parameters on LM1B, all sharing one frozen tokenizer; Gen-PPL improves with size at fixed generator training-token budget (x-axis 2–7 B training tokens, y-axis 80–120 Gen-PPL; exact per-size values absent — figure only); entropy labels H=4.31 (NCM-97M), H=4.34 (NCM-317M), H=4.34 (NCM-725M) (L825-840, assignment by order of labels). Scaling plots exclude the tokenizer (L850, L1454-1455).
**Test-time scaling (Fig 6b L812-853):** MBR with K candidates; K ∈ {1,4,16,64,256} (Fig 15 L1877); +4.48 ROUGE-1 from K=1 to K=256 (L1860); main-table settings K=16 on XSum (128 NFE) and K=12 on WMT14 (132 NFE) → 29.6 ROUGE-L and 25.2 BLEU (L1861-1862). Fig 15 axes: BLEU 22–27, R-1 34–39, R-2 12–15, R-L 27–30 (L1863-1877). CFG (Fig 14 L1837-1856): all three ROUGE peak at w=0.5 (the Table 2 setting); BLEU peaks at w=1.0; CFG helps WMT14 more than XSum.

**Efficiency (§4.6, L873-908):** [read] wall-clock for generating 1,024 sequences at batch size 16 on a **single NVIDIA H100 SXM 80GB**: LM1B 11× fewer NFE than DUO and 21× faster at better Gen-PPL; XSum 16× fewer NFE than AURORA-LM and 31× faster at comparable ROUGE; speedups from both fewer NFE and lower average cost per step (L879-887). Training tokens: LM1B tokenizer+generator 13.36B vs baselines' 66B ≈ 4.9× fewer (L898-900); Fig 7 bars NCM/RDLM/CANDI/MDLM/DUO/FLM with Gen-PPL labels 93.1 / 295.4 / 124.6 / 115.5 / 97.3 / 112.3 (L893-904; labels match Table 8; the NCM label sits lower in the extracted text because its bar is shortest). "These budgets measure token exposure, not FLOPs" (L1455). [verified here: 25,957×2,048×128 = 6.80B, 100,000×512×128 = 6.55B, total 13.36B; 78,432×768×1,024 = 61.68B, 250,000×256×1,024 = 65.54B, total 127.22B; 66/13.36 = 4.94.]

**Table 4 — datasets (L1361-1371), [read]:** OWT: GPT-2 tokenizer, null prefix, L=1,024. LM1B: bert-base-uncased, null prefix, L=128. TinyStories: custom BPE, null prefix, L=128. XSum: GPT-2, article context (512), L=48. WMT14: Qwen3-0.6B tokenizer, German context (96), L=64. Sudoku: FMLM+ [49] tokenizer, puzzle context, L=89. Target length L = ℓK.

**Table 5 — tokenizers (L1388-1416), [read], columns OWT / LM1B / TinyStories / XSum / WMT14 / Sudoku:**
- Text vocab size (incl. unused padding rows): 50,304 / 30,528 / 8,192 / 50,304 / 151,680 / 12
- Target length L: 1,024 / 128 / 128 / 48 / 64 / 89
- Levels K: 32 / 12 / 12 / 8 / 11 / 12
- Codebook |Vk|: 4,096 / 8,192 / 4,096 / 4,096 / 4,096 / 16
- Latent width d: 384 / 384 / 384 / 384 / 384 / 256
- Encoder blocks: 0 / 0 / 0 / 0 / 0 / 0 (the encoder is an embedding table only)
- Decoder blocks: 1 / 4 / 1 / 1 / 1 / 1; decoder attention heads 6 / 6 / 6 / 6 / 6 / 4
- Dropout: 0.3 / 0.1 / 0.3 / 0.1 / 0.1 / 0.3
- Parameters: 111.2M / 111.40M / 36.43M / 60.63M / 144.00M / 14.90M
- Training updates: 78,432 / 25,957 / 30,000 / 120,001 / 60,000 / 10,000; global batch 768 / 2,048 / 4,096 / 4,096 / 4,096 / 1,024
- Peak LR 3e-4 / 3e-4 / 5e-4 / 5e-4 / 5e-4 / 5e-4; LR floor 3e-5 / 3e-5 / 5e-5 / 5e-5 / 5e-5 / 5e-5; warmup 1,000 / 1,000 / 1,000 / 1,000 / 1,000 / 500
- AdamW β1 0.9 (all); β2 0.95 / 0.99 / 0.95 / 0.95 / 0.95 / 0.99; weight decay 0.01 / 0.05 / 0.01 / 0.01 / 0.01 / 0.01; grad clip 1 (all)
- Codebook EMA decay 0.99 / 0.99 / 0.95 / 0.95 / 0.95 / 0.99; nested dropout 0.5 / 0.7 & 0.3 / 0.5 / 0.5 / 0.5 / 0.5 (LM1B trains on the complete and a truncated hierarchy weighted 0.7 and 0.3; nested dropout = probability of dropping the finest levels, L1414-1416).

**Table 6 — generators (L1424-1447), [read], same column order:**
- Parameters 94.65M / 97.07M / 88.61M / 88.02M / 119.96M / 25.46M; transformer blocks 12 / 12 / 12 / 12 / 12 / 8; hidden width 768 ×5 / 512; heads 12 ×5 / 8; head dim 64 (L1458-1459)
- Prefix length P: 1 / 1 / 1 / 512 / 96 / 91; RoPE base 1e5 / 1e4 / 1e5 / 1e5 / 1e5 / 1e4; dropout 0.1 / 0.1 / 0.1 / 0.3 / 0.1 / 0.1
- Training updates 250,000 / 100,000 / 50,000 / 350,000 / 150,000 / 50,000; global batch 256 / 512 / 2,048 / 512 / 2,048 / 1,024
- Peak LR 3e-4 (all); LR floor 3e-5 (all); warmup 500 / 1,000 / 500 / 500 / 500 / 1,000; β1 0.9 (all); β2 0.95 ×5 / 0.99 (Sudoku); weight decay 0.1 / 0.1 / 0.1 / 0.1 / 0.01 / 0.01; grad clip 1 (all)
- Block = self-attention then feed-forward; resized ẑ(k−1) and prompt embeddings projected to hidden width before the first block (L1456-1458). XSum/WMT14 settings describe the conditional phase (L1446).
- Common to all experiments: seed 42, BF16 mixed precision, torch.compile (L1380).
- Note: NFE in Tables 2/3/8 equals K for every dataset (OWT 32, LM1B 12, TinyStories 12, XSum 8, WMT14 11, Sudoku 12).

**Ablation numbers (Appendix F, TinyStories unless stated), [read]:**
- F.1.1 Number of levels (L1561-1619): K ∈ {4, 8, 16, 32}, linear schedule 1→128, each with its own tokenizer (4,096 codes/level, 40k steps) and a 10k-step generator, **no corruption**; Gen-PPL over 512 samples × several seeds, GPT-2-Large; reference 9.67 / H 3.96. Result: Gen-PPL falls as K grows with diminishing returns; H labels K=4 4.22, K=8 4.15, K=16 4.11, K=32 4.08; relative Gen-PPL drops −52%, −32%, −20% printed on Fig 9b (which pair each belongs to is not recoverable from the extracted layout); all four ladders reconstruct ≥ 99.95% of tokens; exact Gen-PPL per K absent. "Adding corruption may narrow the gaps between hierarchies" (L1618-1619).
- F.1.2 Level schedule (L1621-1667): linear, quadratic, square-root, logarithmic, exponential, cosine; K=12, 1→128, integer rounding; Gen-PPL at 10k steps. Fig 10b values: 196.7 (H 4.21), 168.2 (H 4.20), 88.4 (H 4.09), 77.8 (H 4.06), 59.6 (H 4.05), 57.7 (H 4.08). The text layout ties 196.7 to Square-root and 168.2 to Logarithmic (L1628-1631); which of the remaining four belongs to Lin/Quad/Exp/Cos is not recoverable. Which schedule the main models use: **absent** in the text.
- F.2.1 Attention (Table 9, L1681-1689), 12-level tokenizer, mean corruption 0.50: Block-causal 19.63 / H 4.01 / 7.90 s; Sliding window (2 levels) 17.84 / 3.99 / 6.83 s; Block-diagonal (ours) 15.41 / 3.98 / 5.65 s. Time = 1,024 TinyStories samples, 12 steps, batch 16; block-causal and sliding-window are 1.40× and 1.21× the block-diagonal time. Verdict L1678-1679: block-diagonal is best for PPL and time with entropy preserved.
- F.2.2 Context encoder (Table 10, L1720-1736), XSum, constant-LR recipe, greedy decoding at 8 NFE, full test set: frozen T5-small encoder R-1 34.89 / R-2 12.92 / R-L 28.19, 123.4M params; our VQ-VAE encoder 34.79 / 12.77 / 27.95, 88.0M; Δ +0.10 / +0.15 / +0.24 / +35.3M. Decision: use the VQ-VAE encoder (adds 35.3M ≈ 40% and an external pretrained dependency).
- F.2.3 Loss weighting (L1740-1780): α 0→1.5 moves coarse levels' share of the loss from 19% to 63%; Gen-PPL at 10k steps 18.9–19.0 for α ≤ 1, 19.4 at α = 1.5; H 3.96–3.97. Fig 12 labels in order α=0 19.0, 0.25 18.9, 0.5 18.9, 0.75 19.0, 1 18.9, 1.5 19.4; coarse-level (levels 2−6) validation loss falls 4.20 → 4.05 with α. Verdict: reweighting toward coarse levels lowers their loss but not Gen-PPL.
- F.3 Code corruption (L1783-1823): 128-token TinyStories, 12-level tokenizer of Table 5, 88.6M transformer, 10,000 steps, batch 1,024, Gen-PPL over five seeds × 256 samples. Finding: "moderate corruption greatly improves generation quality, while excessive corruption weakens the conditioning signal and degrades quality"; a shifted linear decreasing rate is used; replacement codes are drawn uniformly from the level's codebook; Fig 13 x-axis mean rate {0, 0.25, 0.5, 0.75}, H labels 4.06 (rate 0), 4.00, 3.96 (marked "recipe"), 3.97, 3.97, 3.95; exact Gen-PPL per rate absent (y-axis 0–50). Open: "Corruption based on the model's actual errors may better match inference conditions; we leave this to future work" (L1822-1823).
- F.4 Sampling (L1829-1885): see A.(c) scaling above.

**Appendix G tokenizer analysis (L1889-1930):** OWT tokenizer: exact token accuracy after each level rises to 99.99% at full resolution; per-level utilisation and codebook perplexity are plotted (Fig 16, axes 0–100 %, 0–4k raw perplexity; per-level numbers absent). ~0.01% wrongly reconstructed tokens (L1916). Failure categories (Table 11 L1920-1930): named entities, diacritics, numerals, usernames, markup, word boundaries.

**Appendix H hierarchy probes (L1936-2094), 12-level TinyStories model, 128-token stories:**
- Fix the first three levels, resample the other nine with two seeds (L1940-1944): the broad theme is preserved while names, objects and wording change; Fig 17: Story A seed 1 44% changed, seed 2 42%; Story B seed 1 51%, seed 2 54% (L1958, 1970).
- Mix coarse representations of two stories and generate the finer levels (L1992-2038): blends details of both.
- Replace two level-1 codes with random codes seen at the same level (L2044-2094): characters, objects and events change while parts of the narrative survive; "Code positions index eight equal regions of the 128-token grid" (L2093-2094), positions 0–7 — i.e. Fig 19 shows **8 level-1 code positions**, whereas Fig 2 (L279-299), F.1.1 ("starting at 1", L1563) and the Sudoku walk-through ("Step 1 (1 code)", L2372) show level 1 with **1** code. The main TinyStories level schedule is absent from the text; the inconsistency is unresolved inside the paper text.

**Appendix J samples (L2114-2424):** WMT14 samples BLEU 30.6 / 55.7 / 18.6 (L2121, 2131, 2141). Translation trajectory Table 12 (L2159-2193): final BLEU 77.8; per-level BLEU 6.0, 7.2, 6.3, 16.0, 17.5, 17.7, 24.2, 51.7, 38.9, 56.3, 77.8 over 11 levels — "Intermediate quality is not monotonic" (L2157). XSum samples R-1/R-2/R-L 80.00/71.43/80.00, 73.3/57.1/73.3, 58.82/12.50/41.18. TinyStories samples Gen-PPL/H 10.2/3.98, 14.1/3.88, 17.9/4.03. LM1B samples 39.4/4.29, 66.1/4.39, 72.0/4.35. OWT samples 47.8/5.40, 26.4/5.27, 41.5/5.12 (1,024-token generations, metrics on full samples). Fig 8 samples: XSum 48.5/12.9/36.4; WMT14 BLEU 51.9; LM1B 55.6 / H 4.39 (L914-942). Sudoku hard puzzle (Fig 20, L2370-2424): 30 clues, 51 cells to fill; codes per step 1, 2, 4, 6, 9, 13, 18, 26, 37, 50, 67, 89; correct cells 16, 15, 16, 21, 19, 25, 28, 44, 55, 62, 64, 81 of 81 — the only per-level length sequence printed in the paper (ratios ≈1.33–2.0, i.e. not linear, not pure doubling).

### A.(d) Every external reference (title, id, what is taken)
[1] Austin et al., "Structured denoising diffusion models in discrete state-spaces" (D3PM), NeurIPS 2021 — leading non-AR paradigm (L317-318, L385).
[2] Lou, Meng, Ermon, "Discrete diffusion modeling by estimating the ratios of the data distribution" (SEDD), arXiv:2310.16834 — paradigm; SEDD OWT checkpoint (L1477-1478).
[3] Sahoo et al., "Simple and effective masked diffusion language models" (MDLM), arXiv:2406.07524 — baseline; 1M steps/500B+ tokens; evaluation protocol (L334-335, L358, L726).
[4] Kwon et al., "Efficient memory management for large language model serving with PagedAttention", arXiv:2309.06180 — inference as dominant workload (L321).
[5] Pope et al., "Efficiently scaling transformer inference", arXiv:2211.05102 — same (L321).
[6] Nie et al., "Large language diffusion models" (LLaDA), arXiv:2502.09992 — open DLM at billions of parameters (L322).
[7] Inception Labs et al., "Mercury: Ultra-fast language models based on diffusion", arXiv:2506.17298 — commercial diffusion serving (L323).
[8] DiffusionGemma Team, "DiffusionGemma technical report", arXiv:2608.00146 — commercial diffusion (L323).
[9] Chen, Liang, Liu, "DFlash: Block diffusion for flash speculative decoding", arXiv:2602.06036 — diffusion drafter for AR (L323-324).
[10] Wu et al., "Fast-dLLM: Training-free acceleration of diffusion LLM by enabling KV cache and parallel decoding", ICLR 2026 pp. 57027–57051 — no AR-style KV caching in DLMs (L332).
[11] Ma et al., "dKV-Cache: The cache for diffusion language models", NeurIPS 38:149009–149033 — same (L332).
[12] Sahoo et al., "The diffusion duality" (DUO), ICML 2025 — strong baseline; OWT 1M steps/500B+ tokens; OWT checkpoint (L334-335, L1454, L1477).
[13] Hu et al., "ELF: Embedded language flows", arXiv:2605.10938 — AR and ELF baselines; source of all † numbers in Table 2; trained the LM1B baseline checkpoints (L742, L784, L1467-1468, L1481).
[14] Deschenaux & Gulcehre, "Beyond autoregression: Fast LLMs via self-distillation through time", ICLR 2025 pp. 5007–5045 — distillation route (L338).
[15] Lee et al., "Flow map language models: One-step language modeling via continuous denoising", arXiv:2602.16813 — direct noise-level maps; diversity loss measured by unigram entropy; owner of the LM1B RDLM/CANDI/MDLM/DUO/FLM checkpoints (L339, L343, L1467-1468).
[16] Gokaslan & Cohen, OpenWebText corpus, http://Skylion007.github.io/OpenWebTextCorpus — dataset (L1063-1064).
[17] Chelba et al., "One billion word benchmark", arXiv:1312.3005 — dataset (L1066-1068).
[18] Arriola et al., "Block diffusion: Interpolating between autoregressive and diffusion language models", ICLR 2025, arXiv:2503.09573 — block-AR diffusion (L1070-1073).
[19] Wu et al., "Fast-dLLM v2: Efficient block-diffusion LLM", ICLR 2026, arXiv:2509.26328 — same (L1075-1078).
[20] van den Oord, Vinyals, Kavukcuoglu, "Neural discrete representation learning" (VQ-VAE), arXiv:1711.00937 — vector quantisation; "multiscale residual VQ-VAE [20]" (L351, L423, L503-504).
[21] Tian et al., "Visual autoregressive modeling: Scalable image generation via next-scale prediction" (VAR), NeurIPS 37:84839–84865 — next-scale prediction; multiscale residual quantisation; the CFG recipe (L353, L527, L1833).
[22] Kumbong et al., "HMAR: Efficient hierarchical masked autoregressive image generation", CVPR 2025 — next-scale prediction (L353, L426).
[23] Dieleman et al., "Continuous diffusion for categorical data", arXiv:2211.15089 — continuous diffusion on representations (L385).
[24] Pynadath, Shi, Zhang, "CANDI: Hybrid discrete-continuous diffusion models", arXiv:2510.22510 — baseline (L385, L1097).
[25] Liang et al., "AURORA-LM: Autoencoding unified representation for continuous-latent diffusion language modeling", arXiv:2608.02602 — strongest diffusion baseline on XSum; public checkpoint timed (L385, L1100-1103, L1484).
[26] Razavi, van den Oord, Vinyals, "Generating diverse high-fidelity images with VQ-VAE-2", arXiv:1906.00446 — discrete image tokenisers (L423, L1105).
[27] Esser, Rombach, Ommer, "Taming transformers for high-resolution image synthesis" (VQGAN), arXiv:2012.09841 — same (L423, L1109).
[28] Lee et al., "Autoregressive image generation using residual quantization", CVPR 2022 pp. 11523–11532 — residual quantisation (L423-424, L1112).
[29] Zeghidour et al., "SoundStream: An end-to-end neural audio codec", arXiv:2107.03312 — residual quantisation in audio codecs (L424-425, L509, L1116).
[30] Défossez et al., "High fidelity neural audio compression" (EnCodec), TMLR 2023 — same (L424-425, L1119).
[31] Lovelace et al., "Latent diffusion for language generation", NeurIPS 36 — continuous latent text diffusion (L428, L1123).
[32] Zhang et al., "PLANNER: Generating diversified paragraph via latent language diffusion model", NeurIPS 36 — same (L428, L1127).
[33] Yu et al., "MEGABYTE: Predicting million-byte sequences with multiscale transformers", NeurIPS 36:78808–78823 — hierarchical text modelling (L434, L1131).
[34] Hwang, Wang, Gu, "Dynamic chunking for end-to-end hierarchical sequence modeling" (H-Net), ICLR 2026 pp. 149273–149313 — learned dynamic chunks (L435, L1135).
[35] Barrault et al., "Large concept models: Language modeling in a sentence representation space", arXiv:2412.08821 — sentence-representation prediction (L436, L1139).
[36] Liu et al., "Next concept prediction in discrete latent space leads to stronger language models" (ConceptLM), arXiv:2602.08984 — discrete concepts guiding tokens (L436-437, L1144).
[37] Qu et al., "Dynamic large concept models: Latent reasoning in an adaptive semantic space", arXiv:2512.24617 — variable-length concepts (L437-438, L1148).
[38] Zhou et al., "Next semantic scale prediction via hierarchical diffusion language models" (HDLM), NeurIPS 38:41496–41531 — hierarchy of semantic vocabularies (L438, L1152).
[39] Li et al., "ImageFolder: Autoregressive image generation with folded tokens", arXiv:2410.01756 — nested dropout (L577, L1156).
[40] Eldan & Li, "TinyStories", arXiv:2305.07759 — dataset (L637, L1159).
[41] Bojar et al., Findings of the 2014 WMT — WMT14 De–En (L1164-1170).
[42] Papineni et al., "BLEU", ACL 2002 — metric (L1171).
[43] Post, "A call for clarity in reporting BLEU scores", WMT 2018 — metric (L1174).
[44] Narayan, Cohen, Lapata, "Don't give me the details, just the summary!" (XSum), EMNLP 2018 — dataset (L1180).
[45] Lin, "ROUGE", 2004 — metric (L1186).
[46] Zheng et al., "Masked diffusion models are secretly time-agnostic masked models…", ICLR 2025, arXiv:2409.02908 — low Gen-PPL via low diversity (L343, L729, L1189).
[47] Arriola et al., "Encoder-decoder diffusion language models for efficient training and inference" (E2D2), NeurIPS 2025 — strongest non-AR on WMT14 (L746, L1193).
[48] Yuan et al., "SeqDiffuSeq: Text diffusion with encoder-decoder transformers", arXiv:2212.10325 — baseline (L1196).
[49] Agarwal et al., "Posterior refinement: Fast language generation via any-order flow maps" (FMLM+), arXiv:2606.24773 — strongest diffusion Sudoku baseline; source of Table 3 numbers; Sudoku text tokeniser; public FMLM+ checkpoint (L797-805, L1198, L1367, L1475, L1493).
[50] Deschenaux & Gulcehre, "Language modeling with hyperspherical flows" (S-FLM), arXiv:2605.11125 — Sudoku evaluation setup (L791, L1201, L1367, L1491).
[51] Bertsch, Xie, Neubig, Gormley, "It's MBR all the way down", 2023 — MBR decoding (L869, L1203).
[52] Sahoo et al., "Esoteric language models: A family of any-order diffusion LLMs" (Eso-LM), arXiv:2506.01928 — OWT checkpoint (L1208, L1477).
Funding: NIH U54EB020405, R01GM124443; NSF CCF2247015, CCF1763315, CCF1563078, 1937301, 1900638, 2028602; DARPA HR00112520038; ARL W911NF-23-2-0184, W911NF-21-2-0251; NSTXL N00164-23-9-G057-01; ONR N000142312633, N000142212426, N000142012480, N000142012275; Stanford HAI 247183, 215955, 345077; Google DeepMind/Research/Cloud; NXP, Xilinx, LETI-CEA, Intel, IBM, Microsoft, NEC, Toshiba, TSMC, ARM, Hitachi, BASF, Accenture, Ericsson, Qualcomm, Analog Devices, Salesforce, Total, Laude Institute, Prime Intellect, Anthropic, HAI-GCP credits, SDSI, Marlowe, Lambda, Modal, Zoltan's Flops, DAWN, SEAMS (L976-990).

### A.(e) Verdicts, negative results, designs tried and dropped (with the stated reason)
- Block-causal and sliding-window attention: tried, dropped — worse Gen-PPL (19.63, 17.84 vs 15.41) and slower (7.90 s, 6.83 s vs 5.65 s) than block-diagonal (Table 9, L1678-1689).
- Frozen T5-small as context encoder: tried, dropped — +0.10/+0.15/+0.24 ROUGE but +35.3M parameters (~40%) and a dependency on an external pretrained model (L1727-1736).
- Loss reweighting toward coarse levels (α up to 1.5): tried, dropped — coarse-level loss falls but Gen-PPL flat (18.9–19.0) and worse at 1.5 (19.4) (L1741-1745).
- Zero corruption: worse Gen-PPL (Fig 13, H 4.06 point); excessive corruption: conditioning weakens, quality degrades (L1818-1820).
- Pure square-root (196.7) and logarithmic (168.2) level schedules: far worse than the ~58–88 range of the other four (Fig 10b) — not adopted.
- Fewer levels: K=4 worse than K=32 (Fig 9); the paper's own OWT model uses K=32 (Table 5).
- RDLM omitted from Fig 5 because its Gen-PPL lies far above the other curves (L1469-1470).
- CFG gives less on XSum than on WMT14 (L1835-1836); distilled few-step DLMs are called out as less diverse (L340-343).
- Negative/limits stated by the authors (Appendix I L2100-2111): fixed K and ℓk — even short continuations traverse the full hierarchy; tokenizer trained separately from the generator (representation learning decoupled from the generative objective); generators ~100M, scaling only to 725M on LM1B; "occasional artifacts at coarse-level transitions".
- Reading Table 8 against the abstract: on OWT NCM does not beat DUO/FLM/FMLM+ on Gen-PPL (83.12 vs 77.69 / 62.23 / 66.60) — the abstract says "competitive", which is accurate; any architecture page must not say NCM "beats" diffusion on OpenWebText.

### A.(f) VRAM, compute, time
- Inference hardware: one NVIDIA H100 SXM 80GB; 1,024 sequences, batch 16 (L880-881); OWT timing is per 1,024-token sequence (L722). Table 9 wall-clock: 7.90 / 6.83 / 5.65 s for 1,024 TinyStories samples at 12 steps, batch 16 (L1687-1689). Speedups: 21× (LM1B), 31× (XSum), 10× (OWT). NFE reductions: 11× (LM1B vs DUO), 16× (XSum vs AURORA-LM), 5.8× (WMT14 vs E2D2), 4–11× unconditional, 6–16× conditional.
- Training compute: token exposure only — LM1B 13.36B positions (tokenizer 6.80B + generator 6.55B), OWT 127.22B (61.68B + 65.54B) vs baselines 66B (LM1B) and 500B+ (OWT); 4.9× and ≈4× fewer; "not FLOPs". Training hardware, GPU-hours, VRAM, wall-clock per training run: **absent**. Precision: BF16 mixed + torch.compile, seed 42.
- Parameter counts: tokenizers 14.90M–144.00M; generators 25.46M–119.96M (tables), scaling generators 97M / 317M / 725M.

### A.(g) Open questions and predictions in the paper
- Input-dependent hierarchy depth/lengths (adapt compute to example complexity) — future work (L2103-2104).
- End-to-end tokenizer+generator training — could align representation with the generative objective (L2105-2107).
- Scaling to larger datasets/models (L2107-2109); artifacts at coarse-level transitions (L2109-2111).
- Corruption based on the model's actual errors instead of uniform replacement (L1822-1823); corruption may narrow the gap between hierarchies (L1618-1619).
- One stated hypothesis for the lower training budget: "NCM's fixed coarse-to-fine order simplifies learning relative to the many generation orders learned by diffusion baselines" (L905-907).

### A.(h) Owner decisions
None — this is a third-party paper; it records no owner ruling.

### A.(i) What an architecture proposal must not contradict (from this paper)
1. NCM's generator is trained **from scratch on codes**; nothing in it is pretrained; the tokenizer is trained first and frozen (L495-496, L1375). A proposal that grafts an NCM head onto a pretrained looping trunk is an extension the paper does not test.
2. All codes of a level are predicted in **one forward pass**, independently, conditioned on the cumulative reconstruction of earlier levels (eq 5, Algorithm 2 line 6); levels are strictly coarse→fine with ℓ1 < … < ℓK = L (L538).
3. Generation cost is **K sequential passes whatever the output length** — the paper's own limitation (L2103-2104). A one-line edit under NCM still pays all K passes unless the hierarchy is changed.
4. Block-diagonal attention beats block-causal in the paper's setting because the input already summarises earlier levels (L1712-1715); conditioning corruption is required because inference conditions on the model's own codes (L1784-1799).
5. The ELBO justification holds only with clean conditioning and α = 0 (L1348-1354); the tokenizer's nested-dropout and VQ losses are outside the bound.
6. Exact reconstruction matters for code: "a single token error can alter meaning, prevent code from running, or invalidate a Sudoku solution" (L430-431); the paper reached 100.00% only on Sudoku, 98.79% on WMT14 (Table 1).
7. Do not claim NCM beats diffusion on OpenWebText; it is competitive at 10× speed (Table 8, L28-29). Do not claim the paper evaluates code generation or editing — it does not.
8. The paper's numbers are at ≤120M generator parameters (725M only on LM1B scaling); no result above 725M exists in this text.

======================================================================
## B. docs/research/ULTRATERMINAL_STUDY.md — UltraTerminal + Inkling-2-Mini-pi-adapted study (136 lines)
======================================================================

### B.(a) What it is and scope
- [read] Study dated 2026-12-02 (night, while pl005 prep ran). Sources: HF dataset card huggingface.co/datasets/harness-hub/UltraTerminal (full card incl. README prose and catalog rows); the Forward Pass explainer video "HuggingFace Just Found a Better Way to Train AI Agents with RL" (7 min, 2026-12-02; read as a full transcript of 184 lines, not viewed); model card link harness-hub/Inkling-2-Mini-pi-adapted (L3-8, L134-136). Purpose: "what this means for the Chintak head track and the RFT arm" (L8-9).
- Scope: a dataset/model release by others, read for transfer to Chintak's RL-from-tests (RFT) arm and data packaging. No code, no GPU (L132).

### B.(b) Mechanisms / algorithms / training regimes described
- UltraTerminal release (L13-18): 2,597 runnable agent tasks for RL, each a Harbor bundle: instruction, sandboxed environment (digest-pinned docker image for 2,382 of them, pullable without credentials), a PRIVATE grader, a reference solution. Catalog rows carry provenance (task_repo/revision/path, bundle_sha256), quality bars, per-task licences, and a `training_admissible` flag.
- Inkling-2-Mini-pi-adapted (L19-21): a rank-small LoRA adapter, RL-trained for the Pi coding-agent harness, merged back into a normal checkpoint; same architecture, same parameter count.
- Dataset structure (L25-30): coding 885 (Tasksmith 38: merged GitHub PR → remove the fix → grade with the PR's tests → keep the fix as reference; SWE-smith + SWE-Gym conversions 847; quality bar historical-coding-validation; training status coding_baseline `training_admissible=false`, `quarantine_only`); cyber 1,000 (Cedar / OpenFGA authorization decisions; historical-openenv-authorization-controls); knowledge_work 502 (public documents/tables → deliverables with a private answer key; nine-point review); business_automation 210 (office-tool tasks; three-test review).
- Grader canaries (L34-38): OpenEnv checked every environment three ways before release — reference solution must PASS, a no-op must FAIL, a replay of the reference must PASS again. "This is our F2P referee with the missing half made explicit."
- Quarantine as a first-class state (L39-44): 871 of the 885 coding tasks ship marked `training_admissible=false` / `quarantine_only`. "Our bank (17,323 episodes) has no such flag; the honest-mask audit found ~37% filler by measurement."
- Tasksmith = the campaign's mining logic (L46-51): merged PR minus fix, graded by the PR's own tests; converted rows are synthetic mutation tasks with typed operators `func_pm_flip_operators`, `func_pm_ctrl_invert_if`, `func_pm_op_change_const` — a taxonomy the miner could emit as metadata, grouping key for a proposer/HRPO baseline "from the Dr. Zero study".
- RL recipe (video, L55-59): OpenEnv + TRL asynchronous GRPO on 4 B300s (two GPUs generate, two update), 8 attempts per task, trained on ~1,400 of the 2,597 environments (coding + cyber). Reward: solved = 1, failed = 0; solved attempts earn up to +0.1 for fewer tool calls and lose up to 0.2 for long outputs. "Success dominates speed by construction."
- Cross-harness transfer (L72-76): an earlier Qwen adapter trained only for Pi also improved under OpenCode and the Hermes agent (~45% fewer tool calls in both) — learned habits harness-agnostic. Author's caveat: rewarding efficiency must not teach the model to skip necessary checks.

### B.(c) Numbers (unit, hardware, condition)
- [read, video] Terminal-Bench 2.1: in 25 minutes the adapted model reaches what the base needs an hour for; given the hour, 70.8% solved within three tries vs 56.2% (L61-62). Tool calls per solved attempt ~10 → ~7; output tokens down ~40% (38% Terminal-Bench, 40% SWE-bench Pro hard subset; tool calls −22% / −33%) (L63-64). With unlimited time and context base and adapted solve about the SAME number of tasks; median time to solve 12 → 8 minutes; only the one-hour gain is statistically significant (L66-69). Hardware: 4 × NVIDIA B300 (L55).
- [read, card] Qwen3.8-27B LoRA GRPO (75 steps) on knowledge-work tasks: held-out panel +5.9 points over base, control arm +4.0; difference +1.9 within noise (95% interval −0.6 to +4.5) (L78-81). A one-step GRPO canary on three harder coding tasks: all 24 rollouts scored zero (L81-83).
- [read] training-admissible coding set = 14 tasks (L118); 871/885 quarantined (L39-40); 2,382/2,597 images digest-pinned (L14-15).
- [measured, ours, cited] head's first-code rate 6.5% (L89); 25% under T0.8/K16 (L95); filler accuracy 99.1%, inflated score 62.47 (L100-101); bank 17,323 episodes, ~37% filler (L42).

### B.(d) External references
- huggingface.co/datasets/harness-hub/UltraTerminal — dataset card (format, canaries, quarantine, null result).
- harness-hub/Inkling-2-Mini-pi-adapted — model card (linked; not read line-by-line; reward constants come from the video quoting it, L135-136).
- Forward Pass, "HuggingFace Just Found a Better Way to Train AI Agents with RL" (YouTube explainer, 7 min, 2026-12-02) — recipe and Terminal-Bench numbers.
- OpenEnv, TRL (GRPO), Harbor bundle format, Terminal-Bench 2.1, SWE-bench Pro, SWE-smith, SWE-Gym, Tasksmith, Cedar, OpenFGA, Pi / OpenCode / Hermes agent harnesses, Qwen3.8-27B — named as components/baselines; no ids given.
- "the Dr. Zero study" (campaign-internal, proposer/HRPO idea) (L50-51).

### B.(e) Verdicts and negative results
- "The RL bought efficiency, not new skill — 'much of the game comes from using existing skills more efficiently.'" (L69-70). Only the one-hour gain is significant (L68-69).
- Card's honest null the video skips: +1.9 within noise; 24/24 zero-reward canary (L78-83).
- "UltraTerminal as data: low direct value, high format value." Its coding tasks are terminal-agent environments, not codec episodes; the training-admissible coding set is 14 tasks (L116-121).
- "No code changes tonight from this study; pl005 proceeds as pre-registered." (L132).

### B.(f) VRAM / compute / time
- 4 B300s, async GRPO, 2 generate + 2 update (L55). 25 min vs 1 h on Terminal-Bench 2.1; median 12 → 8 min. No VRAM figure. Nothing run locally.

### B.(g) Open questions / predictions
- Open question in the video: cross-harness transfer; caveat on skipping necessary checks (L74-76).
- Prediction for Chintak: RFT's realistic job is to make the head RELIABLE at the first code it can already sample — "converting the sampling ceiling into argmax consistency — not to teach it first codes it never produces" (L92-98). Graft-by-alignment is "still an analogy; the graft's paired measurement is the test" (L115).
- RFT pre-registration when the door allows: 8 attempts/task, success-dominant reward with a length penalty beyond content_len, avg@8 @ T=1 as metric; "expect reliability, not new skill" (L127-129).

### B.(h) Owner decisions / rulings, verbatim
- No line is labelled "owner". The campaign's own positions stated as decisions: "RL needs a policy that succeeds sometimes; the door has to open by other means first (re-proj, sampler, body rung)." (L89-91). "Add both checks to the bench gate (Dec 3-4)" (L104-107). "Adopt the column; back-fill it from the honest-mask audit" (L108-110). "No code changes tonight from this study; pl005 proceeds as pre-registered." (L132). Proposed RFT reward: "reward = F2P pass − lambda * (codes written beyond content_len), with their caveat carried verbatim into the pre-registration" (L102-103).

### B.(i) Must not contradict
- RFT cannot start on a head that never succeeds (24/24 zero-reward is the same all-fail-group case as the 6.5%-first-code head) (L87-91).
- Expect RFT to buy reliability/efficiency, not new skill (L69-70, L92-98).
- Grader canaries (gold passes, no-op fails, replay passes) are to be part of the F2P gate; `training_admissible` is to be a per-episode column in the bank schema (L125-126).

======================================================================
## C. docs/research/JUMP_RESEARCH.md — techniques for the 8 → 85 rollout jump (129 lines)
======================================================================

### C.(a) What it is and scope
- [read] Dated 2026-12-01. Sources: a web research pass (scheduled-sampling literature, RFT/best-of-N production practice, SCoRe arXiv 2409.12917) plus the campaign ledger (DiffuCoder coupled-GRPO, R2E-Gym patch-min + best@16) (L3-6).
- Question (L8-13): pl001 measured that data volume moves the conditional track (47.6 → 62.47) and does NOT move the rollout track (8%, flat, 20 evals); the jump from 8 to the ~85% practical bar must come from the levers below, prioritised by cost on the RTX 3060 12 GB and by how directly each attacks "self-conditioning under compounding".

### C.(b) Mechanisms / training regimes (with line refs)
- **P0 Best-of-N at decode (no training)** (L15-24): sample N, keep the one the verifier scores highest; `src/best_of_k.py` implements it with `Nib.sample` at temperature > 0 ("DiffuCoder's point: temperature diversity IS the search space"). Cost N × decode time; "deployment mode regardless of what else we train"; expected to harvest part of a measured 13-point top5-vs-top1 ranking gap.
- **P1 Rejection-sampling fine-tuning (RFT / best-of-N distillation)** (L26-37): N rollouts per episode, keep those where referee tests pass, dedupe, fine-tune on winners, repeat; "the polishing stage of R1-class models"; Chintak owns a deterministic outcome verifier so the filter is real, not an LLM judge. Cost: rollouts ≈ N × episodes × ~30 s each; first cycle small (82-episode gym set + a 500–1,000 episode sample, N=16) then a 2–4 h fine-tune. "Memorization-proof by construction."
- **P1 Scheduled sampling (Bengio et al. 2015)** (L39-51): feed the model's own sampled token as prefix with probability p on a decay schedule; trains "continue from your own mistakes"; error bound O(εT²) → O(εT^1.5); caveats: sequential (≈1.5–2× step cost), biased gradient, schedule needs tuning, aggressive start confuses early training. Map: `--scheduled-sampling 0.25`; start p=0, ramp to ~0.5 by mid-run.
- **P2 SCoRe-style multi-turn RL for self-correction (arXiv 2409.12917)** (L53-67): "The user's wrong-code-repair plan, with its trap documented." Measured finding: SFT on self-correction traces AMPLIFIES the no-correction bias ("minimal-edit collapse"; SFT-on-pairs landed WORSE than base on self-correction rate). What works: two-stage on-policy multi-turn RL — stage 1 regularises for second-attempt coverage, stage 2 trains the correction reward with a KL lock to the base. Code results 47.3 → 60.6% on MBPP-R. Map: correction-episode generator (mutate patch-minimised gold, referee verifies the mutant FAILS, target = repair) → on-policy loop; reward = referee outcome + minimality ONLY ("the codec fences grammar by construction — no syntax terms ever"). Cost highest; needs the RL gym first; only after RFT proves the referee loop end to end.
- **P2 DiffuCoder-style coupled-GRPO** (L69-74): in the campaign ledger at +4.4% at 21K updates on code edit benchmarks; coupled sampling shares a random prefix noise across candidates. After RFT; same gym infrastructure.
- **P2 Plato's Key: rotation-aligned latent transfer across models** (L76-111) — Cheng, Liu, Yau & Ré (HazyResearch, Nov 25 2026; video walkthrough by Jia-Bin Huang, watched 2026-12-01). Mechanism: take a factual key vector from one LLM, apply ONE rotation + one scale (orthogonal Procrustes, closed-form SVD, <5k pairs, no gradient descent), paste into a different model. Numbers: median 41% answer-flip vs 55% self-swap ceiling (random rotation 2%); cross-family transfers as well as same-family; ridge/NN translators beat the rotation in only 7% of comparisons; rotations chain (A→B→C retains 99% of direct A→C); a few hundred directions carry most of the transfer; transfer peaks at 25–40% depth; choosing layers by representation similarity (bottom 5%) gives 4.5% — similarity does NOT predict transferability. Dark memories parallel: 56% of donor-known/recipient-missed facts are present but badly keyed; a borrowed aligned key recovers 18% (vs 1% baseline). Limits: single-step fact keys, base models, ≤27B params, median 41% not 100%.
  Relevance: RUNG-2 GRAFT ARM — Procrustes-align the new body's hidden states into the current body's latent space (fit on ~5k episodes, closed form) before any head retraining; "Cheap first experiment on graft day." TERNARY MEASUREMENT (Q6): quantisation drift = residual after the best Procrustes fit between fp16 and ternary latents. LAYER-CUT: trunk reads last_hidden_state; Plato's Key says transfer lives at 25–40% depth — if graft alignment underperforms, test mid-depth cuts.
- **Not now — Professor forcing** (L113-117): GAN discriminator on hidden states to match teacher-forced and free-running dynamics; sound but discriminator training on the 3060 not worth it before P0/P1 are measured.
- **Decision inputs running that night** (L119-129): (1) divergence ledger → curriculum; (2) perturbation sensitivity → steep drop = recovery deficit (P1), flat = content/plan deficit (needs the body); (3) oracle-latent run → "if rollouts still die with oracle latents, the head/paradigm is the wall and every lever above is correctly prioritized; if they fly, the body's latents are the wall and the rung-2 graft outranks everything on this page."

### C.(c) Numbers
- [measured, ours] rollout track 8% flat over 20 evals; conditional 47.6 → 62.47 with data (L8-10); 13-point top5-vs-top1 ranking gap (L22-23); rollout ≈30 s each (L34); DiffuCoder coupled-GRPO +4.4% at 21K updates (L71); two-arm race Qwen3B vs LFM2-2.6B (L95); dense 16×1536 conditioning for 800-code generation (L109); practical bar ~85% (L10-11).
- [read] SCoRe: 47.3 → 60.6% MBPP-R (L62); scheduled sampling bound O(εT²) → O(εT^1.5), 1.5–2× step cost (L44-45); Plato's Key figures above (L82-89, L100-101).
- Budgets: RFT first cycle 82 + 500–1,000 episodes, N=16, 2–4 h fine-tune on the RTX 3060 12 GB (L34-35); Procrustes fit on ~5k episodes, closed form (L93).

### C.(d) External references
- Bengio et al. 2015, "Scheduled sampling for sequence prediction with recurrent neural networks" (NeurIPS 2015) — scheduled sampling, error bound.
- SCoRe, arXiv 2409.12917 (Kumar et al., "Training Language Models to Self-Correct via Reinforcement Learning") — minimal-edit collapse, two-stage RL, MBPP-R numbers.
- DiffuCoder (campaign ledger) — coupled sampling / coupled-GRPO, +4.4%.
- R2E-Gym patch-min + best@16 (campaign ledger).
- Cheng, Liu, Yau & Ré, "Plato's Key" (HazyResearch, Nov 25 2026) + Jia-Bin Huang video walkthrough — Procrustes latent transfer.
- "Dark memories" (lined to Plato's Key discussion) — present-but-badly-keyed facts.
- RLHF book, rejection-sampling chapter ("Pro tier" spend-extra-compute trick); R1-class model polishing.
- The 2026-11-29 owner directive (via Dory file) is not in this file; here "the user's wrong-code-repair plan" (L55).

### C.(e) Verdicts / dropped designs
- SFT on self-correction traces: dropped — amplifies no-correction bias, worse than base (L56-59).
- Syntax reward terms: never — "the codec fences grammar by construction — no syntax terms ever" (L65-66).
- Professor forcing: not now (L113-117).
- Plato's Key: "Treat as a cheap arm to measure, not a plan to rely on" — "evidence of shared SHAPE, not a promise of interoperability" (L108-111).

### C.(f) VRAM / compute / time
- RTX 3060 12 GB governs priorities (L11-12). RFT cycle: rollouts N × episodes × ~30 s; 2–4 h fine-tune (L34-35). No VRAM figure in this file.

### C.(g) Open questions / predictions
- Which lever closes 8 → 85 is undetermined; the three "decision inputs" (divergence ledger, perturbation sensitivity, oracle-latent run) decide the curriculum and whether the head/paradigm or the body's latents are the wall (L119-129).
- Graft: if Procrustes-aligned latents keep the head working, the two-arm race and phase-2 bodies get "an order of magnitude cheaper" (L92-96) — hypothesis, to be measured on graft day.

### C.(h) Owner decisions, verbatim
- "the user's wrong-code-repair plan" is adopted as the P2 SCoRe map (L55). The rung-2 two-arm race "Qwen3B vs LFM2-2.6B" stands (L95). "This is the deployment mode regardless of what else we train" (P0, L23-24). No line uses the word "owner".

### C.(i) Must not contradict
- Data volume alone does not move the rollout track (L8-10).
- RFT/RL only after a policy succeeds sometimes; reward = referee outcome + minimality only (L62-67).
- Body-swap via alignment is a measurement arm, not a plan (L108-111).

======================================================================
## D. docs/research/DORY_4B_BODY_ASSESSMENT.md — Dory 4B as Chintak body (132 lines)
======================================================================

### D.(a) What it is and scope
- [read] Dated 2026-12-02 (research session, GPU busy with pl003). **Question (owner), verbatim L4:** "how to run Dory 4B at full precision with this training, so the body can later be replaced with a Dory body. Not an autoregressive head — Dory as the body." Status L5: "research only. No code, no GPU work, no downloads yet. pl003 untouched." A local receipt (CPU-verified weights on disk) was appended at 22:58 (L114-132).

### D.(b) Architecture and training facts about Dory (as read from primary sources)
- NVIDIA Nemotron Labs Dory1.0-4B, released 2026-10-16, paper arXiv:2611.03998, HF `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16` (L9-10).
- Looped (latent-recurrent) normalised-GPT (nGPT). NOT a diffusion LM; generates left-to-right; the middle of the network is a shared recurrent block applied L times — "extra compute per token goes into LATENT space, not longer outputs" (L12-14).
- 72 physical layers = 16 input + 40 shared recurrent + 16 output; each layer is one mixer (attention at even indices, MLP at odd). Effective depth 72 (L=1), 112 (L=2), 192 (L=4) on the same checkpoint; loop count is a serving dial (L15-17).
- Config (repo config.json): hidden_size 2560, vocab_size 131072, head_dim 256, 16 Q / 4 KV GQA, intermediate 7168, SWA window 1024 with 3:1 sliding:full interleaving (RoPE theta 10K SWA / 10M full), tie_word_embeddings false, bfloat16, n_recurrent_loops 2 default, recurrent_kv_cache_mode per_loop (L18-21).
- Pretraining: 6T tokens (first 4.5T in NVFP4, then 1.5T BF16 WITH loop training + truncated backprop), +300B context extension to 256K; SFT + GRPO RLVR; English; 43 programming languages in the pretraining mix (L22-24).
- Licence OpenMDW-1.1 — commercial use allowed (L25).

### D.(c) Numbers (unit, hardware, condition)
- Model-card benchmarks, NVIDIA harness (Table L29-34), [read], columns L=1 / L=2 / L=4 / Qwen3.5-4B / Qwen3.5-9B / Gemma4-26B-A4B: SWE-bench Verified 50.3 / 59.5 / 61.8 / 54.7 / 61.0 / 57.4; SciCode 27.3 / 34.94 / 35.11 / 25.82 / 28.21 / 40.32; Terminal-Bench 2.1 12.5 / 18.1 / 22.2 / 15 / 24 / 35; IFBench 74.29 / 77.94 / 79 / 53.83 / 59 / 77.89. Verdict L36-38: "61.8 SWE-bench at 4B beats Qwen3.5-9B (61.0) — the best intelligence-density-per-parameter answer found to date for the owner's 2026-11-29 directive (max intelligence density trunk for SWE-bench-class competitions)."
- Runtime: Chintak venv transformers 5.24.1 — `from transformers import DoryForCausalLM` imports clean (verified 2026-12-02); Dory merged into transformers main 2026-11-19 (L42-44).
- Full precision = BF16 (native unquantised checkpoint; training continued in BF16). MXFP8 / NVFP4 / GGUF-Q5_K_M are post-training quantisations, excluded by the owner's full-precision requirement. FP32 would be ~16 GB of weights — does not fit (L45-48).
- VRAM math, RTX 3060 12,288 MiB (L49-54): BF16 weights ~7.5–8.0 GB → fits ALONE with ~3–4 GB headroom; 64M head fp32 ~0.26 GB + VQVAE ~0.17 GB + activations + GQA KV (~0.1–0.25 GB at 1.6–2k ctx, halved in `last_loop` mode) all fit in the remainder. Cannot co-reside with pl003 (training holds ~8.7 GB). CPU wiring meanwhile: 62 GB RAM holds the 8 GB of weights; forward speed minutes/seq — wiring/smoke only, not caching.
- Hidden states: `output_hidden_states=True` is the path the graft needs; vLLM (PR #60149, unreleased) and llama.cpp (PR #30306, pinned commit, GGUF-only) serve text, not latents (L55-57).
- Caveat (L58-62): NVIDIA's validated hardware is Hopper/Blackwell; Ampere (GA106, SM 8.6) runs BF16 PyTorch in principle, but the nGPT fused Triton normalisation kernels on SM 8.6 are UNVALIDATED — first GPU session must be an instrumented smoke (forward, hidden-state shape check, s/forward at L∈{1,2,4}, VRAM read).
- Graft changes, PROVEN (L68-84): (1) `task_proj` input contract 1536 → 2560 (Qwen hidden 1536, Dory 2560) — head reshape, fresh training, pl003 head weights do NOT transfer; (2) tokenizer change (Qwen ~151k vocab → Dory 131,072): all task/ctx text re-encodes; the trunk-latent cache for 17,784 episodes must be rebuilt (rough estimate hours at L=2 on the 3060; NOT measured); (3) nGPT hidden geometry: representations normalised (sphere), no final norm before the LM head, per-vocabulary logit scales — latents are bounded-magnitude, a different distribution from Qwen's unbounded ones; reinforces fresh-head training; (4) loop count is a free serving dial on the same frozen weights (L=1 fast … L=4 deep); `recurrent_kv_cache_mode last_loop` halves KV with near-unchanged accuracy per the paper; (5) one-writer doctrine unaffected: Dory replaces the frozen BODY only; the NCM head stays the sole production writer.
- Local receipt 2026-12-02 22:58 (L114-132), [measured, this machine, CPU]: `hf download nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16` rc=0 in 10 min; snapshot `ee517dd388a9b348890ae1e00dacc5eb4d0c750d`; `model.safetensors` = 7,950,515,472 bytes (7.95 GB), Xet-backed (blob symlinked into `hub/blobs/`, so `du` of the model dir under-reports). config.json measured: hidden 2560, 72 layers = 16 input + 40 recurrent + 16 output, n_recurrent_loops 2, recurrent_kv_cache_mode per_loop, 16 heads / 4 KV heads, head_dim 256, intermediate 7168, vocab 131072, bf16, max_position 262,144, sliding_window 1024. Tokenizer (TokenizersBackend) loads in 0.5 s, vocab 131,072. [verified here: 7,950,515,472 bytes / 2 = 3.98B bf16 parameters.] Still unvalidated: GPU forward on Ampere (sm86); body stays frozen (doctrine).

### D.(d) External references
- NVIDIA Nemotron Labs, Dory1.0-4B — arXiv:2611.03998 (https://arxiv.org/html/2611.03998v1): architecture, loop training, TBPTL, benchmarks (L9, L109).
- HF model card https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 and config.json (fetched 2026-12-02) (L107-108).
- transformers docs (merged 2026-11-19) https://huggingface.co/docs/transformers/model_doc/dory (L110); local check `uv run python -c "from transformers import DoryForCausalLM"` on 5.24.1 (L111).
- vLLM PR #60149 and llama.cpp PR #30306 — unreleased; not needed for the graft path (L112).
- Qwen3.5-4B, Qwen3.5-9B, Gemma4-26B-A4B — comparison columns (L29).
- Benchmarks: SWE-bench Verified, SciCode, Terminal-Bench 2.1, IFBench (NVIDIA harness) (L27-34).

### D.(e) Verdicts / dropped / excluded
- Quantised checkpoints (MXFP8/NVFP4/GGUF) excluded — owner's full-precision requirement (L45-47). FP32 excluded — ~16 GB, not the checkpoint's precision (L48).
- vLLM / llama.cpp serving excluded for the body role — text only, no latents (L55-57).
- "pl003 head weights do NOT transfer" to a Dory trunk (L70).
- Dory is a THIRD candidate body beside the two-arm rung-2 race (Qwen2.5-Coder-3B vs LFM2-2.6B); "decision belongs at the Dec 3–4 bench with the promotion contract, not before" (L99-101).

### D.(f) VRAM / compute / time
- Weights 7.95 GB BF16 on disk; ~7.5–8.0 GB in VRAM; 12,288 MiB card; ~3–4 GB headroom alone; head 0.26 GB fp32 + VQVAE 0.17 GB + KV 0.1–0.25 GB (halved with last_loop); pl003 training holds ~8.7 GB so no co-residency; CPU forward minutes/seq on 62 GB RAM; download 10 min; latent-cache rebuild for 17,784 episodes "hours at L=2" (estimate, not measured); FP32 ~16 GB (L45-54, L72-73, L116-118).
- Pretraining scale (for context): 6T + 300B tokens; NVFP4 for the first 4.5T, BF16 for the last 1.5T with loop training and truncated backprop (L22-23).

### D.(g) Open questions / hypotheses (file's own PROVEN vs HYPOTHESIS split, L66, L86-93)
- [hypothesis] Whether deeper loops give the HEAD better latents — 61.8 SWE-bench is the AR-mouth benchmark; latent quality for a graft at L∈{1,2,4} is unmeasured anywhere. First experiment after any body swap: same probe suite (first_code needle) across loop counts.
- [hypothesis] Whether looped latents help a diffusion head at all — "rung-3's core bet (looped brain + NCM head), now testable at 4B instead of waiting for a 26B looped model."
- Sliding window 1024: latents beyond 1024 tokens attend only to the trailing 1024; the trunk input contract (task text + context, ~1,050 tokens on the Qwen path) must fit inside the window or be chunked — decide at the instrumented smoke (L124-128).
- Ampere GPU forward unvalidated (L58-62, L131-132).

### D.(h) Owner decisions, verbatim
- L4: "how to run Dory 4B at full precision with this training, so the body can later be replaced with a Dory body. Not an autoregressive head — Dory as the body."
- L36-38: "the owner's 2026-11-29 directive (max intelligence density trunk for SWE-bench-class competitions)."
- L47: "excluded by the owner's full-precision requirement (and precision law for the writer path)."
- L82-84: One-writer doctrine unaffected: Dory replaces the frozen BODY only; NCM head stays the sole production writer ("body is replaceable, head is not" — owner ruling 2026-11-30).
- L132: "body stays frozen (doctrine)."

### D.(i) Must not contradict
- The body is frozen and replaceable; the head is the sole writer (L82-84). Full precision means BF16 for Dory (L45-48). Head weights do not transfer across a trunk swap; fresh head training (L69-70, L75-78). The Dory graft input contract must respect hidden 2560, vocab 131,072 and sliding_window 1024 (L120-128).

======================================================================
## E. Cross-file: what an architecture page must NOT contradict (consolidated)
======================================================================
1. NCM's generator predicts a whole level in parallel from the cumulative reconstruction of earlier levels; levels are fixed-length, ℓ1 < … < ℓK = L; every generation traverses all K levels (paper L538, L2103-2104). The owner's design (levels = tool / file / span / raw tokens) is an extension, not something the paper tests.
2. The paper's generator is trained from scratch on codes with a frozen tokenizer; nothing is pretrained (paper L495-496, L1375). Grafting onto a frozen pretrained looping trunk (Qwen today, Dory candidate) is the campaign's addition.
3. Exact reconstruction is a hard requirement for code; the paper reached 100% only on Sudoku and 98.79% on WMT14 (Table 1). Code reconstruction numbers for Chintak are not in this batch.
4. On OpenWebText NCM is competitive, not better, than DUO/FLM/FMLM+ on Gen-PPL (Table 8); all paper results are at ≤120M generator parameters except the 725M LM1B scaling point. No code/editing benchmark exists in the paper.
5. RL/RFT only after the policy succeeds sometimes; expect reliability/efficiency, not new skill (UltraTerminal L69-70, L87-98; JUMP L26-37, L55-67). Reward = referee outcome + minimality, no syntax terms (JUMP L65-66).
6. Body swap: frozen body, head is the sole writer, head weights do not transfer, hidden 2560 / vocab 131,072 / sliding window 1024 for Dory; BF16 is the full-precision form; Ampere forward unvalidated until an instrumented smoke (Dory L45-48, L58-62, L69-84, L120-132).
7. Data volume alone does not move the rollout track (JUMP L8-10); the three decision inputs (divergence ledger, perturbation sensitivity, oracle-latent run) decide head-vs-body as the wall (JUMP L119-129).

## F. Open questions across the batch
- Which level schedule the main NCM models use (absent in the paper); the TinyStories level-1 length is 1 in Fig 2/F.1.1/J.7 but 8 positions in Fig 19 — unresolved in the text.
- β in the tokenizer loss, numeric corruption rates per level, Gen-PPL per K and per corruption rate: absent (figures only).
- RFT door: opens only when the head's first-code rate is non-zero on hard tasks (UltraTerminal L87-91).
- Dory: latent quality per loop count; diffusion-head benefit from looped latents; sliding-window overflow handling; Ampere kernels (Dory L86-93, L124-128).
- Graft alignment (Procrustes) as a cheap arm: untested (JUMP L91-111).
