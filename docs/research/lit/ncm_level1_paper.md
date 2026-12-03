# NCM deep-read memo (level 1)

## 1. Exact paper identity
- **Title:** Next-Concept Modeling: Fast, Parallel Coarse-to-Fine Text Generation
- **Authors:** Hermann Kumbong*, Ishan S. Khare*, Iddah Mlauzi, Andrew Woen, Charles Ding, E. Kelly Buchanan, Simran Arora†, Azalia Mirhoseini†, Christopher Ré† (* equal contribution; † equal senior authorship). Affiliations: Stanford CS (¹), Stanford EE (², Woen), Together AI (³, Arora).
- **arXiv:** 2610.14162v1 [cs.CL], submitted 9 Oct 2026 — https://arxiv.org/abs/2610.14162
- **Code:** https://github.com/HazyResearch/ncm (MIT). Weights: HF `hazyresearch/ncm-checkpoints`; data: `hazyresearch/ncm-datasets`. Blog: https://hazyresearch.stanford.edu/blog/2026-10-12-ncm
- **Correction to the brief:** arXiv 2510.06500 is a LUX-ZEPLIN dark-matter-detector paper (physics.ins-det); the title "The Mystery of Low-Loss Degradation in Large Concept Models" returns zero hits. No "low-loss degradation" phenomenon exists in the NCM paper (§4).

## 2. What NCM is
- **Target = next *scale*, not next sentence.** A frozen multiscale residual VQ-VAE maps L tokens into K levels of discrete codes (level k has ℓ_k codes, ℓ_1 < … < ℓ_K = L). The generator predicts all ℓ_k codes of level k **in parallel**, conditioned on the cumulative reconstruction of levels < k; K = 8–32 steps total (Table 5). Their "concept" = the coarse levels' information (§3) — not a sentence (LCM, 2412.08821) or a semantic token cluster (ConceptLM, 2602.08984).
- **No SONAR, no regression head.** Codes are discrete (4,096–8,192 entries, one codebook per level); the head is a softmax classifier trained with cross-entropy. MSE appears only inside the tokenizer (commitment + codebook losses, Eq. 9).
- **Architecture.** Stage 1 tokenizer: encoder = embedding lookup (0 encoder blocks), latent width 384, decoder 1–4 blocks, 36–144M params, trained alone, then frozen. Stage 2 generator: 12 blocks × 768 width × 12 heads (8 × 512 for Sudoku), block-diagonal attention (each level block attends only to itself; earlier levels enter via the projected reconstruction input), RoPE + QK-norm, shared output head tied to the codebook (released config). Conditional tasks: prompt tokens are embedded with the frozen tokenizer's embedding table and projected — that projection is the only coupling to the frozen model.
- **Head size:** 88.6M (TinyStories), 88.0M (XSum), 94.7M (OWT), 97.1M (LM1B), 120.0M (WMT14), 25.5M (Sudoku) — Table 6. Scaling run: 97M / 317M / 725M over one frozen LM1B tokenizer (§4.5).

## 3. Training recipe (full)

**Stage 1 — tokenizer** (Eq. 9; Table 5)
- Loss at a nested-dropout cutoff k: recon CE over L tokens + β·MSE(z, sg[ẑ^(k)]) + MSE(sg[z], ẑ^(k)). β = 0.25 in released config (`commitment_cost`; value absent from paper). Straight-through estimator; codebooks updated by EMA (decay 0.95; 0.99 for OWT/LM1B/Sudoku).
- Nested dropout: keep only the first k levels; prob. of dropping finest levels = 0.5 (LM1B mixes complete/truncated hierarchies 0.7/0.3).
- AdamW(0.9, 0.95; 0.99 for LM1B/Sudoku), wd 0.01 (0.05 LM1B), grad-clip 1.0, peak LR 3e-4 (OWT/LM1B) or 5e-4, LR floor 3e-5/5e-5, warmup 1,000 (500 Sudoku). Global batch 768–4,096 sequences. 10k–120k updates. Dropout 0.1–0.3.

**Stage 2 — generator** (Eq. 10; Table 6)
- Loss: −Σ_k w_k Σ_i log p(r_k^i | z̃^(k−1)), with w_k ∝ ℓ_k^(−α) / Σ_j ℓ_j^(1−α). α = 0 → every code equal weight (= the ELBO, App. A); α = 1 → every level equal. Default α not stated (UNVERIFIED); ablation shows α ≤ 1 is flat.
- **All K levels in one forward pass** (Algorithm 1), teacher-forced, with **conditioning corruption**: a fraction of the *input* codes is replaced by uniformly sampled codes from the same level's codebook; labels stay clean. Mean rate 0.50, linearly decreasing across levels, level 0 skipped (App. F.3; LM1B config: `uniform`, rate ~ U[0,1]). The released XSum config has no corruption block.
- AdamW(0.9, 0.95; 0.99 Sudoku), wd 0.1 (0.01 WMT14/Sudoku), grad-clip 1.0, **peak LR 3e-4 → floor 3e-5 for every dataset**, warmup 500 (1,000 LM1B/Sudoku). Schedule shape between peak and floor not stated (UNVERIFIED). Global batch 256–2,048 sequences. 50k–350k updates. Dropout 0.1 (0.3 XSum). Seed 42, BF16 mixed precision, torch.compile (App. C).
- Curriculum: conditional tasks only — generator pre-trained on unpaired text, then source→target pairs, same level/target-length schedule (App. C).
- Budgets: LM1B 13.36B positions = 6.80B tokenizer + 6.55B generator (25,957×2,048×128 + 100,000×512×128), vs 66B for baselines (4.9×). OWT 127.22B vs 500B+ (4×).
- Init undescribed (UNVERIFIED). Weight EMA: not in paper; README labels a "15k EMA" TinyStories checkpoint (UNVERIFIED). Hardware: inference timed on 1× H100 SXM 80GB; **training hardware not stated** (UNVERIFIED).
- No diffusion loss, no contrastive loss, no RL.

## 4. Results and the "low-loss degradation" question
- Tokenizer: exact token reconstruction 99.99 / 99.86 / 99.98 / 99.79 / 98.79 / 100% (OWT/LM1B/TinyStories/XSum/WMT14/Sudoku); codebook utilization 62–90% (Table 1). Errors = named entities, numerals, diacritics, markup (Table 11).
- Unconditional Gen-PPL (GPT-2-large): TinyStories 15.41 @12 NFE (data 9.67; FMLM+ 15.43 @128); LM1B 93.05 @12 (data 53.51; DUO 97.30 @128); OWT 83.12 @32 (data 14.15; DUO 77.69 @1024); holds under four other scorers (Table 7). XSum 35.0/12.8/28.0 @8 NFE vs AURORA-LM 34.7/12.2/26.6 @128; with MBR 37.3/14.0/29.6. WMT14 22.6 BLEU @11 (E2D2 24.8 @64; NCM+MBR 25.2). Sudoku 99.5/96.5/86.1% @12 NFE. Wall-clock: 21× (LM1B), 10× (OWT), 31× (XSum) on H100.
- **"Low-loss degradation" is not in the paper** — the phrase and phenomenon are absent (full-text search of HTML and PDF). No loss-that-falls-while-quality-collapses effect and no head optimizer instability are reported. What *is* reported as degradation: (a) DLM quality drops with fewer sampling steps (Fig. 5); (b) **exposure bias** — training on clean codes vs. inference on own codes lets errors accumulate across levels; fixed by conditioning corruption (App. F.3); (c) per-level decoded quality is **not monotonic** (App. J.2); (d) tokenizer errors are permanent (0.01–1.21%); (e) "occasional artifacts at coarse-level transitions" (App. I). The nearest real "concept head degrades" result is Meta's LCM (2412.08821): "directly minimizing the MSE loss in the embedding space does not yield good results" — a regression-head finding, not applicable to NCM's CE head.

## 5. Ablations — what mattered (TinyStories unless noted)
1. **Conditioning corruption — largest effect.** Moderate corruption "greatly improves" Gen-PPL; too much destroys the conditioning signal (Fig. 13; exact numbers UNVERIFIED).
2. **Number of levels:** Gen-PPL falls for K ∈ {4,8,16,32} with diminishing returns; all reconstruct ≥ 99.95% (Fig. 9).
3. **Attention pattern:** block-diagonal 15.41 vs sliding-window 17.84 vs block-causal 19.63, and fastest (5.65 vs 6.83/7.90 s; Table 9).
4. **Loss weighting α:** flat 18.9–19.0 for α ≤ 1, 19.4 at α = 1.5 — over-weighting coarse levels slightly hurts (Fig. 12); do not up-weight a tool call's early planning tokens.
5. **Context encoder:** frozen T5-small gives +0.10/+0.15/+0.24 ROUGE-1/2/L but +35.3M params (+40%) → rejected (Table 10).
6. **Decoding:** CFG helps WMT14 (peak w = 1.0), marginal on XSum (peak w = 0.5); MBR adds +4.48 ROUGE-1 from K = 1→256 (Figs. 14–15).
7. Level schedule (Fig. 10) and nested dropout have no numeric ranking or magnitude in the text (UNVERIFIED).

## 6. Failure modes and training stability
- Reported: tokenizer entity/numeral swaps; error accumulation across levels; non-monotonic intermediate levels; artifacts at coarse-level transitions; WMT14 trails E2D2 without guidance; excessive corruption hurts; fixed K and lengths (App. I).
- **Not reported:** loss spikes, divergence, LR sensitivity, or any optimizer trick for the generator. The head is a vanilla AdamW CE classifier at LR 3e-4, clip 1.0, BF16. The only instability here is from our own G0 notes, not the paper: a 144M tokenizer diverged at LR 1e-3 / batch 64 (VQ loss → 1e10); the 60M recipe was stable.

## 7. What this means for us (64M action head over frozen Qwen2.5-Coder-1.5B)
- **Their head never sees text as a target.** The generator is trained only on discrete codes; text appears solely through the frozen tokenizer's decoder. Our two failed runs put token-level loss on reassembled code streams — the analogue would be training NCM's generator on decoder-reconstructed tokens instead of codes. Fix the *target*, not the optimizer: define a finite action vocabulary (tool name, file id, line span, edit op) and train with CE on it, as NCM does with 4k–8k-way codebooks.
- **Teacher-forcing with corrupted conditioning is their #1 ablation.** Train on all steps in one pass with clean labels, but randomly replace part of the *conditioning* context (previous actions, tool outputs) — mean 50% in NCM; tune by downstream metric, not loss.
- **Scale matched, coupling minimal.** NCM's 88–120M head sits over a frozen 36–144M tokenizer via one projection plus a frozen prompt-embedding table. A 64M head over a frozen 1.5B trunk is the same pattern: project trunk states to head width, freeze everything else, keep the head a standalone 12-layer transformer, not a logit layer.
- **Hyper-parameters to copy:** peak 3e-4 → floor 3e-5, warmup 500–1,000, AdamW(0.9, 0.95), wd 0.1, clip 1.0, dropout 0.1, BF16, 50k–350k updates at global batch 256–2,048 sequences (≈65k tokens/step for LM1B). Scale LR down if our batch is smaller (§6).
- **Evaluate exact-match on whole actions, never loss.** NCM shows no loss curves as quality evidence; every claim is Gen-PPL/ROUGE/exact reconstruction. Our G0 measurement (99.79% token-exact → 93.5% window-exact over 48 tokens) shows token accuracy compounding into action failure — pytest pass-rate is the right analogue.
- **Released configs add inference-time repetition control the paper never mentions** (`frequency_penalty` 11.5, `adjacency_penalty`, `frequency_allowance`); semantics UNVERIFIED without reading `inference.py`. Parallel/non-AR emission needs explicit anti-repetition — plan for it if we emit a tool call in one shot.
- **Paper/artifact discrepancy:** paper Table 5 lists XSum K = 8 and EMA decay 0.95; the released XSum config has 9 levels ([4,6,10,14,20,26,32,40,48]) and decay 0.99. Port from the artifact.
