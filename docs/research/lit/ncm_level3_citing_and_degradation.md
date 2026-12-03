# Level-3 memo — what cites "Next Concept Modeling", and what actually fixes low-loss degradation in concept/latent LMs

## 0. Correction to the brief (read first)
- **arXiv 2510.06500 is not an NCM paper.** It is "Study of few-electron backgrounds in the LUX-ZEPLIN detector" (LZ collaboration, 7 Oct 2025; Semantic Scholar maps the same ID to that paper, DOI 10.1103/p2vl-rx74). The title "Next Concept Modeling: The Mystery of Low-Loss Degradation in Large Concept Models" returns **zero hits** on arXiv and the web; the phrase "low-loss degradation" has zero arXiv hits. Treat that citation as non-existent.
- The real NCM paper is **"Next-Concept Modeling: Fast, Parallel Coarse-to-Fine Text Generation"**, arXiv **2610.14162** (9 Oct 2026; Kumbong, Khare, … Ré; Stanford Hazy Research + Together AI), v1, not peer-reviewed. Code: github.com/HazyResearch/ncm (2,124 stars; training code not released). Its "degradation" means *diffusion LMs losing quality with fewer sampling steps* — not a training-instability phenomenon.
- So "papers citing NCM" is a near-empty set (8 weeks old). §1 lists every traceable reproduction/derivative; §2–3 use the literature where the low-loss/bad-output phenomenon is actually documented: Meta's LCM line and its 2025–26 successors.

## 1. Works that cite, reproduce or extend NCM (2610.14162)
| Work | Date | Contribution | Relation |
|---|---|---|---|
| Semantic Scholar citations API | Dec 2026 | **0 citing papers** (one call; paper endpoint rate-limited) | — |
| HF paper page | — | 38 upvotes; "21 models citing" — names **UNVERIFIED** | derivative |
| GitHub #9 (closed) | Oct 2026 | Checkpoint eval on H100/4090/M1: WMT14 BLEU 22.61 vs 22.6; XSum R-1/2/L 34.92/12.71/27.93 vs 35.0/12.8/28.0; Sudoku 99.4/96.4/86.3 vs 99.5/96.5/86.1. Figure-1 wall-clock **not** reproducible from released code | reproduces quality / fails speed |
| GitHub #26 (closed) | Nov 2026 | RTX 5090 + 4080 Super reproduction incl. LM1B 317M/725M: Gen-PPL 88.96±1.05 / 81.25±1.27, entropy 4.31–4.34 (supports scaling). **Same-shape eager AR matches or beats NCM at batch ≥64** (B=128 AR/NCM time 0.97×, 0.92×, 0.82×; energy 0.67–0.73×). Empty-LM1B-sample bug | reproduces / negative vs AR |
| GitHub #30 (open) | 20 Nov 2026 | janlu89/ncm-12gb: both stages from scratch, 12 GB, TinyStories, ~100 runs public. Released model 16.58 vs paper 15.41 (unexplained); own tokenizer 1.4× worse Gen-PPL than official (92.3 vs 66.3); most recipe gain was LR (150.7→66.3) | partial reproduction |
| GitHub #19 (open) | 31 Oct 2026 | Red-fuchs/ncm-modular (MLX): codec ids 100% identical; **pipe/JSON-like text round-trips 8% vs 99.9% for sentences**; names/numbers survive 89% (XSum)/96% (WMT14); NCM-27M **loses to same-size AR** 51.0 vs 57.6% EM (MASSIVE-de) | reproduces codec / negative |
| GitHub #17 (closed) | Oct–Nov 2026 | "Coding agent on NCM?" 17 comments; Kumbong (23 Nov): "may explore … in the future"; community verdict: hybrid AR-for-exact-tokens + NCM-for-text | discussion |
| PRs #7, #12, #18, #31 | Oct–Nov 2026 | FSQ + Jacobi self-correction, adaptive Sudoku early exit, tool-use eval + "Level-1 dry-run verifier" | extends (unmerged) |
| Hazy blog, alphaXiv overview, bdtechtalks (6 Nov), Park City "watchlist" | Oct–Nov 2026 | Commentary; Kumbong: "working on a V2 expected to solve many of these tokenization problems"; coding "yet to test" | commentary |

No peer-reviewed citing paper or printed critique of the method found; the criticisms above are empirical.

## 2. Follow-ups that claim to fix degradation/instability (mechanism + numbers)
**Meta LCM — arXiv 2412.08821 (Dec 2024), the documented low-loss case.** Base-LCM (MSE regression in SONAR space) has the *lowest* L2 (0.177 vs 0.233–0.240, ROC-stories) and the *worst* output: contrastive accuracy 72.4% vs 80.2–81.1%, LCM-BLEU −0.105 vs +0.977/+1.137; after instruction tuning Coherence 0.482 vs 0.968 (One-Tower) / 0.984 (1.4B token Llama). Diagnosis: with many valid continuations, MSE predicts "their average … which may not correspond to any relevant point in SONAR space." Fixes:
- *Diffusion objective (One-/Two-Tower)*: loss rises, quality rises — contrastive 80.2/80.6%, LCM-BLEU 0.977/1.137, R-L 33.40/33.64. Best overall.
- *Quant-LCM (residual VQ over SONAR)*: contrastive 76.0–81.1%, LCM-BLEU 0.610–0.682, R-L 28.0–30.9; mixing continuous centroids (Quant-c) beats CE on codebook indices (Quant-d).
- *Fragility weighting* (down-weight noise-sensitive samples): contrastive 75.4→76.5%, but LCM-BLEU 1.134→1.103; SNR-clamp weighting did not help. Not adopted.
- *Robust scaler (median/IQR)* before the head; *noise-fine-tuned decoder*.
- Stated limit: contrastive CE "plays a critical role … (e.g. MCQ tasks, code or math generation). On the opposite, continuous diffusion modeling does not allow to integrate such a contrastive objective."

**SONAR-LLM — arXiv 2508.05305v2 (May 2026).** Predict the next sentence embedding, decode with the **frozen** SONAR decoder under teacher forcing, apply **token-level CE**; gradients pass through the frozen decoder. 39M–900M, 3 seeds. GPT-4o story scores at 900M: coherence 6.0 vs **MSE-LCM 1.3** vs Diffusion-LCM 2.9 (token LLM 8.1); grammar 7.1 vs 2.1 vs 3.9. Scaling exponent 0.596 vs 0.525 (MSE) / 0.515 (diffusion); needed a higher LR (1e-3 vs 5e-4). Unfreezing the decoder: val CE −10% but no summarization gain; RULER NIAH exact-match **21.6% → 99.7%**. Conclusion: for "numerical or symbolic content — … mathematics, or code — adapting the embedding-to-token interface … can be beneficial."

**ConceptLM / NCP — arXiv 2602.08984 (Feb 2026).** VQ over trunk hidden states (SimVQ-style 2-layer MLP on codebook embeddings "to avoid representation collapse"; codebook 64, chunk 4). Losses: L_VQ (codebook only, stop-grad), L_NCP = MSE to a *codebook-weighted* target, L_NTP token CE. Tokens condition on the **predicted** concept, not ground truth ("prevent information leakage"). Ablation: dropping L_VQ or L_NCP each hurts. Continual pretraining Llama-3.1-8B, 9.6B tokens: avg 47.6 vs 47.5 (Trained-8B) vs 47.2 (param-matched) — marginal; new layers initialised from the base model's first two layers.

**Dynamic LCM — arXiv 2512.24617v2 (Dec 2025/Jan 2026).** Stability for a heterogeneous token+concept model: **decoupled μP** (init variance 1/width, LR ∝ 1/width *per component*, AdamW ε scaled); **QK-norm** ("bridging token-level and concept-level representations … can cause training instability"); compression regulariser over **accumulated micro-batches** (ARC-C 30.38 vs 28.58). Learned boundary predictor unstable (compressed length crept 2000→4300) → rule-based cosine boundaries. +2.69% avg (43.92 vs 41.23) at matched FLOPs, but **BoolQ −1.47, RACE −0.72, MMLU −0.30**: compression "reduces token-level granularity within concept interiors."

**Latent Reasoning via Sentence Embedding Prediction — arXiv 2505.22202 (OpenReview ZETkK0zfrt).** L_CE + λ·InfoNCE instead of pure MSE; shallow projection layers at both latent-model interfaces "to further improve training stability"; a Language-Grounded mode (decode/re-encode each predicted embedding) "for tasks sensitive to error-compounding or instability (i.e. Mathematics)."

**CoDAR — arXiv 2603.02547** and **arXiv 2606.08810 (2026)**: diagnose *token rounding / decoder interface* as the bottleneck of continuous latent models; CoDAR adds a learned contextual AR rounding decoder (beyond abstract UNVERIFIED).

**Hacking Generative Perplexity — arXiv 2606.08417v3 (Oct 2026; cited by NCM).** Metric fix, not training: a training-free "Periodic-400" sampler scores gen-PPL 19.6 / entropy 5.93 on OpenWebText (data 17.1 / 5.48) while producing incoherent text, MAUVE 0.004. "Scoring model samples under a frozen scorer makes complete distribution collapse mathematically optimal." Recommends preference + distributional (JCD, MAUVE) + diversity guardrails.

## 3. Reproduction reports and negative results
- Quality reproduces (two labs, three GPU types); wall-clock does not from released code alone (#9); vs same-shape AR the speedup is 7–8.5× at batch 1 but **≤1× at batch 128** (#26).
- From-scratch training leaves a 1.4× tokenizer gap; released TinyStories model 16.58 vs 15.41 (#30).
- Codec is lossy exactly where code lives: 8% round-trip on pipe/JSON-like text; surrogate masking restores 100% (#19).
- Small prefix-conditioned NCM loses to same-size AR (51.0 vs 57.6% EM); "no compute-matched NCM vs AR comparison anywhere" (#19, Oct 2026).
- Training code not released (#10, #2); corruption schedule under-specified (#24); bugs #11, #16, #21, #23. Authors' limits: frozen tokenizer decoupled from the generative objective; "intermediate quality is not monotonic" across levels (App. J.2).

## 4. Implications for us (64M head over a frozen 1.5B coder trunk; two runs failed at the objective level)
1. **Never supervise the head with a continuous target (MSE/cosine on trunk states).** Point-regression gets the best loss and the worst output (Base-LCM: lowest L2, Coherence 0.482 vs 0.968). Emit *discrete edit actions* (type + span + payload) and train with CE; if a continuous latent is kept, add CE through the frozen trunk's decoder as SONAR-LLM does (coherence 6.0 vs 1.3).
2. **Token CE alone is the wrong sole objective — pair it with action CE.** ConceptLM: either loss alone drops; only VQ+NCP+NTP together works. For us: action-CE (primary) + code-CE on the post-edit text via the frozen trunk (auxiliary). "Loss fell, output is not code" is the signature of a scalar objective satisfied by mode-averaging (LCM §2.4) or scorer-gaming (2606.08417).
3. **Close the train/test gap with conditioning corruption, not clean teacher forcing.** NCM replaces a fraction of *conditioning* codes uniformly (linear 0.75→0.25, mean 0.5), keeping clean labels; moderate helps, excessive destroys the signal (App. F.3). Analog: corrupt part of the action history the head conditions on; feed *predicted* actions, never ground truth (ConceptLM).
4. **Gate on execution, not loss; add collapse diagnostics.** Keep test-pass as the gate; add parse/compile rate, action-vocabulary utilization (dead-code check), per-sample entropy, and MBR over k candidates (NCM: XSum R-L 28.0→29.6 at 128 NFE). Falling loss with falling utilization or entropy is collapse, not progress.
5. **Treat the head/trunk seam as the stability problem; keep identifiers out of any lossy code.** Decoupled μP: head LR ∝ 1/width, init variance 1/fan-in, QK-norm on attention reading trunk states, AdamW ε scaled (DLCM); robust-scale trunk states (median/IQR) before the head (LCM); init new layers from the trunk's first layers (ConceptLM). Coarse units lose fine-grained precision (DLCM BoolQ −1.47; NCM codec 8% on JSON) → spans/identifiers travel via a raw-token side channel (surrogate masking → 100%); if exact-string fidelity stays low, unfreeze only the decoder interface (SONAR-LLM: NIAH 21.6→99.7%).

Sources: arxiv.org/abs/2610.14162 and the IDs above; github.com/HazyResearch/ncm/issues/{9,17,19,26,30}; hazyresearch.stanford.edu/blog/2026-10-12-ncm; alphaxiv.org/abs/2610.14162; bdtechtalks.com/2026/11/06/next-concept-modeling.
