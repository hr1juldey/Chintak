# 08a. outreach/DIFFUSION_CODE_PEOPLE.md (396 ln, 2026-12-02), first-hand

An outreach dossier (96 people, tier A 10 / B 20 / C 66; 24 published addresses with source URLs; nobody
contacted). Addresses are deliberately NOT copied here: the page needs the field's technical facts, which the
dossier carries in its per-team summaries. Line refs = the document's own lines. [P] = a cited paper's claim.

## Our four public findings as the dossier states them (L13-18)
- F1 loss-mask freebie: fixed-length padded targets silently inflate teacher-forced evaluation: 62.47% headline
  -> 37.4% real.
- F2 rollouts die at the first code: 58/64 first-token deaths; errors do NOT compound: 4/16/64 wrong prefix
  codes cost 1.3/2.6/13.6 points.
- F3 NCM-style corruption + first-code-weighted retrain, pre-registered kill gates.
- F4 honest replication economics on one 12 GB RTX 3060.
- Standing doctrine (L9): nationality is a channel property, never a pitch; openers are work and numbers.

## The diffusion-LLM-for-code field, model by model
- DiffuCoder (L87-91) [P arXiv:2506.20639, ICLR 2026, Apple MLR + HKU]: 7B diffusion LLM on 130B code tokens;
  AR-ness metrics (local and global); coupled-GRPO (+4.4% EvalPlus); its RL ran on 21K samples. Code generation
  has lower mean, higher variance in global AR-ness: "the model tends to produce later tokens first, leaving
  some early masked tokens un-recovered until much later". Reward pipeline gates on format + Python syntax
  before test pass rate.
- LLaDA (L136-140) [P arXiv:2502.09992, NeurIPS 2025 oral, Renmin + Ant]: 8B masked-diffusion LLM trained from
  scratch on 2.3T tokens, competitive with LLaMA3 8B; fixed-length inference (max 256/512). LLaDA 1.5 (VRPO)
  exists because masked-diffusion log-likelihood estimates are high-variance.
- Dream 7B (L176) [P arXiv:2508.15487, HKU NLP + Huawei]: adapted from Qwen2.5 7B weights; context-adaptive
  token-level noise rescheduling. Theory: Lin Zheng's reparameterized discrete diffusion (RDM) (L193).
- Dream-Coder 7B (L177) [P arXiv:2509.01142]: first fully open diffusion LLM for code: adapted from Qwen2.5-Coder
  7B on 322B tokens; SFT "mitigates padding anomalies via random truncation and a padding penalty", then RL with
  verifiable rewards; 21.4% pass@1 LiveCodeBench.
- DreamOn (L178) [P arXiv:2602.01326, ICLR 2026]: diffusion code infilling beyond the fixed-size canvas
  (dynamic, variable-length generation).
- L179: "the closest published program to Chintak's architecture: a diffusion model built on a Qwen-family code
  trunk". "Beyond Autoregression: Discrete Diffusion for Complex Reasoning and Planning" (Ye et al., ICLR 2025)
  is the planning-level version of our F2 (rollouts die at the first code; errors do not compound).
- Stable-DiffCoder (L213-216) [P arXiv:2601.15892, Jan 2026, HUST + ByteDance Seed]: block-diffusion
  CONTINUAL PRETRAINING on the AR Seed-Coder 8B checkpoint; small-block diffusion, block size 4; 1.3T tokens;
  controlled study: diffusion training can exceed the AR counterpart under identical data and architecture;
  any-order modelling helps editing, reasoning and low-resource languages; the small-block (size 4) curriculum
  keeps contexts AR-like.
- Seed Diffusion Preview (L231) [P arXiv:2508.02193, ByteDance Seed]: 2,146 tokens/s on H20 GPUs; two-stage
  diffusion training (pattern filling -> logic editing); constrained-order learning; on-policy efficient
  parallel decoding.
- Empirical study (L241, L251) [P arXiv:2509.11252, TOSEM 2026, Tsinghua + PKU]: 7 representative diffusion LLMs
  on HumanEval/MBPP/LiveCodeBench + long code: promising but uneven; stronger length extrapolation. Same group:
  grammar-constrained decoding for diffusion LLMs (Lookahead-then-Verify, arXiv:2602.00612).
- SpecRef (L259) [P arXiv:2606.27474, ACL GEM 2026, IIIT Hyderabad + Microsoft]: training-free hybrid
  (Phi-2 2.7B drafter -> entropy-guided selective masking -> LLaDA-8B refiner): +25.8% absolute over standalone
  diffusion on code. Four findings: (1) code benchmarks conflate structural discovery with logical correctness
  (a syntactic scaffold lifts LLaDA from about 0% to over 20% HumanEval); (2) REFINEMENT TENSION: multi-stage
  correction degrades already-correct tokens; (3) log-likelihood and generative evaluation rank models
  differently; (4) standard Python post-processing (.strip(), textwrap.dedent()) silently breaks evaluation for
  non-AR generators.
- Gemini Diffusion (L273): about 1,479-2,000 tokens/s; HumanEval 89.6% against Gemini 2.0 Flash-Lite 90.2%.
  DiffusionGemma (L274) [P arXiv:2608.00146, DeepMind]: fine-tuned Gemma 4 MoE, 25.2B total / 3.8B active;
  256-token blocks; SFT -> RL + sampler distillation; about 1,500 tokens/s on one H100; retains AR capability ->
  "a path toward hybrid diffusion-AR decoding"; RL shortens generations; a fine-tuning recipe at about 10% of the
  token budget (L276).
- Mercury Coder (L285, Inception Labs): first commercial diffusion LLM, launched code-first; 1,000+ tokens/s.
- D2F (L301) [P arXiv:2508.09192, ICLR 2026, SJTU]: "Diffusion LLMs Can Do Faster-Than-AR Inference via
  Discrete Diffusion Forcing": block-sequential + intra-block diffusion generation on LLaDA/Dream.
- L311-313: "Constrained Code Generation with Discrete Diffusion" (arXiv:2605.16829: intervention/remasking for
  constraints); "Diffusion is a Code Repair Operator and Generator" (arXiv:2508.11110); Fast-dLLM / Fast-dLLM
  v2 and S2D2 (decoding acceleration for diffusion LLMs).
- L294-304: "AR-Diffusion" is not a code-diffusion team (three unrelated things; arXiv 2508.09148 is Motif 2.6B).

## What this means for the architecture page
1. Diffusion writing on a Qwen-Coder trunk is proven twice at 7B-8B: Dream-Coder (adapt from Qwen2.5-Coder 7B,
   322B tokens) and Stable-DiffCoder (block diffusion on an AR coder, 1.3B... 1.3T tokens, exceeding the AR
   baseline). Our trunk is Qwen2.5-Coder-1.5B: same family, smaller.
2. The known sicknesses of that writing mode, each with a published cure to copy: padding anomaly (Dream-Coder's
   padding penalty), fixed-length canvas (DreamOn's variable length), late recovery of early tokens
   (DiffuCoder's AR-ness; Stable-DiffCoder's block size 4), refinement tension (SpecRef: do not re-touch
   correct tokens: our ruler already counts a changed-correct window as a failure).
3. Hybrid AR-diffusion decoding is where the field is heading (DiffusionGemma keeps its AR capability; SpecRef
   drafts AR and refines by diffusion; D2F is block-sequential with diffusion inside the block). The owner's
   "diffusion writing or autoregressive writing we will figure out later" is the same open choice.
4. Speed is the diffusion mode's prize (1,500-2,146 tokens/s reported) and structure-before-logic is its
   characteristic failure (SpecRef's scaffold result).
