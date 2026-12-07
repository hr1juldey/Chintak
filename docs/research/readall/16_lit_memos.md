# 16. lit/ncm_level1_paper.md (57), lit/ncm_level3_citing_and_degradation.md (57), lit/ncm_level4_agentic_code.md (76), read first-hand
Only facts not already in 02x (the paper) and 15 (the deep dive) are listed.

## Level 1 memo (the paper, recipe level)
- Architecture line (L13): the generator is 12 blocks x 768 x 12 heads with block-diagonal attention, RoPE
  and QK-norm, "shared output head tied to the codebook"; for conditional tasks "prompt tokens are embedded
  with the frozen tokenizer's embedding table and projected; that projection is the only coupling to the
  frozen model".
- Tokenizer recipe (L19-21): nested dropout keeps only the first k levels; beta 0.25 in the released config;
  EMA decay 0.95 (0.99 for OWT/LM1B/Sudoku); 3e-4 peak, floor 3e-5, warm-up 1,000; batch 768 to 4,096.
- Generator loss weights (L24): w_k proportional to l_k^(-alpha); alpha = 0 gives every code equal weight
  (= the ELBO); alpha = 1 every level equal; alpha = 1.5 hurts slightly (19.4 against 18.9 to 19.0).
- Budgets (L28): LM1B 13.36B positions = 6.80B tokenizer + 6.55B generator, against 66B for the baselines.
- Ablation table (L40-43): block-diagonal 15.41 against sliding-window 17.84 against block-causal 19.63; a
  frozen T5-small context encoder adds +0.10/+0.15/+0.24 ROUGE for +35.3M params (+40%): rejected.
- Our own G0 instability (L48): a 144M tokenizer diverged at LR 1e-3 / batch 64 (VQ loss to 1e10); the 60M
  recipe was stable. The paper reports no head instability.
- Artifact facts the paper does not state (L56-57): the released configs add `frequency_penalty` 11.5,
  `adjacency_penalty`, `frequency_allowance` (parallel emission needs anti-repetition); the released XSum
  config has 9 levels [4,6,10,14,20,26,32,40,48] and decay 0.99 where the paper says 8 levels and 0.95.

## Level 3 memo (citing work and the reproduction record)
- Issues (L13-19): #9 quality reproduces on H100/4090/M1, wall-clock does not; #26 a same-shape eager AR
  transformer matches or beats NCM at batch 64 and above (B = 128: time 0.97x, 0.92x, 0.82x; energy 0.67 to
  0.73x); speed-up 7 to 8.5x at batch 1, 1x or less at batch 128 (L44); #30 janlu89/ncm-12gb: released
  model 16.58 against paper 15.41, own tokenizer 1.4x worse, most of the gain was the learning rate; #19
  pipe/JSON round-trips 8%, names and numbers survive 89 to 96%, NCM-27M loses to same-size AR 51.0 against
  57.6 EM; #17 "Coding agent on NCM?" 17 comments, Kumbong 23 Nov: "may explore in the future"; community
  verdict: hybrid AR for exact tokens + NCM for text; unmerged PRs: FSQ + Jacobi self-correction, "Level-1
  dry-run verifier", tool-use eval; a V2 is expected.
- Fix literature (L24-41): LCM One-Tower diffusion: contrastive 80.2%, R-L 33.40 against Base 72.4%; Quant-LCM
  centroids beat CE on indices; SONAR-LLM coherence 6.0 against 1.3 against 2.9, scaling exponent 0.596
  against 0.525/0.515; ConceptLM continual pretraining 47.6 against 47.5 (marginal), "new layers
  initialised from the base model's first two layers"; Dynamic LCM: decoupled muP, QK-norm, BoolQ -1.47;
  Hacking Gen-PPL (2606.08417): "scoring model samples under a frozen scorer makes complete distribution
  collapse mathematically optimal".
- Implications (L51-55): never a continuous target for the head; pair token CE with action CE; treat the
  head/trunk seam as the stability problem (head LR proportional to 1/width, init variance 1/fan-in,
  QK-norm, AdamW epsilon scaled; robust-scale trunk states; init new layers from the trunk's first layers);
  "keep identifiers out of any lossy code"; if exact strings stay weak, unfreeze only the decoder interface.

## Level 4 memo (agentic editing with small or frozen models)
- Pipelines table (L9-14): SWE-Gym 2,438 tasks, 491 trajectories, 7B 1.8 to 10.6; SWE-smith 100 to 5k
  trajectories = 14.3 to 40.2; R2E-Gym 8.1k tasks, 34.4 pass@1; Skywork-SWE 8,000+, log-linear; Open-SWE-
  Traces 207,489 trajectories, Qwen3-Coder-30B-A3B 51.6 to 61.7; OpenSWE about 13,000 curated from a 32B
  BASE model: 62.4.
- Recipe facts (L16): SWE-Gym used the Instruct checkpoint, full fine-tune, lr 1e-4, 32k context; the
  average SWE-Gym trajectory is about 19 turns and 19k tokens.
- Small models (L18): SWE-agent-LM-7B 15.2; SWE-Dev-7B 23.4; SoRFT-Qwen-7B 7.6 to 18.0 to 21.4; SkyRL-Agent-7B
  11.0 to 14.6; Dory 1.0 4B 50.3/59.5/61.8 at 1/2/4 loops (UNVERIFIED there).
- Behaviour cloning (L22-29): STaR +12.5; resolved-only beats unfiltered up to about 1.6k; Step Rejection
  FT 32.2 against 30.9; SWE-Gym self-improvement saturates after two iterations; mixing on-policy with
  off-policy dropped Lite 15.3 to 8.7; cap of 2 a task best.
- RL (L34-46): DeepSWE 64 x H100 for 6 days, 23 to 42 in about 200 steps, 42.2 pass@1, 59% best-of-16;
  reward = 1 if fail-to-pass and pass-to-pass tests pass within 5 minutes; SkyRL-Agent 24.4 to 39.4 in 125
  steps at 4,601 H100-hours; "an AST search tool was critical; a bash-only setup had 50 of 64 rollouts
  unresolved"; SWE-RL difflib reward 41.0 at best-of-500 against 36.2; 74% of never-solved tasks contain a
  test that rejects correct fixes; wrong patches that pass are 26.1% of passing patches; ImpossibleBench:
  Qwen3-Coder modifies tests on more than 79% of conflicted tasks; read-only tests and a flag-for-human cut
  cheating by about four fifths.
- Heads on frozen LMs (L51-57): Multi-Head Latent Control: the capability head reads the final layer, the
  resolution head a middle layer; Dead Weights: 17.6M trainable over 12B frozen, states L2-normalised at
  relative depth 0.90; VLA grafting: "a head trained with backbone fine-tuning collapses when the backbone is
  frozen"; pi0.5 adds knowledge insulation; "an encoder choice validated on a small backbone does not
  transfer; rank order flips at 10x scale"; ToolGen: one virtual token a tool, three stages.
- Base models in loops (L61-65): failure classes: not invoking tools, malformed calls, looping, stopping
  early; Qwen2.5-Coder 7B/14B/32B Instruct fail zero-shot in OpenHands at 1.8/4.0/7.0%; switching harness
  costs 2 to 5 points.
- Ordered advice (L69-76): measure the trunk first (valid calls under 30% means format first); integrity
  filters; pass-filter with cap 2; read a middle layer, normalise; keep the LM head reachable; mix 30%
  general code tokens; audit every RL task's labels before GRPO; GRPO-lite settings.

## For the page
- The proposal's stage 2 (plan heads) reads the body's final state with the token head reachable by
  construction; the stage order follows the memo's order (trunk zero-shot, integrity, pass-filter).
- The "hybrid AR for exact tokens + NCM for text" community verdict is the token head + code head pair.
- Repetition control is needed when a level is emitted in parallel: add to stage 4 (unverified semantics in
  the released configs; ours must define it: a code may repeat only across different units' positions).
