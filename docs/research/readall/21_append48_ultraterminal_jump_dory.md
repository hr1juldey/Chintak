# 21. PLAN_APPEND_48.md (188), ULTRATERMINAL_STUDY.md (136), JUMP_RESEARCH.md (129), DORY_4B_BODY_ASSESSMENT.md (132), read first-hand; the live ladder read from `runs/codec_v2/config.json`

## THE LADDER, exact (config.json `levels`, and `geo` in scripts/codec_v2_train.py:66-70)
- `geo(K, L)`: r = L ** (1 / (K - 1)); v = [max(1, round(r ** i)) for i in range(K)]; v[-1] = L.
- 32 geometric levels of 1,024: [1, 1, 2, 2, 2, 3, 4, 5, 6, 7, 9, 12, 15, 18, 23, 29, 36, 45, 56, 70, 88,
  109, 137, 171, 214, 268, 335, 419, 524, 655, 819, 1024]: 5,109 codes a page.
- Then 16 more at full resolution: 21,493 codes a page, 48 levels. `FULL` (train.py:61): vocab 151,936,
  ctx 1,024, K 32, E 384, heads 6, dec 10, codes 4,096, bs 8, accum 32, tokenizer Qwen2.5-Coder-1.5B,
  extra_full_levels 16.
- A unit of level k covers 1,024 / L_k tokens, so a span of n tokens touches, over all 48 levels: 49 tokens
  1,096 units; 85: 1,846; 171: 3,651; 334: 7,068; 1,024: 21,493 (computed in 12_dimensions.txt).
- Live at 09:44 IST (status.json): step 222,752; 1,824,784,384 tokens; lr 8.04e-05.

## PLAN_APPEND_48 (owner's order of Sunday 6 Dec 14:44)
- "You resume the training only with all the upgrades tested and applied. Before that, you don't start. You
  plan, test everything and go up to 48 levels with that fine pull, then you go forward."
- Standing law for a trainer change (L7-10): read everything; the plan with exact hunks; apply one by one
  with a parse check; tests with fakes first (every new test must be able to fail); dry run on real data on
  the processor under nice 19; commit; only when all green ONE stop plus resume; report at every step.
- Design facts (L27-40): dictionaries move by average and are not trainable; the 32 trained mixers keep
  their own levels and the 16 new levels get no mixer; a level with no moving-average history explodes
  unless started by the codebook's own `kmeans_init_level`; pull of a level = commit x share x number of
  levels: commit 15, shares 10/720 (levels 1 to 24) and 20/720 (25 to 48).
- Journal (L129-188): 67 tests green; `ckpt_48.pt` sha 73612df23604e2f4, 356 tensors bit for bit equal;
  the old 32 levels read exactly the old model (87.130 / 84.919 / 89.890); with 48: 92.066 / 90.192 /
  94.618; applied 16:21:13; ONE resume 16:21:21 (step 152,740, update 4,773; 230,393,984 params).
- Standing rule since the dry run (L174): "the exam was wrong, not the model" (kept or gained).

## ULTRATERMINAL (2 Dec)
- Dataset: 2,597 runnable agent tasks as Harbor bundles (instruction, sandbox, PRIVATE grader, reference
  solution); 871 of 885 coding tasks are `training_admissible=false`.
- Grader canaries (L34-38): the reference must PASS, a no-op must FAIL, a replay must PASS again.
- The finding that matters (L66-70): with unlimited time, base and adapted models solve about the SAME
  number of tasks; the median time fell from 12 to 8 minutes: "The RL bought efficiency, not new skill."
- Null the video skips (L78-83): a control arm gained 4.0 against 5.9: within noise; a one-step GRPO canary
  on three harder coding tasks: 24 of 24 rollouts scored zero.
- For us (L87-121): RL needs a policy that succeeds sometimes; RFT's job is reliability at codes the head
  can already sample; reward = fail-to-pass pass minus a length penalty beyond the content; per-episode
  `training_admissible`; graft-by-alignment is an analogy to test.

## JUMP_RESEARCH (1 Dec): the levers from 8 to 85
- P0 best-of-N at decode (no training); P1 rejection-sampling fine-tuning (the 82-episode gym set plus a
  500 to 1,000 episode sample, N = 16, then a 2 to 4 h fine-tune); P1 scheduled sampling (error bound from
  O(eps T^2) to O(eps T^1.5); 1.5 to 2x step cost; ramp p from 0 to 0.5).
- SCoRe (arXiv 2409.12917) (L55-67): "SFT on self-correction traces AMPLIFIES the no-correction bias"
  ("minimal-edit collapse"); what works: two-stage on-policy multi-turn RL with a KL lock; 47.3 to 60.6 on
  MBPP-R. DiffuCoder coupled-GRPO: +4.4 points at 21K updates.
- Plato's Key (L78-111): one rotation and one scale (orthogonal Procrustes, closed form, under 5k pairs):
  median 41% answer-flip against a 55% ceiling (random rotation 2%); rotations chain (99% retained);
  "transfer peaks at 25-40% depth; choosing layers by representation similarity gives 4.5%: similarity
  does NOT predict transferability". Limits: single-step fact keys; "evidence of shared SHAPE, not a
  promise of interoperability".

## DORY 4B (2 Dec): the looped body candidate
- Nemotron Labs Dory1.0-4B (arXiv 2611.03998; OpenMDW-1.1, commercial use allowed): "NOT a diffusion LM;
  it generates left-to-right, but the middle of the network is a shared recurrent block applied L times".
- Shape (L18-21, L120-123): hidden 2,560; vocab 131,072; head dim 256; 16 Q / 4 KV GQA; intermediate
  7,168; sliding window 1,024 with 3:1 sliding-to-full interleaving; `tie_word_embeddings false`; bf16;
  `n_recurrent_loops` 2; 72 layers = 16 input + 40 shared recurrent + 16 output; effective depth 72 / 112 /
  192 at L = 1 / 2 / 4.
- Benchmarks (L29-33): SWE-bench Verified 50.3 / 59.5 / 61.8 at L = 1 / 2 / 4 (Qwen3.5-9B: 61.0);
  SciCode 27.3 / 34.94 / 35.11; Terminal-Bench 2.1 12.5 / 18.1 / 22.2.
- Runtime (L42-62): transformers 5.24.1 imports `DoryForCausalLM`; full precision = BF16; weights 7.95 GB
  on disk; "fits ALONE with about 3 to 4 GB headroom"; unvalidated on Ampere (the nGPT fused kernels).
- What changes for the graft (L66-93): the head's input 1,536 becomes 2,560; "pl003 head weights do NOT
  transfer"; the tokenizer changes (151,936 against 131,072): all text re-encodes and the latent cache is
  rebuilt; nGPT states are bounded (sphere), no final norm before the head, per-vocabulary logit scales;
  "body is replaceable, head is not" (owner ruling 30 Nov); whether deeper loops give better latents is
  unmeasured.
- Sliding window (L124-128): positions beyond 1,024 tokens attend to the trailing 1,024 on the sliding
  layers (one full-attention layer in four).

## What the proposal takes
- All unit counts on the page come from the real ladder above.
- Rung 2 (a Dory body) keeps the design and changes the shapes: recon_proj 384 -> 2,560; level embedding
  48 x 2,560; code head 2,560 -> 384 (2.57M shared form). The codebook's readout writes the Qwen
  vocabulary, so a Dory body and the present codebook do not share a tokenizer: the readout's output layer
  (58.34M) is retrained for the new vocabulary, or the body keeps Qwen. Stated as the weld.
- No weight of the present head transfers to a new body; the bridge is distillation (match the old
  writer's code distributions on the same pages), which is dimension-free.
- RL comes last and only when the writer already succeeds sometimes; the reward is tests pass with a
  length penalty; grader canaries (no-op fails, replay passes) are part of every task's admission.
