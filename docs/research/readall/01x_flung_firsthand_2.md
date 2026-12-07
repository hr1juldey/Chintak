# 01x. FLUNG study first-hand. Slice 2: L261-540 (boundary numbers, schedule, tables)

## Boundary and schedule (L262-302)
- Numbers, |V| = 151,936, de = 768: 2 ln|V| = 23.86, r* = 4.9626, lambda* = 3.204; at c = sqrt(de) = 27.71,
  t* = 0.848; at c = 1.2, t* = 0.195. For the 8B model (de = 3,584): r* = 4.9013, lambda* = 3.179, t* = 0.9243
  against 0.1967: "de barely moves t*" at a fixed c.
- Consequence: with c = sqrt(de) only a narrow band of informative training signal remains, in [t*, 1]. Below
  t* the noisy input alone determines the token; above t* the language prior must supply it.
- Noise schedule (Eq. 11): t ~ a_b * sigmoid-normal body + a_hi * U[t_hi, 1] + a_lo * U[0, t_lo], with
  s = 0.40, a_hi = a_lo = 0.05, t_hi = 0.55, t_lo = 0.2, so a_b = 0.90. The body's mean is tied to the
  boundary: logit(t*) = ln(c / r*), so mu(c) = mu_ref + ln(c / sqrt(de)); for c = 1.2, de = 768 the shift is
  -3.140 (mu_ref itself is not printed in the text).
- Result: with c = 1.2 and this schedule, token recovery at t = 0.9 stays about 0.04 throughout training
  instead of rising to 0.71: "the noisy input no longer gives the token away".
- A learned schedule (LangFlow: Gumbel over the log noise-to-signal ratio) scored below the fixed one, and both
  fall well short of c = 1.2.

## Self-conditioning and Self-Flow (L308-319)
- Self-conditioning with probability 0.5 during training, in every stage.
- Self-Flow (Chefer et al. 2026): each position takes a second noise level with probability 0.25 (dual
  timestep); a cosine loss of weight 0.8 aligns the student's features after 30% of the blocks with an EMA
  teacher's after 70% of the blocks (the teacher sees only the cleaner input). Ablation: gen-PPL 105 -> 96 ->
  94; MAUVE 0.58 -> 0.55 -> 0.59. On in pre-training only; off in mid-training and SFT.

## Semi-autoregressive training (L321-331)
- Block diffusion's scheme: a clean and a noisy copy of each document, block-causal attention, one noise level
  a block, supervision only on the noisy copy. First block r ~ U{1..C} so a prompt of any length ends on a
  block boundary seen in training. Block size 32 in pre- and mid-training (variable first block), 128 in SFT;
  in SFT only the completion is duplicated.

## Tables (L340-458)
- Table 1, pre-trained: FLUNG (1T tokens) GSM8K 74.24, MATH 39.74, HumanEval 41.50, MBPP 35.64;
  LLaDA-8B (2.3T) 70.34 / 31.44 / 35.40 / 40.04; Dream-7B (18.6T) 77.28 / 39.64 / 57.90 / 56.24.
- Table 2, post-trained (GSM8K / MATH / HE / HE+ / MBPP / MBPP+ / IFEval / MT-Bench):
  FLUNG 8B 64 steps + early stop: 87.9 / 50.5 / 70.7 / 65.7 / 56.5 / 60.8 / 76.0 / 5.68, tokens a forward
  2 (4.8 with early stop); 32 steps + early stop: 88.5 / 49.7 / 70.3 / 65.7 / 56.1 / 61.9 / 75.6 / 5.71,
  tokens a forward 4 (6.5).
  LLaMA3 8B: 67.5 / 29.6 / 57.9 / 54.9 / 55.0 / 60.8 / 49.7 / 7.02.
  OLMo 3 7B: 92.6 / 87.3 / 83.5 / 80.5 / 68.6 / 60.2 / 85.6 / 8.14.
  LLaDA 8B: 79.1 / 31.9 / 40.9 / 36.0 / 41.0 / 50.5 / 62.2 / 5.81; LLaDA 1.5: 79.9 / 42.6 / 41.5 / 37.8 /
  40.8 / 49.5 / 66.2 / 6.01; iLLaDA 8B-thinking (12T): 89.0 / 56.7 / 65.9 / 54.3 / 58.0 / 41.0 / 55.3 / 6.69;
  Dream 7B: 81.0 / 39.2 / 58.5 / 53.0 / 57.2 / 60.3 / 62.5 / 5.84; Sigma 8B at 8 steps: 89.2 / 68.8 / 75.0 /
  72.4 / 58.9 / 63.3 / 45.2 / 4.69 (degrades sharply at 3.6 tokens a forward; warm-started from a strong AR
  model with an auxiliary AR loss).
- Reading: post-training moved FLUNG's HumanEval from 41.50 to 71.7 (30 points). Forwards a 128-token block:
  64 at 64 steps; about 26.7 with early stopping; about 19.7 at 6.5 tokens a forward.
- 1B-scale controlled comparison (four models: AR, masked diffusion with LLaDA's objective, the same with
  uniform-noise corruption, and VFM; 24 blocks, width 1,536, 24 heads; 100B + 20B tokens): the AR model is
  clearly ahead of every diffusion model on all seven tasks; at one token a step VFM and masked diffusion are
  on par on average (23.3 and 24.1); as the step budget shrinks FLUNG loses far less than masked diffusion and
  stays well ahead of uniform-noise corruption; at four tokens a step FLUNG leads on five of seven tasks, at
  eight on all seven.
- Table 7 (1B, multiple choice): FLUNG 1B / MDM 1B / AR 1B: MMLU 25.85 / 27.85 / 34.65; ARC-E 56.60 / 61.60 /
  69.40; the AR model leads on every task but TruthfulQA; FLUNG trails masked diffusion on all. The paper
  attributes most of that gap to the likelihood estimate (a conditional read at the first position of a block
  at pure noise), not to the model.
- Table 8 (base models near 8B): MMLU FLUNG 48.65, LLaDA 65.95, Dream 69.55, LLaMA3 65.45; GPQA 29.05 /
  25.25 / 36.65 / 25.95; HellaSwag 64.40 / 70.50 / 73.30 / 79.10.
- Figure 7, the RL curve (distilled -> after offline DPO -> after online GRPO): code/math mean 41.4 -> 50.8 ->
  56.8; IFEval 54.3 -> 68.6 -> 77.1; MT-Bench 3.7 -> 5.0 -> 5.7; SimpleQA wrong 97.0 -> 33.6; false premise
  corrected 0.0 -> 99.2.

## Lesson for the page
A flow/diffusion head must not be fed a carrier that can grow: fix the embedding radius and put the training
mass above the decodability boundary. The same diagnostic applies to any conditioning input that already
contains the answer (our span arm: 75-90% of units outside the span).
