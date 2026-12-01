# JUMP_RESEARCH: techniques for the 8 -> 85 rollout jump

Date: 2026-12-01. Sources: web research pass (scheduled sampling literature,
RFT/best-of-N production practice, SCoRe arXiv 2409.12917) plus the
campaign's own ledger (DiffuCoder coupled-GRPO, R2E-Gym patch-min +
best@16, measured in earlier sessions).

Context this digest answers: pl001 measured that data volume moves the
conditional track (47.6 -> 62.47) and does NOT move the rollout track
(8 percent, flat, 20 evals). The jump from 8 to the ~85 percent practical
bar must come from one or more of the levers below. Priorities reflect
cost on the RTX 3060 12 GB and how directly each lever attacks the
measured deficit (self-conditioning under compounding).

## P0 - Best-of-N at decode time (no training)

Sample N candidates, keep the one the verifier scores highest. Our
`src/best_of_k.py` implements it with temperature diversity (`Nib.sample`,
temperature > 0 diversifies - DiffuCoder's point: temperature diversity IS
the search space). Evidence: standard production technique (the "Pro tier"
spend-extra-compute trick; rejection-sampling chapter of the RLHF book).
Cost: N x decode time at inference only; zero training. Expected: harvests
part of the measured 13-point top5-vs-top1 ranking gap. This is the
deployment mode regardless of what else we train.

## P1 - Rejection-sampling fine-tuning (RFT / best-of-N distillation)

Sample N rollouts per episode, keep the ones where referee tests pass,
deduplicate, fine-tune on the winners. Repeat. Evidence: "the single most
common self-improvement step in production pipelines" - the polishing
stage of R1-class models. Maps perfectly to Chintak: we already own a
deterministic outcome verifier (the referee), so the filter signal is
real, not an LLM judge's opinion. Cost: rollouts are GPU time (N x
episodes x ~30 s each); keep the first cycle small (the 82-episode gym
set plus a 500-1000 episode sample, N=16) then a 2-4 h fine-tune.
Memorization-proof by construction: you cannot memorize your way past
tests you have never seen.

## P1 - Scheduled sampling (Bengio et al. 2015)

During training, feed the model's own sampled token as the prefix with
probability p on a decay schedule, instead of always the gold token.
Directly trains "continue from your own mistakes" - the exact measured
deficit. Error bound improves from O(eps T^2) to O(eps T^1.5). Caveats
from the literature: sequential (roughly 1.5-2x step cost), biased
gradient estimate, schedule needs tuning (linear / exponential /
inverse-sigmoid variants); mixed conditioning can confuse early training
if started too aggressively. Map: a `--scheduled-sampling 0.25` trainer
flag; start p=0, ramp to ~0.5 by mid-run. A pl003 with this flag plus
patch-minimized gold answers both the noise and the self-conditioning
deficits in one run.

## P2 - SCoRe-style multi-turn RL for self-correction (arXiv 2409.12917)

The user's wrong-code-repair plan, with its trap documented. Measured
finding: SFT on self-correction traces AMPLIFIES the no-correction bias -
models learn that editing nothing passes more often than editing
something wrong ("minimal-edit collapse"; SFT-on-pairs landed WORSE than
base on self-correction rate). What works: two-stage on-policy multi-turn
RL - stage 1 regularizes for second-attempt coverage, stage 2 trains the
correction reward with a KL lock to the base to prevent collapse. Code
results: 47.3 -> 60.6 percent on MBPP-R. Map: the correction-episode
generator (mutate patch-minimized gold, referee verifies the mutant
FAILS, target = repair) feeds an on-policy loop; the reward is referee
outcome + minimality ONLY (the codec fences grammar by construction - no
syntax terms ever). Cost: highest; needs the RL gym first. Only after RFT
proves the referee loop end to end.

## P2 - DiffuCoder-style coupled-GRPO

Already in the campaign ledger: +4.4 percent at 21K updates on code edit
benchmarks; coupled sampling (sharing a random prefix noise across
candidates) mirrors our chunk-verify loop. Consider after RFT; same RL
gym infrastructure.

## P2 - Plato's Key: rotation-aligned latent transfer across models

Cheng, Liu, Yau & Ré (HazyResearch, Nov 25 2026; video walkthrough
Jia-Bin Huang, watched 2026-12-01). Take a factual key vector from one
LLM, apply ONE rotation + one scale (orthogonal Procrustes, closed-form
SVD, <5k pairs, no gradient descent), paste into a different model:
median 41% answer-flip vs 55% self-swap ceiling (random rotation: 2%).
Cross-family transfers as well as same-family. Ridge/NN translators beat
the rotation in only 7% of comparisons - rigid maps suffice, evidence of
shared geometry, not translator power. Rotations CHAIN (A->B->C retains
99% of direct A->C). A few hundred directions carry most of the
transfer. Layer choice: transfer peaks at 25-40% depth; choosing layers
by representation similarity (bottom 5%) gives 4.5% - similarity does
NOT predict transferability.

Relevance to Chintak:
- RUNG-2 GRAFT ARM: before any head retraining, Procrustes-align the new
  body's hidden states into the current body's latent space (fit on ~5k
  episodes, closed form). If the head keeps working on aligned latents,
  the two-arm race (Qwen3B vs LFM2-2.6B) and phase-2 bodies get an order
  of magnitude cheaper. Cheap first experiment on graft day.
- TERNARY MEASUREMENT (Q6): quantization drift = residual after the best
  Procrustes fit between fp16-body and ternary-body latents on identical
  inputs; plus downstream head accuracy on aligned vs raw latents.
- DARK MEMORIES parallel: 56% of donor-known/recipient-missed facts are
  present but badly keyed; a borrowed aligned key recovers 18% (vs 1%
  baseline). Our head-vs-body question is the mirror: is the task info
  absent from latents, or present-but-badly-read?
- LAYER-CUT QUESTION: our trunk reads last_hidden_state; Plato's Key
  says cross-model transfer lives at 25-40% depth. If graft alignment
  underperforms, test mid-depth cuts for the head input.

Limits: single-step fact keys, base models, <=27B params, median 41% not
100%. Dense 16x1536 conditioning for 800-code generation is far beyond
single-vector swaps - this is evidence of shared SHAPE, not a promise of
interoperability. Treat as a cheap arm to measure, not a plan to rely on.

## Not now - Professor forcing

GAN-style discriminator on hidden states to match teacher-forced and
free-running dynamics. Sound idea, but discriminator training on the
3060 is not worth it before the P0/P1 levers are measured.

## The decision inputs (running tonight)

1. Divergence ledger (where rollouts die) - tells the curriculum.
2. Perturbation sensitivity (accuracy under corrupted prefixes) - tells
   how fragile the conditional is; steep drop = recovery deficit (P1
   levers), flat = content/plan deficit (needs the body).
3. Oracle-latent run (latents that trivially contain the gold) - if
   rollouts still die with oracle latents, the head/paradigm is the wall
   and every lever above is correctly prioritized; if they fly, the
   body's latents are the wall and the rung-2 graft outranks everything
   on this page.
