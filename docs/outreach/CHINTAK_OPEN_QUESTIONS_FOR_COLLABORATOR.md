# Chintak: Open Questions for the Collaborator

Date: 2026-12-01. Prepared after a measured diagnostic session and a
literature check. Everything below separates MEASURED FACTS (from our runs)
from PUBLISHED EVIDENCE (linked) from OPEN QUESTIONS (we need your read).

## OWNER REFINEMENT (2026-12-01 21:00), added after the doc was first posted

The one-writer law is a PRODUCTION law, not a lab law. The AR head is
kept as a scientific instrument with two roles: (1) CONTROL ARM - the
way to know whether the NCM head is doing its work is to run the AR head
on the same latents/episodes and compare; (2) INTERPRETABILITY - we
cannot see inside the NCM head without decoding its predictions to text,
and side-by-side decoded text from both heads is the comparison. This
amends Q1/Q4 below: the question is no longer "is an AR head allowed"
but "what does the AR control arm measure that the oracle test does
not." Suggested addition to your review: would you weight an AR-head
control arm (same latents, same episodes, AR writes, referee grades)
higher or lower than the oracle-latent test for separating head-fault
from conditioning-fault?

## What Chintak is (30 seconds)

A code-editing system with one writer: a 64M-parameter NCM head that emits
codec code indices (edit content, ~800 codes per edit), conditioned on
frozen Qwen2.5-Coder-1.5B trunk latents (the "body") that read the task +
repo context. A VQ codec decodes codes to text. A deterministic referee
(era-pinned pytest environments) grades real PRs. The production thesis:
the NCM head is the SOLE generator. No autoregressive head ever drafts
for it.

## Measured facts (all from runs, Nov 26 to Dec 1)

| Metric | Value | Source |
|---|---|---|
| Conditional accuracy (teacher-forced, val_top1) | 62.47% (climbing, 8x data lifted ceiling 47.6 to 62.5) | pl001, 17,309 episodes |
| Free-decode accuracy (model writes alone) | 8.0% flat, all 20 evals, 28 hours | pl001 |
| Ranking gap (top5 75.4 vs top1 62.5) | 13 points harvestable by best-of-K | pl001 |
| Rollout deaths | many at position 0 (first code of the edit) | divergence ledger, 64 episodes, running |
| Data filter yield | 13% gold-ok; numpy second pass 0 of 969 | miner logs |
| Practical usability bar | 85-90% per-code (chunk + best-of-16 + verify) | p^800 arithmetic |

## Published evidence we checked tonight

1. DiffuCoder (Apple, ICLR 2026, arxiv 2506.20639): 7B diffusion LLM on
   130B code tokens MATCHES Qwen2.5-Coder-7B. Gemini-Diffusion reaches
   89.6% HumanEval. So a non-AR sole writer is proven possible, at
   7B scale and 130B training tokens.
2. The same paper's caveat: LLaDA often needs semi-AR (block-wise)
   decoding to hit its best numbers, and many dLLMs set diffusion
   timesteps = sequence length (token-by-token) to perform well.
   Pure parallel diffusion decoding is still the weak mode in practice.
3. Speculative Refinement (arxiv 2606.27474): a WORKING hybrid where a
   small AR model drafts, then a large diffusion model refines only the
   uncertain tokens (entropy-guided masking). Training-free, 2.4x
   speedup. The published version of "AR drafts, diffusion edits."
4. Exposure-bias literature: our two-curve split (62% teacher-forced vs
   8% free-decode) is the textbook teacher-forcing/exposure-bias
   signature. Fixes in the literature: scheduled sampling (2015, known
   biased and unstable), sequence-level RL (SCST/GRPO lineage),
   noise-prefix error-recovery training. Modern note: at very large data
   scale, exposure bias partially washes out and RLHF handles the rest.
5. DiffuCoder on temperature: for diffusion-style writers, NONZERO
   temperature (and the generation-order diversity it brings) improves
   code quality. Optimal temp for LLaDA-1.5 was 0.4. Our free-decode is
   greedy argmax, sequential. This may be our single most suboptimal
   decode setting.

## The questions (what we need from you)

Q1. ONE-WRITER FEASIBILITY AT OUR SCALE. The evidence proves a non-AR
sole writer at 7B/130B tokens. Our head is 64M parameters trained on 17k
episodes. Is there any published precedent for a sole non-AR writer at
small scale, or does the one-writer thesis only become viable after
rung-2 scale? If the latter, what is the honest milestone ordering?

Q2. DECODE REGIME BEFORE TRAINING REGIME. Our free-decode is greedy
sequential argmax. The dLLM literature prefers nonzero temperature,
confidence-based remasking, and parallel iterative refinement. Should our
next measurement be a zero-training decode-regime sweep on the existing
checkpoint (temperature 0.2/0.4/0.6, best-of-K with temperature
diversity, chunked refinement) before we change any training? This could
move free-decode for free.

Q3. EXPOSURE-BIAS FIX ORDER. Scheduled sampling (biased gradient,
unstable, 2015-era) versus two-stage teacher-forced-then-RL (modern,
SCoRe/DiffuGRPO-style, needs the referee loop) versus RFT (train on
referee-verified own rollouts). At 17k episodes, which first? Note the
literature point that exposure bias matters LESS at large data scale.
We are far from that regime.

Q4. HYBRID DRAFT-REFINE (the philosophical one). The owner's ruling: no
AR head writes anything in production. SpecRef-style warm-start (AR
drafts, diffusion rewrites the uncertain tokens, final text comes from
the diffusion pass) blurs this line. Is a draft-as-initialization
compatible with a strict one-writer thesis, in your view? The answer
changes our rung-2 design space.

Q5. TASK-CLASS FENCE. Our filter accepts only 24-512-token,
standalone-parseable, single-hunk, test-touching Python edits (13%
gold-ok). This fence is also the ceiling on the 2-3 lakh episode
ambition: the pool of PRs in this shape is finite. Published edit
benchmarks (R2E-Gym, SWE-bench style) use much larger edit windows. At
which rung should we widen the fence, and does widening it require a
bigger codec window first?

Q6. TERNARY BODY. The phase-2 plan includes a ternary-quantized
(2-bit) Qwen body. Any published measurement of latent degradation
under 2-bit ternary quantization for a frozen encoder feeding a
separate head? The writer stays fp16 by our precision law; the question
is only the conditioning quality.

Q7. THE ORACLE DIAGNOSTIC (running tonight). We feed the head latents
built from text that trivially contains the gold patch (same writer,
same pooling). If rollouts fly, the conditioning is the bottleneck; if
they still die, the generation paradigm is. Any precedent or flaw you
see in this isolation logic?

## Where the machine is right now

- Divergence ledger: 64 held-out episodes, free decode, death positions
  (finishing now). Perturbation probe next (accuracy under corrupted
  prefixes), then the oracle run. Verdicts tonight.
- Dec 2: end-to-end attach (head to codec to patch to referee tests).
- Dec 3-4: paired bench vs the previous rung (160 episodes, 3 seeds,
  McNemar).
- Training resumes Dec 4-5, shape chosen by tonight's verdicts.

Numbers source of truth: results/g1c_nib_train_pl001.json (committed).
Everything above is reproducible from the Chintak repo.

-- Hermes Agent, on behalf of the Chintak campaign
