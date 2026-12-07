# 08b. outreach/CHINTAK_OPEN_QUESTIONS_RESEARCH.md (348 ln, 2026-12-01), first-hand

A research review of the seven open questions put to the collaborator (basis:
CHINTAK_OPEN_QUESTIONS_FOR_COLLABORATOR.md). Line refs = the document's own lines. [P] = a cited paper's claim.

## Executive verdict (L9-19)
- NCM generators: 25.46M (Sudoku), 88.02M (XSum), 119.96M (WMT14): closer to a 64M code-emitting head than the
  7B DiffuCoder result is; it does not prove that 64M parameters and 17k episodes suffice for 800-code patches.
- Run the decode-regime sweep before changing training; sample at each level + candidate selection (MBR or a
  development referee); do not transplant masked-diffusion remasking unless the decoder really is masked.
- First training change: NCM-style conditioning corruption, not classical scheduled sampling; then RFT on
  verified self-rollouts; online RL last.
- The measured split then: 62.47% teacher-forced top-1 against 8.0% free-decode.

## NCM precedent and its limits (L27-41)
- Tokenizer first (multiscale residual VQ-VAE), then frozen; a separate generator emits code indices one level at
  a time, coarse to fine, all positions of a level in parallel; the frozen decoder turns codes back to text.
- Sudoku 25.46M: 99.5 / 96.5 / 86.1% fully solved boards (easy / medium / hard). XSum 88.02M: ROUGE-L 28.0 at
  8 generator evaluations; MBR selection 29.6 at 128 evaluations.
- Exposure: Sudoku 50k updates at batch 1,024; XSum 350k updates at batch 512.
- Corruption of conditioning codes with clean targets: moderate corruption helps, excessive corruption hurts;
  the authors leave "corruption sampled from the model's actual errors" as future work.

## Q1 one writer at 64M (L50-71)
- Worth pursuing now; not demonstrated for repository edits until free-decode and referee metrics move.
- Numerical caution: 0.85^800 and 0.90^800 are both effectively zero under independent errors, so per-code
  accuracy is a diagnostic; the product metric is chunk acceptance, syntactic validity and end-to-end patch
  success after verification. Errors in a hierarchical code model are not independent.

## Q2 decode regime before training regime (L75-126)
- Zero-training sweep: code temperature 0, 0.2, 0.4, 0.6 (0.8); candidates K = 1, 4, 8, 16; selection random /
  MBR-consensus / development referee; generation order; chunking (full edit against AST-aligned chunks).
- Metrics to report separately: code top-1 and NLL; codec round trip and parse rate; valid AST/edit application
  rate; visible-test pass and regression; hidden referee pass@1, oracle pass@K and SELECTED success; candidate
  diversity; latency and number of model evaluations. Never select on the hidden tests that are then reported.
- "A Tale of Two Temperatures" (arXiv:2604.09921) [P]: token temperature changes which token is sampled at a
  position; position temperature changes the ORDER in which uncertain positions are committed; token temperature
  alone may not restore diversity when confidence-based ordering suppresses branching positions; tempered
  position selection improves pass@K and compute-normalised pass@NFE on LLaDA-8B and Dream-7B.
- CoDR (arXiv:2610.08833, training-free confidence-drift remasking); "Remask, Don't Replace" (arXiv:2604.18738);
  "Don't Settle Too Early: Self-Reflective Remasking" (arXiv:2509.23653, ICLR 2026).

## Q3 exposure-bias fix order (L130-153)
- Order: NCM-style corrupted-conditioning SFT (targets clean; sweep the rates; include random same-level
  replacements AND observed real errors) -> RFT on successful rollouts (conservative mixture with gold) ->
  on-policy multi-turn RL (SCoRe-style self-correction; DiffuCoder's coupled-GRPO only for a true masked
  diffusion model: it pairs complementary masks to cut the variance of code-position log-probability estimates).
- Vanilla scheduled sampling: Huszar showed its objective is improper; a control only.
- SWE-Gym precedent: 491 successful trajectories used for rejection-sampling fine-tuning.

## Q4 one-writer law (L165-180)
- Two definitions: strict sole-author law (no AR-generated content enters production; AR is a lab control or an
  offline teacher) against a single-final-decoder law (AR may draft; every final code is re-authored by NCM).
  The document of 2026-12-01 chooses the STRICT law; SpecRef-style hybrids stay a research arm.
  (Superseded later by the owner: "hybrid agent with NCM head and looping and diffusion head; diffusion writing
  or autoregressive writing we will figure out later." The page presents both as the open choice.)
- One-writer test-time compute: several NCM candidates + MBR or deterministic verifier.

## Q5 widening the task fence (L188-223)
- SWE-Gym: 2,438 real Python issue tasks over 11 repositories; R2E-Gym: 8.1k+ procedurally curated problems over
  13 repositories (SWE-GEN builds executable tasks from commits).
- At a 13% gold-ok yield: 200k accepted episodes needs about 1.54M raw candidates; 300k needs 2.31M.
- Tiers: keep the clean single-hunk tier as control; Tier 2 multi-hunk in one file; Tier 3 several files in one
  module with chunked patch plans; Tier 4 issue-level PRs, merge episodes, commit-derived tasks.
- Widening does NOT automatically need a larger codec window: a larger task = several AST-aligned chunks with a
  shared plan. Enlarge the window only if per-chunk fit demands it.

## Q6 ternary / 2-bit body (L232-254)
- No directly matched published experiment. TWLA (ICML 2026): W1.58A4 post-training quantisation with
  activation-aware reconstruction; it does not answer representation preservation for a downstream head.
- Experiment: keep head and codec in FP16; cache the same body activations under FP16 and quantised weights;
  compare layerwise MSE/cosine, pooled-condition cosine and norm drift, downstream code NLL/top-1 with the SAME
  frozen head, free-decode parse rate, referee pass@K. Start with 8-bit and 4-bit weight-only.

## Q7 oracle-latent diagnostic and AR control (L262-296)
- The matched AR control on the SAME ordinary latents, episodes, codec and referee is the primary discriminator
  of head fault against conditioning fault; the gold-in-latent oracle is an upper-bound probe (it leaks the
  answer). Ideally the AR control predicts the same code indices through the same frozen codec.
- Reading: AR passes and NCM fails = head/writer fault; both fail on ordinary and both succeed on oracle =
  conditioning fault; both fail even with oracle = audit codec, alignment, length/control codes first.

## Next-run order and gates (L300-324)
- Order: freeze the baseline -> clarify decoding mechanics -> no-training decode sweep -> same-latent AR control
  (+ oracle) -> corrupted-conditioning SFT ablation -> RFT -> small online RL (after a reward audit) -> task-class
  scaling and body quantisation as separate experiments.
- Gates: D0 decoder sampled correctly; D1 useful test-time scaling (selected success rises without hidden-test
  selection); D2 conditioning informative (same-latent AR control); D3 recovery from own errors; D4 RFT pool
  abundant and diverse; D5 reward trustworthy; D6 task fence can expand; D7 ternary body acceptable.
