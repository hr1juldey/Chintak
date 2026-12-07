# 15. NCM_ATTRIBUTION_PROTOCOL.md (121 ln, 5 Dec) and NCM_DEEP_DIVE.md (201 ln, 3 Dec), read first-hand

## ATTRIBUTION (line refs = the file)
- Owner's question after the call with Aryan (L3-5): with a frozen body, a writer and NCM in the middle, what
  measurable thing shows a gain comes from NCM and not from extra training, a bigger head, or memorised data?
- Why the writer cannot write today (L9-20, measured): the v1 writer scored 0 of 64 script tasks; no writer
  exists for codebook v2; v2 at 5 Dec 11:40: 81.4% of Python tokens right, 1.7% of pages exact. "A writer
  on top of a lossy dictionary cannot beat the dictionary."
- How the writer is trained, the plan (L22-36): freeze one codebook version; "Borrow weights, owner's
  decision: the writer starts from the body's top layers. Its output layer is a tied distance classifier
  over the codebook"; one forward pass over all levels, teacher forced, CE over codes; conditioning
  corruption mean 0.5 decreasing over levels, soft expected embeddings at coarse levels at inference; then
  its own codes fed back; then the edit task judged by fail-to-pass tests.
- The ladder (L38-48): L0 round trip of the reference solution (no writer): the ceiling any writer can
  reach; L1 code accuracy a level, teacher forced; L2 prompt to writer to readout to code, tests run.
- The arms (L50-61): A0 the body alone as shipped; A1 a head of the same size and the same training with
  NO concept layer (the control); A2 ours; A2' with an exact last level; A3 decoded level by level but code
  by code. "Attribution is A2 minus A1. A2 minus A0 is the product number, not the proof."
- Benchmarks fixed before training (L63-71): HumanEval+ and MBPP+ (EvalPlus; the original tests are thin),
  LiveCodeBench (release dates), SWE-rebench V2 split by repository, speed on the same card, pass@1 a
  billion tokens.
- Rules (L73-87): same body, data, token and decoding budget; split by repository; 13-gram contamination
  scan; three seeds with paired bootstrap; the threshold written before training (NCM helps when A2 minus
  A1 is the agreed points with the interval excluding zero, or equal quality with 1.5x fewer passes);
  under four epochs of repeats; "Loss is never the evidence."
- Where NCM should win (L89-100): structure and constraints (Sudoku 99.5 against 14.6; ROUGE-L 28.0
  against 24.4) and not local left-to-right work (translation BLEU 22.6 against 25.2). The claim is narrow:
  better on structured edits at equal budget, equal elsewhere, fewer sequential steps. "Not a better coder."

## DEEP DIVE (line refs = the file; every number there carries its arXiv id)
- Anchor corrected (L9-19): the NCM paper is arXiv 2610.14162; "low-loss degradation" lives in Meta's LCM.
- Generator recipe (L34-45): weighted CE over levels; AdamW(0.9, 0.95), wd 0.1, clip 1.0, 3e-4 to 3e-5,
  warmup 500 to 1,000; the number-one ablation is CONDITIONING CORRUPTION (mean 0.5, decreasing across
  levels). Reported failure modes (L49-53): the tokenizer swaps named entities, numerals, markup; errors
  accumulate across levels; intermediate quality is not monotonic.
- Lineage (L57-98): Base-LCM has the lowest L2 (0.177) and the worst output; discrete codes or CE through
  the decoder beat regression every time. "The seam between a frozen body and a new head is where
  instability lives: normalization, init and LR scaled per component." "Coarse units lose exact strings;
  identifiers need a raw-token side channel."
- Reproduction record (L102-111): quality reproduces on three GPU types; wall-clock does not reproduce and
  a same-shape eager AR transformer matches or beats NCM at batch 64 and above (#26); a 12 GB reproduction
  found most of the recipe's gain was the learning rate (#30); pipe/JSON round-trips at 8% (#19); a 27M
  NCM loses to a same-size AR model on prefix-conditioned exact match (51.0 against 57.6%); "coding is yet
  to test" (#17). Training code not released.
- Agentic editing (L119-153): SWE-Gym 491 pass-filtered trajectories (7B 1.8 to 10.6); integrity filters
  are mandatory (drop test-suite edits, git-history reads, empty patches, max-turn exits; cap 2 a task);
  DeepSWE RL: 8 rollouts a task, leave-one-out advantage, no KL, no entropy loss, clip-higher, reward on
  submit, 23 to 42 in about 200 steps; models modify tests on 49 to 79% of conflicted tasks: hidden
  read-only tests are the guard; Dead Weights: a fresh 16.8M head on Mistral-7B scores 60.5 against 66.0.
- Should do (L177-200): base trunk zero-shot in the harness; CE over actions tied to the trunk's
  embedding; read a middle layer and the final layer, L2-normalised; corruption; AdamW as NCM; RL only
  after SFT passes something.

## What the proposal takes
- The attribution arms become ONE model with a different filler in the unit slots (13_the_proposal.md):
  A0 body alone; A1 tokens written directly in the slots (no codebook), same LoRA, same hours; A2 codes in
  the slots; A3 the same, decoded code by code. The concept layer is then the only difference, by construction.
- Seam hygiene in the proposal: the token head has no seam (it is the body's own); the code head's seam is
  one projection read into the codebook's metric, trained, with its own learning rate.
- The raw-token side channel of the lineage is the token head used where the readout is unsure.
- L0 stays stage 1 of the ladder: freeze, then the round trip of reference solutions with tests.
