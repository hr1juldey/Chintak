# 05y. docs/research/NCM_SCALE_AND_LADDER.md (292 ln, 2026-12-04 evening), first-hand

- Function scale (L11-36), measured on 400,068 Python functions on this disk (GPT-2 tokens): median 149
  tokens; non-test (n = 289,793) median 141, mean 319; p75 / p90 / p95 / p99 336 / 736 / 1,163 / 2,619;
  whole file median about 2,094, p90 14,899. Composition: operator/bracket 47.8%, name 32.6%, keyword
  7.9%, number 3.9%, indent 3.7%, string 3.1%, comment 1.1%; 10 distinct identifiers at the median, 25
  at p90. Teacher turns: new text median 49, mean 85, p90 171, p95 319; one 48-token window 50%, two
  31%, 5 or more 9%; function-sized 6%.
- Block coverage of non-test functions (L127-139): 512 tokens 83.9%; 768: 90.6%; 896: 92.5%; 1,024:
  93.9%; 1,280: 95.8%; 2,048: 98.3%. Owner's rule (2026-12-04): pick the size that covers 90 or 95%;
  whatever does not fit gets a fix mechanism.
- Whole-block exactness compounds (L62-68, L143-146): at p = 0.9975 a token, a 49-token text is 88.5%,
  a 141-token 70.3%, a 512-token 27.8%; 7.7% of 1,024-token blocks. At p = 0.9999: 99.5 / 98.6 / 95.0%;
  90.3% of blocks. "Function-level writing through a codebook needs about 99.99% per-token exactness,
  or a final token-level pass."
- What the levels carry, measured on codec v1 (L54-60): 200 real edit texts rebuilt after k levels:
  characters right 6% (1 level), 23% (3), 43% (5), 71% (8), 99% (9); texts exact 0 until the last
  level, then 144 of 200. "The coarse levels are a blurred copy (punctuation, then scattered key words),
  not a readable plan."
- Do coarse codes carry code concepts? (L179-209, measured 2026-12-04, 2,000,000 real windows): one
  level-1 code slot removes 22.1% of the uncertainty of "function def", 21.0% of "for loop", 32.2% of
  "import", 18.6% of "call", 14.7% of "assignment"; shuffled control 0.1 to 0.8%. The purest codes are
  near-pure (function def code 519: 100.0% of 1,062; import 1491: 99.8%; call 63: 100.0%).
  3,135 of 4,096 level-1 codes alive. "Coarse codes carry syntax categories without being taught."
- Level schedule, the paper's Figure 10 read from the rendered page (L211-223): TinyStories, 128
  tokens, 12 levels, final perplexity: exponential (doubling) 57.7; quadratic 59.6; cosine 77.8; linear
  89.4 (the paper prints 88.4); logarithmic 169.2; square-root 196.7. "Schedules that put few codes
  early and many late win; the opposite loses." Figure 9 (straight line, 1 to 128): K = 4: 322;
  K = 8: 149; K = 16: 101; K = 32: 80. The owner's proposal of 2026-12-04 evening: subdivide by powers
  of two (1, 2, 4, ..., 1,024 = 11 levels, 2,047 codes) = the exponential schedule.
- Cost of each schedule (L225-244): per code a nearest-code search of 3.15 MFLOP; per token a decoder
  block plus the 50,304-word output layer = 42 MFLOP. Codes a block: doubling (11 levels) 2,047;
  geometric x1.25 (32 levels) 5,109; quadratic 11,440; straight line 16,400. Paper budgets: the
  1,024-token codebook 61.7B tokens (99.99% exact), the 48-token XSum codebook 23.6B (99.79%).
- Measured speed of the v2 shape (L246-279; `bench_codec_v2.py`): D (32 levels x1.25): fp32 12,720
  tokens/s, 8.89 GB; fp32 + tensor cores 20,516; bf16 math 27,786 tokens/s, 7.85 GB, 133 W. B (12
  levels x1.88): bf16 42,900 tokens/s, 7.09 GB. The step is not GEMM-bound (648 copies, 317 elementwise
  calls in one D step). Did not help: batch 32 with a chunked loss, Liger fused loss (+4% at batch 16
  but 3.71 GB), torch.compile (graph break on a random draw). Early parity fp32 against bf16 at 150
  steps: 4.7056 against 4.7771 CE. "D costs 1.54x B in bf16, not 1.19x."
- Does more training buy accuracy? (L281-292) v1 saw 73.7M tokens; window exact 86.80% at 7.7M, best
  90.55% at 46.1M, 90.35% at 73.7M: flat after about 15M. No token-budget curve for the tokenizer is
  published; "the 1,024 curve will first be measured by v2". 1B tokens = 10.0 h at 27,786 tokens/s;
  the paper's 61.7B budget = 26 days non-stop. v1's effective batch was 64 windows against the paper's
  4,096, so v2 needs accumulation.
- The ladder against the literature (L83-107): Reasoning Gym, LiveCodeBench, CodeContests; StepCoder
  (RL from compiler feedback, MBPP 67.0 against PPO 65.0); Absolute Zero (3B 51.2 -> 54.9; 7B 56.6 ->
  61.6; 3B plateaus after about 200 steps); BigO(Bench); R2E-Gym 32B 34.4% pass@1 on SWE-bench
  Verified; SWE-smith 32B 14.3 -> 40.2. Where it is weaker: every result is 3B and up with full-model
  RL; RL needs a policy that sometimes passes (ours solved 0 of 9); a head that bypasses the body's
  output layer starts below it (Dead Weights 2604.08335: 16.8M head on Mistral-7B 60.5 against 66.0);
  "NCM on code is a bet".
- Outside test (L70-81): a video reproduction on one DGX Spark, 20,000 Sudoku puzzles: NCM 58.1% solved
  at 58.7 ms; AR with KV cache 9.5% at 23.5 ms; masked diffusion 49.7% (16 steps), 60.7% (128 steps,
  465 ms). No code result exists for NCM: a 27M NCM loses to a same-size AR model on prefix-conditioned
  exact match, 51.0 against 57.6.
- Turbo-dLLM, arXiv 2609.19242 (L153-177; two NCM authors): block diffusion, autoregressive across
  blocks and parallel inside; Fast-dLLM v2 converts an AR checkpoint with the same vocabulary, no
  codebook; DFlash2: a draft model trained from frozen verifier features, served as a speculative
  decoder. What transfers: overflow = chain blocks left to right; training from cached frozen-body
  features; "a parallel writer can be used as a draft with the body's own output layer verifying, so
  correctness is not lost".
- Released checkpoints (L148-151): HF `hazyresearch/ncm-checkpoints`, MIT; the 1,024-token / 32-level
  tokenizer is NOT released. "No ready-made function-scale codebook exists; it would have to be trained."

## For the architecture page
- The schedule fact: few codes early and many late wins (exponential best); our 32-level x1.25 geometric
  ladder sits between doubling and quadratic; the page should present the pyramid as "blurred copy ->
  sharp page", not as "plan -> detail".
- The span fact: 93.9% of non-test functions fit one 1,024-token page; three of four real edits fit a
  sixth of it. So the writer authors a SPAN inside a page whose other codes are given.
- The draft-and-verify pattern (parallel writer as draft, the body's own output layer verifying) is a
  published, licence-clean way to keep exactness.
