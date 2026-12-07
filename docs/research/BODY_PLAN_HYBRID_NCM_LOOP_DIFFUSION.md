# The body plan: hybrid agent, NCM head, looping, diffusion head

Written Monday 7 December 2026, 11:50 IST, on the owner's word: "think about what happens after
the codebook". Plan of record (owner, 7 December, in HYBRIDAGENT_VS_NCM.md section 9): "It will
be a hybrid agent with NCM head and looping and diffusion head, diffusion writing or autoregressive
writing that we will figure out later." Nothing below has been trained. Every number is measured
and named, or computed in NEXT_ARCHITECTURE_DIMENSIONS.txt.

## 1. Three papers, three parts of one model

| paper | what it proved | what we take | what we refuse |
|---|---|---|---|
| NCM, Kumbong et al., arXiv 2610.14162 | A frozen multiscale codebook plus a generator that writes one level at a time, all units of a level in parallel; 4 to 11 times fewer forward passes than diffusion at equal quality; generator 25M to 120M | the codebook (ours, 48 levels); loop i = level i; block-diagonal attention inside a level; conditioning corruption; soft decisions on given levels; prefix K/V computed once | its separate generator: our writer is the body itself. Nobody has published NCM on code |
| HybridAgent, Zou et al., arXiv 2610.18861 | A stock pretrained body hosts a latent pathway after post-training alone: format first, then frozen body with a small bridge, then joint; exact tokens leave only through the body's own head; gains come at the RL stage | body is the writer; the bridge is the codebook's own projection (384 to 1,536); the graft order; names and tool text in text mode, structure in latents | its continuous one-vector latent, one body forward a step, no codebook, no levels, no code result |
| FLUNG, Black Forest Labs, arXiv 2612.06003 | A language flow model trained from scratch: a bidirectional transformer with time conditioning gives a softmax over the vocabulary at every noise level; written in blocks of 128 left to right over a K/V cache; 256 passes a block distilled to 32 | the diffusion head is the same stack with time-conditioned unit tokens; blocks over a clean prefix; cross-entropy at every noise level, t uniform, loss scaled by 1/t; early stop after unchanged steps | the model itself (16.8 GB, non-commercial licence, 1T tokens from scratch) |

The owner's four parts, in one sentence each:
- NCM head: the body writes codes, one level a pass, every unit of the level at once.
- Looping: the 48 passes ARE the loop. Each pass starts from the pooled reconstruction of the
  codes so far (codes, never hidden states), with the context's K/V computed once and reused.
  This is MoLT's embedding restart and loop forcing (arXiv 2611.34923), not Dory's recurrence
  that feeds a loop's output back as its input and dilutes it.
- Diffusion head: the same body, the same bridge, different unit tokens (noise and time instead
  of a level), the span as the canvas. A research arm after the level loop works.
- Hybrid agent: exact text (names, tool arguments, the answer) leaves through the body's own
  output layer; the latents carry structure.

## 2. What is trained after the codebook, in order (the 3060 unless named)

| stage | trained | data | time | passes when | papers behind it |
|---|---|---|---|---|---|
| 1 data | nothing; every episode gets a canvas and tests a reference solution passes | our pools, SWE-rebench V2, KodCode-style short functions first | days of fetching | every episode used from here on has tests | KodCode, rStar-Coder, X-Coder: all judge by running tests; G1v verifier integrity |
| 2 freeze and reproduce | nothing; body, codebook, readout frozen | 256 held-out pages a language | 1 h | a reference edit spliced into its file passes its tests through the exact pipeline | the retention gate's lesson (53% round trip in v1) |
| 3 repair loop's two rates | nothing new; measures the loop | 768 held-out pages | 0.3 h | fix rate 0.5 or more, false-fix 0.001 or less, gated by the dictionary's doubt | SpecRef's refinement tension (do not re-touch correct tokens); SCoRe (SFT on self-correction amplifies the no-correction bias, so the loop is not SFT'd) |
| 4 the plan | tool head 6,148 and one pointer matrix 2.36M on cached body states | 9,323 teacher turns | hours | tool right 84 of 100, file right 83 of 100 (the v1 bar) | v1 plan heads, measured 4 December |
| 5 the writer, new weights only | bridge 0.59M, level tags 0.07M, tied code head 0.86M, bias and temperature: 3.23M | 20,000 pages x 4 spans, teacher forced, all 48 levels in one pass with the block-diagonal mask | 13 h | A_writer reaches half of A1 or more (codes read out, given the page) | NCM's generator training; MoLT loop forcing; HybridAgent's frozen-body-with-bridge stage |
| 6 the controls | a from-scratch 768 writer (101.6M) and a copy of the body's top 4 layers | the same | 0.9 h and 1.8 h | stage 5 writes held-out spans better than both at equal wall-clock | Dead Weights; Plato's Key (transfer lives at a quarter to two-fifths of the depth) |
| 7 the writer with LoRA | + 31.7M on the top 12 layers | the same | 13 h | better than stage 5 at free decode; kept only if it is | HybridAgent's joint stage |
| 8 imperfect codes | the same weights, conditioning codes swapped for random same-level codes, rate 0.25 decreasing with level (sweep 0.1, 0.25, 0.5) | the same | 13 h | free decode keeps at least half of the teacher-forced rate | NCM's corruption; our Branch A recipe (1 December); exposure-bias order: corruption, RFT, RL; plain scheduled sampling is a control only (pl004 negative) |
| 9 tests as the teacher (RFT) | the same weights on the writer's own pages that pass the tests | SWE-rebench V2, CPU runners for the tests | 1 to 2 days | the door opens in 30% of samples or more before it starts | SWE-Gym (491 successful trajectories were enough); grader canaries: no-op fails, replay passes; reward = fail-to-pass pass minus a length penalty |
| 10 rewards (RL) | the same weights; plain GRPO on the exact code probabilities | pools of thousands | 1 to 2 days on the XTX | more edits pass at the same budget, and length does not grow | our codes carry a probability, so HybridAgent's problem (no likelihood at latent positions) does not exist here; SCoRe's two-stage on-policy RL with a KL lock; UltraTerminal: RL needs a policy that succeeds sometimes (one-step GRPO canary 0 of 24) |
| 11 the body rung | Dory 4B in stream (72 layers: 16 input, 40 shared recurrent, 16 output; 2 to 4 loops); the readout's output layer retrained for its vocabulary | the same | 57 h a pass over 20,000 pages, XTX | beats stage 10 on the arena | Dory (arXiv 2611.03998: SWE-bench Verified 50.3, 59.5, 61.8 at 1, 2, 4 loops); the bridge transfers by distillation only |

Stage 5 plus its controls is the first whole-page write: about 19 GPU-hours after the codebook stops.
Stage 8 is the first honest generation (the writer sees its own wrong codes). Stage 9 is the first
edit judged by tests.

## 3. The diffusion arm (FLUNG type), where it sits

- Same stack, different unit tokens: for the span's positions, noisy tokens and a time token; the
  body conditioned on the clean prefix through its K/V cache (FLUNG's blocks of 128).
- Training laws from the dLM course and GATES.md: canvas = the span only; t uniform a sample and
  Bernoulli(t) a position; loss on masked positions scaled by 1/t; the condition is never masked;
  committed tokens never revert; remask by confidence; 5 steps the floor, 2 is broken.
- Why it is worth an arm: Stable-DiffCoder (block diffusion on an AR coder beats the AR baseline
  at equal data); Dream-Coder (Qwen2.5-Coder 7B turned diffusion, 21.4% pass@1 LiveCodeBench);
  DiffusionGemma keeps its AR head (hybrid decoding); SpecRef drafts AR and refines by diffusion
  (+25.8% absolute); D2F is block-sequential with diffusion inside the block.
- Its known sicknesses, each with a cure to copy: padding anomaly (Dream-Coder's padding penalty),
  fixed canvas (DreamOn), early tokens recovered late (block size 4), refinement tension (our ruler
  counts a changed-correct window as a failure), structure before logic (SpecRef's scaffold result).
- Order: after stage 8 passes, as an arm against the level loop on the same pages and the same
  wall-clock. The owner's rule: "diffusion writing or autoregressive writing we will figure out later".

## 4. Speed

- Measured cost of one edit, computed at 8 TFLOP/s (to be measured on the card): context read
  1.70 s at 4,096 tokens; writing a span 0.46 s (49 tokens) to 1.52 s (171); whole page 8.93 s;
  readout 17 ms; a repair pass about 0.3 s. End to end 2.5 to 3.5 s.
- The fine levels carry the cost: 16 full-resolution levels hold 16,384 of the 21,493 units a page.
  A span runs only its own units; the file's codes are given, not written.
- Levers, in order: (1) the context's K/V read once a turn and reused across levels and repair
  passes (NCM's prefix K/V once; our K/V is 29.4 MB a page against 32 KB of codes: store the codes,
  rebuild the K/V in one prefill); (2) fewer passes over the fine levels of a short span; (3) several
  candidates at the coarse levels and the tests choose ("two candidates give 96, four give 99.8");
  (4) FLUNG-style distillation of passes, later; (5) an engine: transformers in bf16 with SDPA
  first; llama.cpp or a custom engine only if measurement shows the per-level overhead dominates.
- NCM's advantage is single-stream (about 4x faster for one request, slower at 64 at once): the
  product is one developer on one machine, which is the right shape for it.

## 5. The permutations, and the default of each

1. Writer body: frozen body + 3.23M (default); + LoRA (stage 7); from-scratch 768 writer (control);
   top-4 copy (control); Dory 4B (stage 11).
2. Code head: tied bridge transpose, 0.86M (default); untied 1.45M (fallback); a head a level,
   29.17M (ablation).
3. Writing mode: level loop (default); diffusion head on the same stack (arm); AR draft refined by
   the head (arm, SpecRef).
4. Decode: greedy on authored units, soft on given (default); sampling K = 4 to 16 with the tests
   choosing (stage 9 on); MBR off the saved time.
5. Conditioning corruption: 0.25 decreasing (default); 0.1; 0.5.
6. Loops inside a level: K = 1 (default); K = 2 to 3 behind the G4 gate (quality per FLOP).
7. Repair gating: the dictionary's doubt at tau 0.3 (default; the dry run read 0.31 plain and 0.23
   at tau 0.1); the body's score of a name; a linter; the tests.
8. Optimiser: AdamW (default); Muon on the new 2D matrices only (G5, optional).

Fixed by measurement, not open: the product referee is the fail-to-pass tests; per-code accuracy is
a diagnostic; no AR head drafts in the production path (the one-writer law, 1 December); RL comes
only after the writer succeeds sometimes; the trainer changes only under the standing law.
