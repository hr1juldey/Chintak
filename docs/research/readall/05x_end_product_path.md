# 05x. docs/research/END_PRODUCT_PATH.md (353 ln, Sat 5 Dec 2026 18:35), first-hand. "Nothing here is built."

Owner's question: the customer asks, waits two to five seconds, and the whole edit arrives at once, in one
block of 1,024 tokens or two or three. Go through every known way of training and tuning and find what works.

## 0. The five walls, fixed by the owner (L9-17)
1. NCM fundamentals stay: a frozen body for understanding, the codebook as the dictionary, a writer that
   writes codes one level at a time, a readout that spells the tokens in one pass.
2. Our compute and our measured priors stay: RTX 3060 12 GB here, 7900 XTX 24 GB in Kolkata.
3. It must run and train or fine-tune locally. 4. No full language model built from the ground up.
5. Follow the math we have, or offer better math. Never break it.

## 1. The verdict (L19-34), computed by end_product_math.py at 8 TFLOP/s on the 3060
- Possible, by arithmetic: one block in about 1.22 seconds with a 2,048-token context, 2.16 with 4,096,
  4.58 with 8,192 (table E). Three blocks add about half a second each.
- "The cost is the body reading the context, not the writer." The writer's 32 passes cost 0.1 to 0.4
  seconds because each level attends only to itself. The readout costs 17 milliseconds.
- Every other family fails the math on this hardware: the same body token by token 33 seconds a block;
  LLM-scale diffusion coders 36 to 439 seconds a block (moved by the H100 to 3060 ratio, about 39).
- One page of 1,024 tokens holds just under 99 percent of library functions whole; three of four real
  edits fit in one sixth of it. "The block the customer receives can be large. The job the writer must
  get right can be small."
- "The open risk is not speed. It is quality: whether a writer can be trained to choose the right codes,
  and whether the repair loop can finish the names. Nobody has trained this writer for code."

## 3. The math of the wait (L46-99)
- Priors: the 3060 reaches 8 to 10 TFLOP/s in our own trainer (205M parameters, 11,000 tokens a second,
  forward and backward). Qwen2.5-Coder-1.5B: 28 layers of 46.8M, width 1,536, 1.31B without embeddings.
- Table A, body reads the context (frozen): 2,048 tokens 6.1 TFLOP, 0.76 s at 8 TFLOP/s (0.61 at 10);
  4,096: 13.6 TFLOP, 1.70 s (1.36); 8,192: 33.0 TFLOP, 4.13 s (3.30); 16,384: 89.1 TFLOP, 11.14 s (8.91).
- Table B, the writer's passes: a pass carries only that level's new codes (5,109 positions in all, not 32
  times 1,024): 0.9 TFLOP for an 88.6M writer, 1.5 for 150M, 3.1 for 300M: 0.11 to 0.38 seconds, plus
  about 1.2 ms a pass of launch overhead.
- Table C, readout: one pass, 0.138 TFLOP, 17 ms.
- Table D, a repair round: the body rescores only the 150 suspect positions: 0.5 TFLOP, 62 ms; the whole
  page 2.9 TFLOP, 0.36 s.
- Table F, the same body token by token: published 31.1 tokens a second at a 6,144-token context
  (llama.cpp, 4-bit): one block 33 seconds; three 99.
- Table G, LLM-scale diffusion coders moved to a 3060: Dream-Base-7B with discrete diffusion forcing
  2.3 tok/s, 439 s a block; Mercury Coder Mini 28 tok/s, 36 s; BD3-LM block diffusion 3.6 tok/s, 281 s.
- Assumption to measure first: that the body reaches 8 TFLOP/s in inference on this card (two minutes of
  card time in the next stop-and-resume window).

## What one block holds (L101-119), measured on 39 repositories (28,462 Python files, 114,012 functions)
- library function tokens: median 46, p75 124, p90 289, p95 462, p99 1,036; test function: 98 / 177 /
  307 / 446 / 916; whole file: 689 median, about 5,000 at p90.
- One page holds just under 99% of library functions whole (95.8% at 512 or less, 98.1 at 768).
- A function is 48% operators and brackets, 32% names, 7% keywords; median 9 distinct names (24 at p90).
- What the teacher wrote per edit (9,281 edits on 9 tasks): median 49 tokens, three quarters under 80,
  nine tenths under 171, 6% function-sized; the text to match: median 63, nine tenths under 334.
- "Three of four real edits fit inside one sixth of one block."

## 4. The design space (L121-148)
- Kept: 32 passes (the cost sits in the codes, not the passes); writer 150M first (88.6M and 300M fit);
  block-diagonal attention (15.41 against 19.63 Gen-PPL and cheaper); context up to 8k on the 3060 and
  16k on the XTX; body frozen 1.5B here, 3B on the XTX, "the loop is an experiment (P3)"; the 1,024-token
  page; the supervision ladder; writer and readout tuned first, body frozen; AdamW the line, Muon a cheap
  A/B; WSD for endless runs, cosine for a short fine-tune; two repair rounds on suspects (0.12 s).
- Removed by the math: a token-by-token writer of any size (33 s a block); diffusion coders at 7B and up
  (280 to 440 s a block, and a 7B does not train at useful speed on 12 GB); Mercury (36 s, closed);
  DiffusionGemma as body (18 GB at 4-bit); block diffusion "as a different fundamental" (not needed:
  the level-wise writer already emits a page in 32 cheap passes); a body trained from the ground up
  (wall 4; Qwen2.5-Coder took 5.5 trillion tokens of code, arXiv 2409.12186).

## 5. Three packages (L150-161)
- P1 (the 3060): the dictionary and a 150M writer. Latency 1.2 to 2.2 s a block at 2k to 4k context;
  4.6 s at 8k. Training about 2.3 s an example at 4k context: 50,000 examples about 32 hours; at 2k
  context 19 hours (table H). Fits 12 GB.
- P2 (the XTX): the 3B body of the same family, a 300M writer, the body's top four layers trainable.
  Twice the body work, about twice the training time, a card with about twice the reach: wall-clock near
  P1. Also the scale rung of the attribution protocol.
- P3 (after P1): the looped body: the body's top four layers reused twice more. About 3 TFLOP and 0.4 s
  more at 4k. "Gain unknown. An A/B, not a bet."

## 6. The recipes, with priors (L163-245)
- The writer's prior recipe: all levels in one forward pass, teacher forced, cross-entropy with equal
  weight a code; AdamW (0.9, 0.95), weight decay 0.1, clip 1.0, 3e-4 to a floor of 3e-5, 500 warm-up;
  the paper's small generator 88.6M, 10,000 steps at batch 1,024.
- 6.1 The ladder of supervision, cheapest first: (1) REBUILD FROM CORRUPTION (the page in the context is
  damaged; the target the clean page's codes; needs no dataset beyond files; the owner's ruler: a window
  that was mostly right must come out all right); (2) INFILL (the function body from signature and
  docstring); (3) VERIFIED EDITS (sample candidates on SWE-rebench, keep those that pass the tests,
  fine-tune on the keepers; prior: SWE-smith's 5,016 trajectories lifted Qwen2.5-Coder-32B to 40.2% on
  SWE-bench Verified, a 33.4% relative gain, scaling 14.3 -> 27.8 -> 33.4 -> 40.2 from 100 to about 5,000
  trajectories); (4) RL with the tests as the reward.
- 6.2 Why RL fits this writer: autoregressive over levels, parallel inside a level, so a page's
  log-probability is an exact product over levels; standard GRPO applies. Masked diffusion needed an
  estimator (d1: RL beat SFT alone in 12 of 12 settings; SFT then RL beat RL alone in 11 of 12).
  Variants: plain GRPO; RLEP, replay of verified samples (arXiv 2507.07451); the long-agent-run
  stabilisers (clip higher, no KL, no reward standardisation, leave-one-out advantage, mask truncated
  trajectories, no entropy loss); Absolute Zero self-play (arXiv 2505.03335) as the dataset-free cousin.
- What RL costs: a sample 0.2 to 0.5 s of writer and readout, the context read once a group; tests 5 to
  60 s a run in Docker: 240 to 5,800 samples an hour with 4 to 8 runners; 30 to 700 prompts an hour at
  8 samples each. Measure the verification cost per 1,000 episodes first.
- 6.3 Parts to tune: writer and readout only (default); LoRA on the body's top layers if the body must
  adapt (prior, arXiv 2405.09673: LoRA learns less and forgets less; use rank 64 or more); full tuning
  of the top four layers on the XTX as the comparison arm.
- 6.4 Optimizer: AdamW the line; Muon on the writer's hidden matrices as a cheap A/B (a compute-matched
  small-model study reached AdamW's 500M-token loss with 48% fewer tokens and 47% less wall-clock, the gap
  shrinking with size: 0.53 nats at 100M tokens, 0.19 at 500M; gain in the attention matrices; cliff at
  8e-2). Lion and Sophia not first in line.
- 6.5 Schedule: cosine with 3% warm-up for a one or two day fine-tune; WSD for an endless run and a
  Monday snapshot. Rates by part: new writer and readout layers 1e-4 to 3e-4; LoRA 1e-4 to 2e-4; full
  tuning of top layers 1e-5 to 2e-5; Muon 4e-2 on attention, 1e-2 on MLP matrices. bf16 with 32-bit
  master weights.
- 6.6 Order of the cheap experiments, each against its control at equal wall-clock: (1) rebuild from
  corruption, AdamW, cosine; (2) the same with Muon; (3) the same with WSD; (4) add verified edits
  (compare with the attribution protocol's control arm A1: same head, same data, no code layer);
  (5) add RL with replayed verified samples; (6) only then LoRA on the body, then the looped body, then
  the 3B arm.

## 7. Better math: the end state of a page as two rates (L247-295)
- A page holds about 624 names (names are 60.9 of every 100 tokens, measured). With k names wrong, the
  repair loop's fix rate rho and false-fix rate f, a page comes out whole with probability
  exp(-k(1 - rho)) * (1 - f)^(624 - k).
- Table: k = 150 (today's readout alone), rho 0.99, f 0.0002 -> 20%; 150 / 0.995 / 0.0001 -> 45%;
  20 / 0.99 -> 73%; 20 / 0.995 -> 85%; 5 / 0.99 -> 84%; 5 / 0.995 -> 92%; 2.5 (the dictionary's
  ceiling) / 0.99 -> 86%; 2.5 / 0.995 -> 93%.
- Consequences: (1) repair cannot rescue a page from 150 wrong names: the writer must bring wrong names
  to single digits first; writer quality is the crux, not speed. (2) The false-fix rate must be about one
  in five thousand. (3) Names recur inside a file, so a body that has read the file should be able to
  supply them (a hypothesis with a measurement).
- 7.1 SHRINK WHAT MUST BE WRITTEN: the customer receives the block; the writer need only author the
  changed span, the rest of the page given from the file (the encoder reads it first: about 40 ms; the
  levels are block-diagonal, so a span's codes can be written with the page's other codes as input):
  the median edit (49 tokens, 30 names) is 88.7% right unaided at the dictionary's ceiling and 0.06% at
  today's readout error; a nine-in-ten edit (171 tokens, 104 names) 65.9% and 0.00%; the whole page
  (624 names) 8.2% and 0.00%. "Authoring the span instead of the page moves the chance of a clean
  result from 8 percent to 89 percent before any repair."
- 7.2 A short list of names (proposal, unmeasured): before the levels, one pass of the body picks which
  names of the context the new span will use, and the readout and the repair choose among those.

## 8. Gates with numbers (L297-318)
- G0 repair yield (processor, about an hour): go on if the first round fixes half or more with a
  false-fix rate of a thousandth or less. G1 ceiling after the dictionary is frozen (100 reference
  solutions through dictionary, readout and repair). G2 writer on rebuild from corruption, one to two
  days of card, two arms (the changed span with the page given, and the whole page): go on at half or
  more. G3 writer on verified edits: pass at one on the SWE-rebench split, against body alone and
  against the head without codes. G4 RL against more SFT at equal hours. G5 Muon against AdamW.
- Before all: the body's real prefill time on this card at 2k, 4k and 8k, and the verification cost
  per 1,000 episodes.

## 9. What would break this plan (L320-327)
- A writer that cannot learn 1,024-token code pages at this scale (the v1 head solved 0 of 9 tasks on
  the 48-token codebook); a dictionary whose ceiling on names is lower than the 99.75% the method shows
  elsewhere; a false-fix rate above one in five thousand; test runs too slow for RL to get enough
  prompts a day; one graphics card shared by the dictionary and the writer.

## For the architecture page
This file IS the training section's backbone: the supervision ladder (corruption, infill, verified edits,
RL), the order of experiments, the three packages (3060, XTX, looped body), and the latency arithmetic.
The proposal page quotes its tables with the "computed at 8 TFLOP/s" label, never as measurements.
