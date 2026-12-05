# The end product, from the customer backwards: possible, and by which road

Research note, Saturday 5 December 2026, 18:35 IST. Owner's question: the customer asks, waits two to
five seconds, and the whole edit arrives at once, in one block of 1,024 tokens or two or three. Go
through every known way of training and tuning and find what works. Nothing here is built. Every
number is either measured by us, quoted from a named source, or computed from those by the script
`end_product_math.py`, whose tables are copied below.

## 0. The five walls, fixed by the owner

1. NCM fundamentals stay: a frozen body for understanding, the codebook as the dictionary, a writer
   that writes codes one level at a time, a readout that spells the tokens in one pass.
2. Our compute and our measured priors stay: RTX 3060 12 GB here, 7900 XTX 24 GB in Kolkata, and the
   numbers in this repository.
3. It must run and train or fine-tune locally.
4. No full language model built from the ground up.
5. Follow the math we have, or offer better math. Never break it.

## 1. The verdict

- Possible, on the owner's own card, by arithmetic. One block in about 1.2 seconds with a 2,000-token
  context, 2.2 seconds with 4,000, 4.6 seconds with 8,000 (table E). Three blocks add about half a
  second each.
- The cost is the body reading the context, not the writer. The writer's 32 passes cost 0.1 to 0.4
  seconds because each level attends only to itself. The readout costs 17 milliseconds.
- Every other family fails the math on this hardware. Token by token with the same body: 33 seconds a
  block. LLM-scale diffusion coders: 36 to 439 seconds a block (tables F and G).
- So the fundamentals do not need replacing. They are the only family that passes.
- One block is one function: it holds just under 99 percent of library functions whole, while three
  of four real edits fit in one sixth of it. The block the customer receives can be large. The job
  the writer must get right can be small (section 7.1).
- The open risk is not speed. It is quality: whether a writer can be trained to choose the right
  codes, and whether the repair loop can finish the names. Nobody has trained this writer for code.
  Section 7 turns the second into two measurable rates.

## 2. What the customer sees, and what it forces

| The customer sees | Forces on the system |
|---|---|
| A wait of two to five seconds | Context at most about 8,000 tokens on a 3060 (table A) |
| The whole edit at once | No token-by-token writer: 33 seconds a block here (table F) |
| One block, or two or three | The 1,024-token page of the codebook stays the unit. It holds one function whole |
| Right or wrong, as a whole | An end-state check and a repair loop before reveal |
| It runs on his machine | Body 3.1 GB in bf16, writer under 1 GB, readout 0.8 GB: fits 12 GB |

## 3. The math of the wait

Priors. RTX 3060: 8 to 10 TFLOP/s reached in our own trainer (205M parameters, 11,000 tokens a
second, forward and backward). Qwen2.5-Coder-1.5B: 28 layers of 46.8M, width 1,536, 1.31B without
embeddings. A page: 1,024 tokens, 5,109 codes in 32 levels. Readout: 10 layers of width 384 and a
151,936-way output layer.

A. Body reading the context, frozen, on a 3060.

| Context | Work | At 8 TFLOP/s | At 10 TFLOP/s |
|---|---|---|---|
| 2,048 | 6.1 TFLOP | 0.76 s | 0.61 s |
| 4,096 | 13.6 TFLOP | 1.70 s | 1.36 s |
| 8,192 | 33.0 TFLOP | 4.13 s | 3.30 s |
| 16,384 | 89.1 TFLOP | 11.14 s | 8.91 s |

B. Writer, 32 passes. In the paper each level's block attends only to itself, and the levels talk
through the running reconstruction (`ncm_verified_read.md`, lines 26 to 33). So a pass carries only
that level's new codes: 5,109 positions in all, not 32 times 1,024. Work 0.9 TFLOP for an 88.6M
writer, 1.5 for 150M, 3.1 for 300M: 0.11 to 0.38 seconds, plus about 1.2 milliseconds a pass of
launch overhead (the paper's own table: an 88.6M model, 128 tokens, 12 levels, 14.35 ms on an H100
at batch one; `ncm_repo_readme.md`, lines 83 to 115).

C. Readout: one pass, 0.138 TFLOP, 17 milliseconds.

D. Repair round: the body rescores the 150 suspect positions only: 0.5 TFLOP, 62 milliseconds. The
whole page: 2.9 TFLOP, 0.36 seconds.

E. One block end to end on a 3060, at 8 TFLOP/s: body + a 150M writer + readout + two repair rounds
on suspects + 0.1 seconds of glue.

| Context | Total |
|---|---|
| 2,048 | 1.22 s |
| 4,096 | 2.16 s |
| 8,192 | 4.58 s |

F. The same body writing token by token on the same card. Published: 31.1 tokens a second at a
6,144-token context (llama.cpp, 4-bit; Hardware Corner figures quoted by Ajit Singh). One block: 33
seconds. Three: 99.

G. LLM-scale diffusion coders moved to a 3060 by the dense bf16 ratio H100 to 3060, about 39.

| Model | Rate on a 3060 | One block |
|---|---|---|
| Dream-Base-7B with discrete diffusion forcing, D2F (91 tok/s on GSM8K-CoT) | 2.3 tok/s | 439 s |
| Mercury Coder Mini (1,109 tok/s on H100, vendor) | 28 tok/s | 36 s |
| BD3-LM block diffusion (142 tok/s reported with parallel decoding) | 3.6 tok/s | 281 s |

The independent efficiency study (arXiv 2510.18480) agrees in shape: token-by-token models win on
throughput once batches grow, and diffusion speed-ups live at batch size one.

What this arithmetic assumes, and the first thing to measure: that the body reaches 8 TFLOP/s in
inference on this card. Two minutes of graphics-card time, in the next stop-and-resume window.

What one block holds. Measured today on the 39 repositories cached for SWE-rebench (28,462 Python
files in their trees, 114,012 functions, counted in the project's own tokenizer; script
`function_scale.py`; the trainer ran at 10,254 to 10,989 tokens a second throughout).

| | median | p75 | p90 | p95 | p99 |
|---|---|---|---|---|---|
| library function, tokens | 46 | 124 | 289 | 462 | 1,036 |
| test function, tokens | 98 | 177 | 307 | 446 | 916 |
| whole file, tokens | 689 | | about 5,000 | | |

- One page of 1,024 tokens holds just under 99 percent of library functions whole (95.8 percent at
  512 or less, 98.1 at 768). One block is one function, with room around it.
- A function is 48 percent operators and brackets, 32 percent names, 7 percent keywords, and has a
  median of 9 distinct names (24 at the ninetieth percentile).
- What the teacher actually wrote per edit on the v1 codebook (9,281 edits on 9 tasks): median 49
  tokens, three quarters under 80, nine tenths under 171, 6 percent function-sized. The text it had
  to match: median 63, nine tenths under 334.
- So three of four real edits fit inside one sixth of one block. The block is what the customer
  receives. What the writer must get right is much smaller. Section 7 uses this.

## 4. The design space, enumerated, and what the math removes

| Dimension | Options considered | Kept, and why |
|---|---|---|
| Writer passes | 32, 16, 8 | 32. Cost sits in the 5,109 codes, not in the passes (B) |
| Writer size | 88.6M, 150M, 300M | All fit. 150M as the first choice; size is a quality question |
| Writer attention | block-diagonal per level, block-causal | Block-diagonal: the paper's better result (15.41 against 19.63 Gen-PPL) and cheaper |
| Context length | 2k, 4k, 8k, 16k | Up to 8k on a 3060, 16k on the XTX. Which pages go in is engineering |
| Body | frozen 1.5B, frozen 3B, looped top layers | 1.5B here; 3B on the XTX; the loop is an experiment (P3) |
| Output unit | 1,024-token page, 256-token block | The page: the codebook is trained for it |
| Supervision | CE on codes, rebuild, verified edits, RL | The ladder in section 6 |
| Tunable parts | writer and readout, plus LoRA on the body, plus full top layers | Writer and readout first; body frozen (Dory-swap rule) |
| Optimizer | AdamW, Muon on hidden matrices, others | AdamW as the line; Muon as a cheap A/B |
| Schedule | cosine, WSD, one over square root | WSD for endless runs; cosine for a short fine-tune |
| Repair loop | 0, 1, 2 rounds | Two rounds on suspects: 0.12 seconds |
| Reveal | all at once, coarse to fine | All at once is the target. Coarse to fine is free with levels |

Removed by the math, with the wall that removes it:

- Token-by-token writer, any size: 33 seconds a block (F). Fails the customer target.
- Diffusion coders at 7B and up (DiffuCoder, Dream-Coder, LLaDA): 280 to 440 seconds a block (G),
  and a 7B model does not train at useful speed on a 12 GB card. Fails walls 2 and 3.
- Mercury Coder: 36 seconds a block even if it ran here, and it is a closed service. Fails wall 3.
- DiffusionGemma as the body: 18 GB at 4-bit, training not local. Reference only.
- Block diffusion as a different fundamental: not needed, since the level-wise writer already
  emits a page in 32 cheap passes and the readout emits all tokens in one.
- A body trained from the ground up: wall 4, and 5.5 trillion tokens of code is what Qwen2.5-Coder
  took (arXiv 2409.12186).

## 5. What survives: three packages

P1. Monday's dictionary and a 150M writer, on the 3060.
Latency 1.2 to 2.2 seconds a block at 2k to 4k context; 4.6 at 8k. Training: about 2.3 seconds an
example at 4k context, so 50,000 examples are about 32 hours; at 2k context 19 hours (H). Fits 12 GB.

P2. Kolkata's arm, on the XTX: the 3B body of the same family, a 300M writer, the body's top four
layers trainable. Twice the body work, about twice the training time, a card with about twice the
reach: wall-clock near P1. It is also the scale rung of the attribution protocol.

P3. The looped body, after P1: the body's top four layers reused twice more. About 3 TFLOP and 0.4
seconds more at 4k. Gain unknown. An A/B, not a bet.

## 6. Training and tuning: the recipes, with their priors

The paper's own writer recipe, as our prior: all levels in one forward pass, teacher forced, cross
entropy over codes with equal weight per code; AdamW (0.9, 0.95), weight decay 0.1, clip 1.0, peak
3e-4 down to a floor of 3e-5, 500 warm-up steps. Its small generator is 88.6M, trained 10,000 steps
at batch 1,024 (`ncm_verified_read.md`; `ncm_2610.14162v1.txt`, lines 1816 and 1817).

6.1 The ladder of supervision, cheapest first.

1. Rebuild from corruption. The page in the context is a damaged version; the target is the clean
   page's codes. Needs no dataset beyond files. This is the owner's ruler: a window that was mostly
   right must come out all right.
2. Infill: the function body from its signature and docstring.
3. Verified edits. Sample several candidates per task on SWE-rebench, keep those that pass the
   tests, fine-tune on the keepers. Prior: SWE-smith built 5,016 verified trajectories and lifted
   Qwen2.5-Coder-32B to 40.2 percent on SWE-bench Verified, a 33.4 percent relative gain over the
   base model, in one attempt. Their trajectories came from a stronger model, Claude 3.7 Sonnet,
   kept when the tests passed. Their scaling line rises from 14.3 to 27.8 to 33.4 to 40.2 percent
   resolved as the number of trajectories grows from 100 to about 5,000 (the paper does not state
   which count gives which value).
4. Reinforcement learning with the tests as the reward.

6.2 Why RL fits this writer naturally. The writer is autoregressive over levels and parallel inside
a level, so a page's log-probability is an exact product over levels. Standard GRPO applies. Masked
diffusion models cannot do that and needed an estimator (d1 and diffu-GRPO, arXiv 2504.12216: the
RL stage beat SFT alone in 12 of 12 settings, and SFT then RL beat RL alone in 11 of 12).

RL variants, with priors:

- Plain GRPO on pass or fail.
- RLEP, replay of verified samples (arXiv 2507.07451): AIME 2024 38.2 to 39.9, AIME 2025 19.8 to
  22.3, AMC 2023 77.0 to 82.2 on a 7B model, and the baseline's best reached by step 135 against 380.
- The stabilisers recorded in our notes for long agent runs (DeepSWE): clip higher, no KL term, no
  reward standardisation, leave-one-out advantage, mask truncated trajectories, no entropy loss.
- Absolute Zero self-play (arXiv 2505.03335): the dataset-free cousin of the owner's engine idea.

What RL costs here. A sample costs 0.2 to 0.5 seconds of writer and readout, with the context read
once per group. The tests dominate: 5 to 60 seconds a run in Docker, so 240 to 5,800 samples an hour
with 4 to 8 runners, 30 to 700 prompts an hour at 8 samples each. The owner's standing rule applies:
measure the verification cost per 1,000 episodes before choosing the source.

6.3 Parts to tune.

- Writer and readout only. The default. The body stays frozen.
- LoRA on the body's top layers if the body must adapt. Prior (Biderman et al., arXiv 2405.09673):
  LoRA learns less and forgets less; at rank 16 to 256 it never closed the gap to full tuning when
  learning code from scratch, and higher ranks closed most of it on instruction tuning. Use rank 64
  or more, top layers only.
- Full tuning of the top four layers, on the XTX, as the comparison arm.

6.4 Optimizer.

- AdamW: the line to beat. The paper's and our codec's recipe.
- Muon on the writer's hidden matrices, AdamW for embeddings, output heads and norms. Priors: a
  compute-matched small-model study reached AdamW's 500M-token loss with 48 percent fewer tokens and
  47 percent less wall-clock, with the gap shrinking as the model grows (0.53 nats at 100M tokens,
  0.19 at 500M); the gain sat in the attention matrices, the MLP wanted a step four times smaller
  (1e-2 against 4e-2), step time rose 1 percent, and there is a cliff at 8e-2. Moonshot's Moonlight
  found about twice the compute efficiency at scale once weight decay and the update size were set.
  No study we found covers Muon on fine-tuning. A bet with a cheap test: a 150M writer sits at the
  small end, where the measured gap was largest.
- Lion and Sophia: small-scale claims only. Not first in line.

6.5 Schedule and learning rate.

- Cosine with a 3 percent warm-up for a one or two day fine-tune. Commits the budget up front.
- WSD, warm-up, stable, decay on demand (MiniCPM, Hu et al. 2024; used for Llama-3.1's long-context
  model). Train at a flat rate, decay a copy when a version is needed. This is the schedule that
  fits an endless run and a Monday snapshot. Costs a little final loss if the decay starts early.
- Rates by part, as priors: new writer and readout layers 1e-4 to 3e-4 (the paper and our codec: 3e-4
  peak, 500 warm-up); LoRA on the body 1e-4 to 2e-4; full tuning of top layers 1e-5 to 2e-5; Muon 4e-2
  on attention and 1e-2 on MLP matrices.
- bf16 with 32-bit master weights, as the repository already does.

6.6 Order of the cheap experiments, each against its control at equal wall-clock.

1. Rebuild from corruption, AdamW, cosine. The line.
2. The same with Muon. Keep it only if the held-out code accuracy is higher at the same hours.
3. The same with WSD instead of cosine. Keep it if the decayed copy matches the cosine run.
4. Add verified edits (rejection sampling). Compare with the control arm A1 of the attribution
   protocol: same head, same data, no code layer.
5. Add RL with replayed verified samples. Compare with more SFT at the same hours.
6. Only then: LoRA on the body, then the looped body, then the 3B arm.

## 7. Better math: the end state of a page as two rates

A page of 1,024 tokens holds about 624 names (measured: names are 60.9 of every 100 tokens). Let k be
the names the writer and readout get wrong, rho the share of those the repair loop puts right, and f
the share of right names the loop breaks. Then a page comes out whole with probability
exp(-k(1 - rho)) times (1 - f) to the power (624 - k). Computed:

| Wrong names k | Fix rate rho | False-fix f | Pages right |
|---|---|---|---|
| 150 (today's readout alone) | 0.99 | 0.0002 | 20% |
| 150 | 0.995 | 0.0001 | 45% |
| 20 | 0.99 | 0.0002 | 73% |
| 20 | 0.995 | 0.0001 | 85% |
| 5 | 0.99 | 0.0002 | 84% |
| 5 | 0.995 | 0.0001 | 92% |
| 2.5 (the dictionary's ceiling) | 0.99 | 0.0002 | 86% |
| 2.5 | 0.995 | 0.0001 | 93% |

Three consequences.

1. Repair cannot rescue a page from 150 wrong names. The writer must bring wrong names down to
   single digits first. Writer quality is the crux, not speed.
2. The false-fix rate must be about one in five thousand. The loop edits only positions that the
   readout doubts and the body disagrees with.
3. Names in code recur inside a file, so a body that has read the file should be able to supply them.
   That is a hypothesis with a measurement: let the body rescore today's readout pages and count.

7.1 Shrink what must be written. The customer receives the block. The writer need only author the
changed span, with the rest of the page given from the file as it stands (the encoder reads that
page first: about 40 milliseconds). The levels are block-diagonal, so a span's codes can be written
with the page's other codes as input. Same arithmetic, with no repair at all:

| What the writer authors | Names in it | Wrong at the dictionary's ceiling | Right unaided | Right at today's readout error |
|---|---|---|---|---|
| the median edit, 49 tokens | 30 | 0.12 | 88.7% | 0.06% |
| a nine-in-ten edit, 171 tokens | 104 | 0.42 | 65.9% | 0.00% |
| the whole page, 1,024 tokens | 624 | 2.50 | 8.2% | 0.00% |

Authoring the span instead of the page moves the chance of a clean result from 8 percent to 89
percent before any repair, at the dictionary's ceiling, and cuts the writer's work in proportion.
It is the first design question for the writer, and it stays inside the fundamentals: the codebook,
the levels and the readout are untouched.

7.2 A short list of names. A function has a median of 9 distinct names, and nine of ten wrong tokens
are names. So the hard part of a span is a choice among a few dozen names. A proposal, unmeasured:
before the levels, one pass of the body picks which names of the context the new span will use, and
the readout and the repair choose among those. Whether most names of an edit already occur in the
context is also unmeasured; it can be counted on the same pages. If both hold, the fix rate rises and
the false-fix rate falls in the table above. It adds an input to the writer and breaks no math.

## 8. Gates, in order, each with a number

G0. Repair yield, processor only, about an hour. On today's readout pages: fix rate and false-fix
rate of the body's rescoring. Go on if the first round fixes half or more with a false-fix rate of a
thousandth or less. Otherwise the "names through the body's output layer" design becomes mandatory.

G1. Ceiling test after the dictionary is frozen, about an hour of card: 100 reference solutions
through dictionary, readout and repair. End-state exact count.

G2. Writer on rebuild from corruption, one to two days of card, in two arms: the changed span with
the rest of the page given, and the whole page. Per-level code accuracy, and end-state exact on
held-out corruptions. Go on at half or more.

G3. Writer on verified edits: pass at one on the SWE-rebench split, against body alone and against
the head without codes.

G4. RL against more SFT at equal hours.

G5. Muon against AdamW at equal hours, on G2.

Before all: the body's real prefill time on this card at 2k, 4k and 8k, and the verification cost
per 1,000 episodes.

## 9. What would break this plan

- A writer that cannot learn 1,024-token code pages at this scale. The v1 head solved 0 of 9 tasks
  on the 48-token codebook. Nobody has trained this writer for code.
- A dictionary whose ceiling on names is lower than the 99.75 percent the method shows elsewhere.
- A false-fix rate above one in five thousand.
- Test runs too slow for RL to get enough prompts a day.
- One graphics card shared by the dictionary and the writer.

## 10. Sources

- Our files: `ncm_verified_read.md` (writer objective, block-diagonal levels, recipe);
  `ncm_repo_readme.md` lines 83 to 115 (speed table, H100); `ncm_level3_citing_and_degradation.md`
  (7 to 8.5 times a same-size token-by-token model at batch one, at most equal at batch 128);
  progress tracker sections 18 and 19 (wrong tokens per page, names, the ceiling from v1);
  `CEILING_AND_LEVERS.md`; `NCM_ATTRIBUTION_PROTOCOL.md`.
- Diffusion speed: "Diffusion LLMs can do faster-than-AR inference via discrete diffusion forcing",
  arXiv 2508.09192 (Dream-Base-7B at 9.5 tok/s plain, 91.2 with D2F on GSM8K-CoT); arXiv 2510.18480,
  "How efficient are diffusion language models"; Mercury Coder launch figures (vendor); "Block
  Diffusion: interpolating between autoregressive and diffusion language models", arXiv 2503.09573.
- Token-by-token on this card: Ajit Singh, "Local LLM speed: RTX 3060, Qwen2 and Llama benchmark
  results" (singhajit.com/llm-inference-speed-comparison), quoting Hardware Corner: llama.cpp, CUDA
  12.8, Q4_K_XL, 16K context. Qwen2.5-1.5B: 39.7 tok/s at a one-token input, 31.1 at 6,144, 22.8 at
  14,336.
- Qwen2.5-Coder: arXiv 2409.12186, 5.5 trillion tokens.
- Optimizer: compute-matched Muon against AdamW study (KookiesNKareem/optim-study); Moonshot,
  "Muon is scalable for LLM training".
- RL: RLEP, arXiv 2507.07451; d1 and diffu-GRPO, arXiv 2504.12216; DeepSWE and SkyRL-Agent notes in
  `ncm_level4_agentic_code.md`; Absolute Zero, arXiv 2505.03335.
- Data: SWE-smith, arXiv 2504.21798 (NeurIPS 2025): 50,000 task instances from 128 repositories;
  5,016 trajectories from Claude 3.7 Sonnet; Qwen2.5-Coder-32B fine-tuned to 40.2 percent on
  SWE-bench Verified, a 33.4 percent relative gain.
- Tuning: Biderman et al., "LoRA learns less and forgets less", arXiv 2405.09673; MiniCPM, Hu et al.
  2024, the WSD schedule.
