# 09y. docs/handoff/KOLKATA_ARCHITECTURE_BRIEF.md (140 ln, Sun 2026-12-06), first-hand. The owner's words.

## The order, verbatim (L3-20)
- "figure out all the permutations combinations needed to create the whole model. The codebook is a known
  thing. Figure out the unknowns: how the actual writer will be working, how it will be outputting
  functions, how the filler tokens will be there, what is the training regime, what is the RL training,
  what is the SFT training, which papers to consult, how the rewards will be modeled, how much time it
  will take on my computer, which is an RTX 3060, and how much time it will take on his computer. For
  actually coding we have to code, that is fixed. How much data, bandwidth, compute and update speed
  has to be there so that we end up showing something by the end of 14th or 16th December."
- "read whatever we have done on the repo and committed on the repo, and also do its own independent
  research for at least one or two days, and keep us updated."
- "we are not hand-holding their computers. Their agents are as smart as you." "What we will do is
  information curation and filtering and proven direction sharing."

## Decided or measured, not to be argued again (L22-53)
- The task: editing real repository code; the model rewrites a span; the judge is functional (tests that
  failed and now pass) plus text exactness.
- Rung 1: a frozen Qwen2.5-Coder-1.5B trunk reads the context. "The writer is a diffusion type: it writes
  the codes of a block in parallel, level by level, with weights borrowed from the body."
- The codebook: 48 levels, 4,096 codes a level, 21,493 codes a page, on its way to release v2.0.
- Measured size of the edits (114,012 Python functions from 39 repositories; 9,323 teacher turns):
  a library function 46 tokens at the median (GPT-2 tokens), 124 at p75, 289 at p90, 462 at p95, 1,036 at
  p99; a whole file 689 at the median, 4,988 at p90. What a teacher wrote in one turn: 49 at the median,
  79 at p75, 171 at p90, 319 at p95. The text replaced: 63 at the median, 155 at p75, 334 at p90.
  A function is 48% operators and brackets, 32% names, 7% keywords, 4% strings; 9 distinct identifiers at
  the median, 24 at p90.
- Known open defect (fact 6): the codebook never decodes the end-of-file token; a padded window decodes to a
  stable junk pattern: "where does my span end" cannot be left to the codes alone.
- The machines: Mumbai RTX 3060 12 GB: codebook trainer 12,086 tokens a second (median), 7.9 GB for 32
  levels; the 1.5B body needs about 2 minutes to read a long context. Kolkata Radeon 7900 XTX 24 GB, 32 GB
  memory: the same trainer at 12,800 tokens a second under ROCm. Something to show by 14th or 16th December.

## The questions Q1-Q7 (L55-124), each answer labelled measured, read or estimate
- Q1 How does the writer output a function? A block is 1,024 tokens; a function 46 at the median; the
  writer would decide 21,493 codes a page "far more than the text is worth". Options: write only the span;
  write the span level by level over a sub-sequence of the block; condition on the cumulative
  reconstruction; the body supplies the features at each position. For each: what a mis-written code costs,
  how the codebook's decoder behaves when only part of a page is rewritten (it was trained on whole pages),
  and the training data.
- Q2 Filler tokens and the end of a span: a length code; an explicit end code in the vocabulary; a span-only
  loss (written, not tested: scripts/writer_exp/train.py); masking in the body; what the masked-diffusion
  papers do about padding and length.
- Q3 The training regime, SFT: 9,323 teacher turns; the right loss (span only or whole block); number of
  passes; what to freeze; curriculum from short edits to long ones; how to use the repair loop.
- Q4 RL: algorithm and reward: coupled SFT and RL with grouped sampling (DiffuCoder's cpGRPO), one-step
  decoding plus grouped sampling (d1), block-wise generation between AR and diffusion (Block Diffusion),
  variance-reduced preference optimisation (LLaDA 1.5); memory for a 1.5B frozen body plus a writer head on
  12 GB and 24 GB. Reward mix: token exactness, the functional judge, the penalty for breaking something
  else, the cost of a turn.
- Q5 Papers to start from (identifiers from reading notes, "verify each before citing"): the NCM paper (the
  brief prints arXiv 2512.08844; the paper text in cache/papers is 2610.14162v1, read first-hand: cite that),
  DiffuCoder 2506.20639, Block Diffusion 2503.09573, LLaDA 2502.09992, d1 2504.12216, Analog Bits
  2208.04202 (self-conditioning), SMDM 2406.07524, the time-agnostic MLM view 2409.02908, DiffuLLaMA
  2410.17891 (borrowing an AR model's weights), Fast-dLLM 2505.10468.
- Q6 The permutations: every axis (what the writer writes, how the span ends, the SFT loss, the RL algorithm,
  the reward mix, the context arm), the options, the smallest experiment that tells them apart, then the
  order of those experiments.
- Q7 Cost: card-hours on the 3060 12 GB and the XTX 24 GB, separately for SFT and RL; tokens a second; data
  volume and bandwidth; how fast a trained writer's edit appears in a browser demo; the smallest honest demo
  for the date; what will not be ready, said plainly.

## Rules (L135-140)
- Every rule is written before the number it judges; a letter-fail is reported line by line, then we wait.
- Young components are judged "kept or gained", never by an absolute number on their first day.
- Nothing is run on the other's machine.

## For the architecture page: the page IS the picture of Q1 to Q7
Sections map: candidates (Q6), the writer (Q1), the end of a span (Q2), staged training SFT then RL (Q3, Q4),
papers (Q5), cost on both machines and the demo date (Q7).
