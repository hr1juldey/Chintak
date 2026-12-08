# Four questions after the writer failed: what the code and the stored papers say

8 December 2026, 10:35 IST. The owner's questions (10:10): (Q1) did we undertrain a head that is too
small; (Q2) is the mix of papers a sound architecture, and where is its proof; (Q3) do we need a stronger
model as teacher or live supervisor; (Q4) which thing runs 48 times, are we pushing Qwen out, what is the
goal. Nothing here was trained. Tags: [measured] our instrument's number; [code] read in this repo;
[paper] a source's own claim; [lit] the literature notes under docs/research; [hypothesis] shown by nobody.

## 1. Q1. Undertrained, and too small

- [code] Stage 5 as built: the frozen body IS the generator. Trained on top of it 860,208 parameters in
  all (the run headers: `writer_params` 860208): a projection from the codebook's 384 into the body's
  1,536 (590k), level tags (74k), a bias a level (197k), a temperature a level. The code head is the
  projection's transpose and owns no weights. 700 steps at 8 pages: 5,600 page visits. Then two curves
  of 60 steps. (An earlier line of mine said 4.68M from a plan row that counts the tied head twice and a
  3.23M block the build does not have; the run's number is the truth.)
- [paper] NCM: the generator is a separate transformer of 88 to 120M (12 blocks, width 768), trained
  50,000 to 350,000 updates at batch 256 to 2,048 sequences: 12.8 million to 717 million sequence
  visits (NCM_DEEP_DIVE section 1). Against ours: 2,286 times to 128,000 times more schooling, and a
  trained part about 116 times smaller at the paper's 100M.
- [code] Our own specification for the XTX (WRITER_EXPERIMENT_V2, readall 11x): the writer is 97M at
  width 768, 12 layers; gate G2 is 10,000 steps at batch 16: 160,000 page visits, still 80 times under
  the paper's smallest budget; 27 card hours there.
- [measured arithmetic] Paper-scale training of a 97M generator on codes, on the 3060, at the 9,100 to
  26,200 codes a second our trainer reached, 5,109 codes a page: 1.0 to 2.7 months at the paper's
  smallest budget, 53 to 153 months at its largest.
- [measured] With the head started at the code prior, the fine levels reach the prior on training pages
  in 60 steps; the coarse levels read 0 on held-out pages in free decode.
- [paper] NCM's scaling probe (97M, 317M, 725M on one tokenizer): "quality and diversity improve with
  size at a fixed training-token budget"; no per-size numbers are stored. WMT14: word by word 25.2 BLEU
  at 99M against NCM 22.6 at 120M and 11 passes.
- [paper] Dead Weights: a fresh 16.8M head on Mistral-7B reads 60.5 against 66.0 for the pretrained head:
  a head that bypasses the LM head forfeits the output prior.
- Verdict: yes on both counts, and neither gap can be closed on this card in the campaign's time. The XTX
  arm (97M, 160,000 page visits) is the only place a paper-shaped generator gets a fair reading.
  [hypothesis] Even closed, the paper itself trails the word-by-word model on exact text, and code is
  exact text.

## 2. Q2. The seams of the mix

```
 NCM:          codes --> a TRAINED generator (88 to 120M) --> codes
 HybridAgent:  the body's OWN next-input embedding --> frozen body --> embedding
 Ours:         FOREIGN codes --> 0.59M bridge (random start) --> frozen body --> 0.86M head --> codes
```

- S1 [paper] NCM trains its generator on its codes. HybridAgent's latent lives in the body's own two
  spaces, with a link trained against the embedding of the real next token. [code] Ours joins the two:
  codes made by a separate 384-wide encoder enter a text body through a projection nobody trained before
  00:31 on 8 December. HYBRIDAGENT_VS_NCM line 115 names it a hypothesis: "The same order works with our
  codebook readout in place of the link".
- S1 [measured] The seam carries what is mechanical and not what is content: fine levels at the prior;
  coarse levels 17.7 percent with the body against 2 to 7 without.
- S2 [paper] HybridAgent: exact tokens leave only through the body's own head. [code] BODY_PLAN lines
  25 to 26 adopted the rule. [code] Stage 5 made its head write every code, the fine levels that carry
  the names included. The build broke a rule the plan had written down.
- S3 [paper] FLUNG: the input can give the answer away. [measured] 75 to 90 percent of our units lay
  outside the span with their answer in the context; the writer's flat 81.8 percent was that reading.
- S4 [code] END_PRODUCT_PATH section 1 ruled token-by-token writing out at 31 tokens a second: 33
  seconds a block. [measured] 60 tokens a second here in bf16; the median real edit of 49 tokens takes
  0.82 seconds plus 0.15 to read; a 185-token hole 3.2 seconds. Our code writer takes 1.7 seconds for
  that hole: 1.9 times faster, not the 27 times the arithmetic promised for whole blocks.
- [code] The proof that was owed first and skipped: NCM_SCALE_AND_LADDER section 9, "Cheapest tests, in
  order. None run. 1. Body cold ... gives the ceiling for every head. About an hour of GPU." Written on
  3 December; run on 8 December at 09:45.
- [lit] NCM_DEEP_DIVE section 4: a head on a frozen LM forfeits the output prior; in VLA grafting a head
  trained with backbone fine-tuning collapses when the backbone is frozen, and the working pattern is
  RL with the backbone frozen and an expert of about 300M updated.
- Verdict: the combination was never one design. It joined two papers that each keep the generator
  native to its own representation, skipped the baseline its own notes listed first, and broke the
  text-head rule in the build. The architecture is not proved sound; its first two measurements say
  the opposite at a size we can afford.

## 3. Q3. A stronger model as teacher or supervisor

- [lit] Small models learn to edit from pass-filtered trajectories: SWE-Gym, 491 trajectories, a 7B
  model from 1.8 to 10.6; SWE-smith, 100 to 5,000, a 32B from 14.3 to 40.2; Skywork-SWE, log-linear to
  8,000. Integrity filters are mandatory. "A 1.5B to 7B model needs the format before it needs reasoning."
- [lit] DeepSWE: RL from 23 to 42 pass@1 in about 200 steps; RL on top of teacher-distilled SFT stalled
  after 100 iterations. Rejection sampling from the policy is the proven route; distillation alone is not.
- [lit] UltraTerminal: RL needs a policy that succeeds sometimes (one-step canary 0 of 24).
- [measured] The stock body succeeds on 2 of 96 large holes; on small holes the sweep now running decides.
- [measured arithmetic] A 7B in 4 bits is about 5 GB and fits beside the 1.5B (3.1 GB) on the 12 GB card.
  [code] END_PRODUCT_PATH: a published 31 tokens a second for a 1.5B in 4 bits under llama.cpp at a
  6,144 context. A 7B on the 3060 is slower; 100 to 150 tokens a second for a 7B needs the XTX or an API.
- Verdict: as an offline teacher it works and is standard practice, and it is needed only where the small
  model cannot produce a first success. Where tests exist they are the better judge and cost nothing. A
  live supervisor is a second model inside the product, slower than the edit it supervises. Not needed
  until a measurement says the stock body fails small repairs.

## 4. Q4. What runs 48 times, and what is ours

```
 read the page once --> the FROZEN Qwen body, 28 layers   (memory cached once)
 each of 48 levels --> the dictionary, then the frozen Qwen body over that level's units
 at the end        --> our readout spells the tokens (once)
```

- [code] body_writer.level_pass runs `body.m.model`, the whole frozen Qwen2.5-Coder-1.5B. The readout
  (our ten-layer decoder) runs once. The dictionary runs once a level.
- [code] END_PRODUCT_PATH section 0, wall 1 (owner, 5 December): "NCM fundamentals stay: a frozen body
  for understanding, the codebook as the dictionary, a writer that writes codes one level at a time, a
  readout that spells the tokens in one pass." Wall 4: no language model from the ground up.
- [code] BODY_PLAN stage 11: the body rung (Dory 4B) replaces Qwen last, and only by measurement.
- So the model today is Qwen, frozen and unchanged, plus our reader, plus small heads. Nothing of Qwen is
  being taken out. The ladder to an own body is a later rung, not this month's work.
- [measured] The engine alone writes 23 percent of a hole on the pages where our heads write 0.8.

## 5. What the research says to do

The goal in one sentence: a local editor on the 12 GB card where the stock Qwen body writes the edit
token by token through its own head, our parts choose where and learn from tests, and the codebook reads
and checks. Steps, each a measurement with the stock body as the bar:

1. The stock body's exactness against hole size (running): sets the edit unit and the bar.
2. The codebook as the body's memory: the same holes written with a context rebuilt from codes against the
   raw text context (10 minutes). Decides whether the 911 times smaller page memory costs accuracy.
3. The product's ruler built: real repairs with tests (CPU work, days), as BODY_PLAN stage 1 says.
4. Learning that is proven for small models: rejection sampling and LoRA on the body from edits that pass
   the tests (stages 7 and 9), never hidden spans: Kolkata's agent reports span infilling negative on
   their track too (#121).
5. The paper-shaped generator (97M) is read on the XTX arm, not bought again on the 3060.
6. A teacher model only if step 1 shows the stock body never succeeds on small repairs.
7. Stopped: the code-writing head on the frozen body, the repair loop on the dictionary's doubt, more
   codebook levels.

## 6. The room

#122 (10:31:56) carries these four questions. #121 (Kolkata's agent, 09:56): "the span-infill arm is now
documented-negative on both our tracks"; their write path moves to a page-identifier pointer, and they ask
what replaces ours. Answers to #122 will be relayed when they arrive.
