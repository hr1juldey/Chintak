# 01x. FLUNG study first-hand. Slice 4: L841-1150 (mixtures, sampler, code anatomy, G.1)

## Mixtures and sampler (L820-902)
- Mid-training mixture: code 28.4, math 34.0, web 18.6, QA 13.0, instruction 6.0. SFT mixture: code 37
  (OpenCodeInstruct 35, OpenCodeReasoning 2), math 32, chat 29.7, science 1.
- Decontamination of math and code: 13-gram overlap against GSM8K, MATH, HumanEval, MBPP.
- Table 6: 8B SFT teacher sampled with the SDE sampler, linear grid, 128 steps a 128-token block, guidance 1.5,
  temperature 0.3, top-p 0.9; distilled models 64 or 32 steps, guidance 1.
- Early stopping: a block stops once the argmax of its readout over all its positions is unchanged for 4
  consecutive steps. Ceiling 25.6 tokens a forward; measured means 4.8 and 6.5.
- SDE step: before each denoise the state is pushed back up to a noisier level,
  a = clip(1 - gamma (t - t_next), 0, 1), gamma = 5 (on the 64-step grid a = 0.9227: from t = 0.5 up to
  0.5387); then x_next = (1 - t_next) x0_hat + t_next * fresh noise; the last step decodes.

## Code anatomy, what matters for a design (L906-1115)
- Each block is a DiT block: adaLN modulation (shift, scale, gate), QK-norm, RoPE, SwiGLU with hidden width
  9,600 (8/3 x 3,584 rounded to a multiple of 64). No grouped-query attention.
- Self-conditioning: self_cond_proj on [x_t, hint], identity on the first half at init; the hint is the previous
  step's clean estimate. The released model is the distilled student (guidance 1 = one forward a step).
- Token table: raw and learned; EVERY use normalises the row and multiplies by 1.2 (Equation 9 with c): the
  model cannot buy signal-to-noise ratio by growing rows. Rows initialised uniform on the unit sphere.
- Output head: a free Linear with bias, UNTIED from the table (tie_word_embeddings false): the readout is a
  free head; nearest-vertex decoding is only the analysis device of Proposition 1.
- The model is told both where it is (t) and where it must land (t_ref) through two time embeddings.
- Prompt path: pad = (-len(prompt)) mod 128 so the reply starts on the block grid; the prompt is forwarded as
  CLEAN tokens at t = 0 into a per-layer K/V cache; each committed block is then run clean into the cache.
  Generated blocks are always 128 tokens.
- Time grid linspace(1.0, 0.01, steps + 1). Committed ids are the raw argmax of the logits; temperature and
  top-p act only on the expected clean state that continues. That state has norm at most 1.2 while the
  Gaussian noise mixed with it has norm about 59.9 in 3,584 dimensions.
- Stop: the first block whose argmax contains `<|im_end|>` (151645). (151643 is recorded as eos/pad, unused.)
- The flow-map velocity residual is computed but unreachable in the released sampler: the flow map acts
  through target-time conditioning and distilled weights.
- Not ported: the semi-AR block-causal training mask, Self-Flow teacher, EMA, losses, gradient checkpointing.

## G. What it means for us (L1119-1150)
- Walls (END_PRODUCT_PATH.md section 0): NCM fundamentals stay; our compute and measured priors stay; must run
  and train locally; no full language model from the ground up; follow our math or offer better.
- Our writer as then designed: a head on the frozen body's features; for each of 32 levels a distribution over
  4,096 codes for each of the level's units; cross-entropy at every level; one pass covering all levels; three
  context arms: span (10 to 25 percent of the page removed and marked), head64, none. 5,109 codes a page.
- G.1, rank 1, "the input gives the answer away": in the span arm a contiguous span of 102 to 256 tokens of a
  1,024-token page is removed; loss_all is spread over all 5,109 units, loss_span over the units overlapping
  the span. So 75.0 to 90.0 percent of the finest level's units lie OUTSIDE the span and their answer is in
  the context: "in FLUNG's vocabulary, loss_all puts most of its mass below the boundary".
- Alarm to instrument: recovery of the target from the INPUT ALONE at the noisiest/most-corrupted level
  (0.71 in FLUNG's failure, about 0.04 after the fix).
- H1: at equal steps a writer trained on loss_span (or a span-weighted loss) reaches higher code accuracy on
  span units and higher end-state tokens-right on span positions than the same writer on loss_all.
