# Serving the writer: where the time goes, and whether a custom engine is worth it

Written 2026-12-07 19:45 IST. All numbers computed from the proposal's cost table (3,325 MFLOP a unit
through the 28-layer body; 8 TFLOP/s effective on the 3060; the XTX taken at 2.5x until measured; the
context at 1.70 s for 4,096 tokens; the readout at 17 ms; one repair pass at 0.3 s). Nothing measured on
the writer yet: stage 5 does not exist as weights until Tuesday.

## 1. One edit, end to end (4,096-token context)

| span | units through the body | the 16 full levels carry | loop, 3060 | loop, XTX | end to end, 3060 | end to end, XTX |
|---|---|---|---|---|---|---|
| 49 tokens | 1,067 | 75.0 percent | 0.44 s | 0.18 s | 2.46 s | 1.17 s |
| 85 tokens (the mean) | 1,817 | 75.7 percent | 0.76 s | 0.30 s | 2.78 s | 1.29 s |
| 171 tokens | 3,622 | 76.0 percent | 1.51 s | 0.60 s | 3.52 s | 1.60 s |
| whole page | 21,493 | 76.2 percent | 8.93 s | 3.57 s | 10.9 s | 5.6 s |

The context read (1.70 s) and the repair pass (0.30 s) are fixed; the loop is the part that scales with the
span. Three of four real edits fit a sixth of a page, so the loop is 0.4 to 1.5 s, not 9.

## 2. The shape of the loop, pass by pass (an 85-token span)

Units a level: 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 3, 3, 4, 5, 6, 8, 10, 12, 15, 18, 23, 28, 35,
44, 55, 68, 86, then 86 for each of the 16 full levels.

- 27 of the 48 passes carry fewer than 32 units: latency-bound (about 170 kernel launches a pass through
  28 layers), a few milliseconds each, about 50 to 80 ms in all.
- The 16 full levels carry 76 percent of the work and are FLOP-bound. They are sequential by construction
  (level k reads the codes of level k-1), so no engine can run them as one pass at inference.
- Training is different: teacher forced, every level's input is known, so all 48 levels go through the body
  in ONE pass with a block-diagonal mask (units of a level see the context and their own level only). The
  per-unit cost is the same; the saving is kernel efficiency on the 27 tiny passes.

## 3. What a standard engine cannot do

- The unit passes need: inputs_embeds (recon_proj of codes, not tokens), the context's K/V reused by 48
  passes without being appended to, a 4D attention mask (all context, bidirectional inside the level), and
  RoPE positions at each unit's first token. transformers 5 does all four (proven tonight on a tiny model,
  tests/test_body_writer.py). llama.cpp and vLLM do none of the four without patches: no inputs_embeds, no
  custom masks, no cache reuse of this kind.
- So the first engine is transformers with the loop written by hand: `scripts/writer_exp/body_writer.py`
  already is that loop (context_cache, level_pass, free_codes).

## 4. What a custom engine would buy

- The FLOP-bound 76 percent does not shrink: 6 TFLOP is 6 TFLOP on any engine. A custom engine saves on
  the small passes (CUDA graphs), on memory traffic, and on Python overhead between passes: realistically
  1.3 to 1.6x over a careful transformers loop, about 0.3 to 0.5 s an edit on the 3060.
- It costs weeks. The owner's rule stands: transformers first; a custom engine only if the product works
  and the latency target is under about 1.5 s on the 3060.

## 5. The levers that are larger than the engine

1. The 16 full levels: 76 percent of the loop. Whether 8 of them keep the accuracy is an ablation on the
   frozen codebook (per-level ablation, 28.51M a head, two hours of GPU); if yes, the loop halves.
2. Span length: a 49-token span costs 2.3 times less than a 171-token one. The plan head's span pointers
   decide it; tight spans are worth more than any engine work.
3. The XTX: 2.5x on the loop and the context, measured on the codebook, to be measured on the body.
4. Speculative decode is not available in the usual form (the units are not tokens); the repair loop's
   token pass is the only autoregressive part, and it touches suspect positions only.

## 6. Order for the demo

Transformers loop on the 3060 first (2.5 to 3.5 s an edit, 4k context), then the XTX (1.2 to 1.6 s), then
the full-level ablation; a custom engine only after those three, and only if the target is below 1.5 s.
