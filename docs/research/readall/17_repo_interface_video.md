# 17. lit/ncm_verified_read.md (112), lit/ncm_repo_read.md (142), NCM_OUTSIDE_TESTS_VIDEO.md (61), read first-hand

## The generator's exact interface in the repository (next_concept.py; commit af2cf6f)
- Input a level (L80-83): area-pooled cumulative reconstruction -> `wte` Linear(384 -> n_embd) + a level
  embedding (`:741`). RoPE per level with positions reset to [0..l_k-1], the prefix at [0..P-1]. QK-norm
  on all released models. Block-diagonal mask built once (`:273-297`).
- Prefix: raw token ids through the tokenizer's encoder embedding (`raw_token_prefix: true`); a T5 or a
  small context transformer exist but are disabled everywhere.
- Inference (L87-94): prefix KV computed once, one decode per level (`_kv_level`); soft decisions = the
  EXPECTED codebook embedding at `soft_temperature` feeds the next level (`:510-518, 733, 760-769`); greedy
  codes (`top_k: 1`) with soft temperature 1.0 on XSum and WMT14, 3.75 to 4.0 on Sudoku.
- Head kinds vary by task (L34-38): tied codebook distance head `_TiedCodebookHead`, logits =
  (2 z.E_i - ||E_i||^2) / scale (`:9-35`): XSum, OWT, TinyStories; a shared Linear with per-level bias:
  LM1B; untied per-level Linear: WMT14, Sudoku. "Tied" is true for three of six tasks.
- Level 0 (L42-49): learned query vectors attend to the prefix (XSum, Sudoku, LM1B); or the last l_0
  prefix positions (WMT14); unconditional evals sample level-0 codes from a stored training unigram.
- Corruption as recorded (L53-60): only LM1B: `mode uniform, random_rate: true, low 0.0, high 1.0,
  skip_level0: true`: a rate per sample uniform in [0, 1], level 0 never corrupted. Issue #24 asks for the
  schedule; no reply.
- The pen (L9-30): a 1-block bidirectional decoder at width 384 plus `Linear(384, vocab, bias=False)`,
  untied from the encoder embedding; plain argmax repeats tokens ("remain remain remain"); the released
  decode re-scores the parallel logits left to right: score = logit - frequency * max(count - allowance,
  0) + deficit * remaining_fraction * max(allowance - count, 0) - adjacency * decay^distance; XSum
  frequency 2.0, deficit 1.0, adjacency "5,4,0.5"; LM1B 11.5 / 2.0 / "10,4,0.5"; none on the others.
- Tokenizer code facts (L64-76): downsample area, upsample linear; 3-tap conv Phi with r 0.5; EMA 0.99,
  commitment 0.25; pre-quant GroupNorm affine=False "because ||z-e||^2 is not scale-invariant, so a
  learnable gamma would inflate without bound"; straight-through only at level 0 ("at higher levels it
  diverges within ~100 steps"); `restart_threshold` 0 (restarts hurt generation, issue #16).
- Released checkpoints against the paper (L98-102): OWT is 16 layers x 1024 x 16 heads, 32 levels, 8,192
  codes (the paper says 12 x 768, 94.65M); XSum 9 levels (the paper says 8).
- Community bugs (L117-123): EMA cluster sizes zero-initialised (#20), in-place aliasing (#11), quadratic
  schedule normalisation (#21/#22), RoPE inv_freq on CPU (#32), NaN on all-pad prefixes (#33 open), KV
  generate path mismatch (#5), memory leak (#4): "pin a commit".

## Verified second read (ncm_verified_read.md)
- Levels talk only through the reconstruction; block-diagonal beats block-causal 15.41 against 19.63
  (L26-30). Soft decisions are code only, not in the paper (L40-49): README numbers with it on beat the
  paper's: XSum ROUGE-L 29.57 against 28.0, WMT14 BLEU 25.27 against 22.6, Sudoku hard 90.05 against 86.1.
- Issue #16, Kumbong 28 Oct (L53-56): codebook restarts "make the reconstruction and the codebook
  utilization great, but then on the downstream generation the ppl or the downstream metrics were worst."
- Tokenizer training cost (L63-64): LM1B 6.80B positions, OWT 61.68B.
- Coding (L81-88): issue #17, Kumbong 23 Nov: "We may explore extending NCM to handle these kinds of
  tasks in the future."; one group grafting an NCM hierarchy onto frozen Granite-3.1 and Llama-3.2-1B hit a
  norm explosion (||E||_2 0.7 to 19.6) in the quantizer (#16): the body-tables lesson; "Nobody has
  published NCM on code."
- Its consequence 3 (L101-106): "loop i = level i. The head reads the trunk state at loop i and predicts
  level-i codes; the reconstruction (plan so far) is fed back as the input of loop i+1"; "A looped trunk
  without the head has one target for all loops; the head gives each loop a different-resolution target."

## Outside tests, one creator's DGX Spark measurements (his claims; nothing reproduced by us)
- Speed (L11-16): about 4x faster for one request, about 2x with a long prompt; at 64 requests at once the
  ordinary model wins (4 to 8x slower); "across all levels NCM works on about four times more positions
  than the words it writes; in the release code the whole prompt goes through the model again on every
  pass."
- Nothing readable before the last pass (L17-18); a one-line answer pays for every level (L25).
- Sudoku (L19-22): a same-size diffusion model with random-order filling about 25%, confidence-first close
  to NCM, more passes 95%: "the gap comes mostly from the order the cells are filled in".
- Literature (L31-39): 2604.24832 word-by-word models stay at 0% on Sudoku up to 134M ("factorization
  curse"); 2610.29255 levels worth about 8.6 points as an ordering signal; 2605.29123 confidence-first is
  also a failure mode where the order is the reasoning.
- Ours (L44-50): names 77 / 87 / 81% of exam errors; numbers never wrong in reconstruction (0 per 1,000);
  codebook input table rows of rare names moved 16.6 to 20.1 after 1.28B tokens; library functions (114,012
  from 39 repos): median 46 tokens, 51.6% fit one 48-token window; the teacher's edits: median 49.
- Reading (L54-60): "The advantage is a single-stream advantage"; "The context should be computed once
  per turn and reused across levels (the body), with only the levels written by the head."

## What the proposal takes
- The proposal's unit input is NCM's own generator input, `wte` Linear(384 -> width) + level embedding,
  with width = the body's 1,536; the "prefix KV once" is the body's own K/V cache for all 28 layers.
- HEAD: default a SHARED 1,536 -> 384 projection with a per-level bias and temperature (the LM1B form,
  2.57M): one matrix, so the codebook metric means the same at every level; the per-level projection
  (28.51M, the WMT14 form) is the ablation. New weights fall to about 5.6M plus the LoRA.
- Soft decisions on the GIVEN levels at inference (expected embedding at temperature 1.0); greedy codes on
  the authored span's units.
- Repetition control is defined by us: the penalised picker applies to token logits from the token head,
  never to codes (a code may repeat across units).
- The advantage is single-stream: one edit on one card, which is the product (one developer, one machine).
