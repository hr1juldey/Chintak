# 18. lit/ncm_repo_readme.md (136), lit/ncm_blog.md (83), lit/molt_code_read.md (130), read first-hand

## README (the released numbers and timings)
- "one forward evaluation per level" (L5); "9-31x faster" than diffusion baselines (L13).
- Released results, BF16, no guidance, one H100 80GB (L62-77), soft decisions on by default for XSum,
  WMT14 and Sudoku (L58): XSum ROUGE-1/2/L 36.16 / 13.88 / 29.57; WMT14 BLEU 25.27 cased, 26.20 lowercase;
  Sudoku easy / medium / hard 99.55 / 97.75 / 90.05; LM1B Gen-PPL small 94.76, medium 91.30, large 83.27
  (entropy 4.32 to 4.35); TinyStories 15k EMA 15.54.
- Wall-clock, median after 25 warm-up requests, H100 (L83-121): XSum 48 output tokens, 9 levels: B=1
  12.07 ms, B=16 24.40 ms, B=32 37.25 ms, 1,024 samples in 1.550 s; WMT14 64 tokens, 11 levels: 13.00 /
  21.27 / 29.61 ms, 1.310 s; Sudoku 89 cells, 9 levels: 7.25 to 12.03 ms; LM1B small 128 tokens, 12 levels:
  14.35 / 24.44 / 34.41 ms; medium 28.16 / 46.92 / 70.92; large 47.33 / 85.17 / 128.63; TinyStories 13.17
  / 20.21 / 28.15 ms. "Timing includes input preparation through decoded text."
- Benchmark defaults (L79-83): 1,024 samples, batch 16, BF16, three timed repetitions after warm-up;
  `--precision fp32` available.
- Licence (L136): MIT. Citation (L134) also lists Hmar (Kumbong et al., CVPR 2025): hierarchical masked
  autoregressive image generation, the image-side ancestor.

## Blog (12 Oct 2026)
- Claims (L7, L41, L67): "10-31x faster and seeing 4-5x fewer training tokens"; 21x on LM1B, 10x on
  OpenWebText, 31x on XSum; 4.9x and 4x fewer tokens than the strongest diffusion baselines "even when
  accounting for both tokenizer and generator training".
- Cost per evaluation (L39-41): "the number of function evaluations (NFE), which overlooks potentially
  substantial differences in the cost per evaluation."
- The authors' own next steps (L73-75): further scaling; "Learning representations jointly with
  generation. Training the tokenizer and generator together"; "Adapting computation to difficulty".

## MoLT code read (commit 0e84679)
- Released: U-MoLT only, its Triton MoLA kernel, the S-size recipe, two CUDA tests. NOT released: MoLT-R,
  MoLT-KV, MoL-Hybrid decoding, the larger recipes, the Qwen3.5-0.8B graft code. No checkpoints. NO
  LICENCE FILE (L18-20): "Code cannot be lifted; only the paper's equations can be reimplemented."
- Encoder loop (L26-42): x restarts from `embed_tokens(input_ids)` every loop; each layer computes its KV
  from the layer INPUT, never the block output; a feedback layer never attends to its own position's keys.
- Decoder (L44-48): starts from the raw encoder output, cross-attends to the normalised source with
  j <= t, computes its OWN KV projection of the source per layer (`project_kv(source)`, :329).
- Recipe (L70-79): 6+6 layers, hidden 768, 12/3 GQA, ffn 2048, block 1024, `loop_kv_layers=[0,2,4]`,
  2 loops, Muon lr 1e-3, batch 512, 5,722 iterations = 3B tokens, one GPU.
- Kernel gate (L92-96): sm >= 8.0, fp16/bf16, head_dim in {8..128}, GQA group in {1..32}; RTX 3060
  (sm86) qualifies; recurrent inference always eager.
- For the head placement (L112-130): "NCM needs the opposite channel: level k at position i reads the coarser
  levels AT position i (same-position, cumulative)... So an NCM nib on a looped body is structurally
  U-MoLT's decoder; the loop-KV encoder is the body."; per-layer independent KV projections of the body
  states in the nib; "Nothing here trains a head on a frozen pretrained body; that step remains ours."

## What the proposal takes
- The H100 row sets the scale of the reference: about 12 to 14 ms for 48 to 128 tokens over 9 to 12 levels
  for a 90 to 120M generator. Our writer pass is 30 to 100x heavier a unit because the body is 1.5B; the
  product target is seconds an edit, not milliseconds a sentence.
- In the proposal the "per-layer re-projection of the source" is the body's own K/V projection in each of
  the 28 layers: the strongest measured form, and no new weights.
- The code's lesson "KV from the layer input" is the body's own convention; nothing changes.
