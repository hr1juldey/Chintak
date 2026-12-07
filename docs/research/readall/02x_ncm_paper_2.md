# 02x. NCM paper first-hand. Slice 2: L631-970 (experiments)

## Tokenizer quality (Table 1, L658-682)
- Exact token reconstruction on held-out text with the full hierarchy: OpenWebText 99.99, LM1B 99.86,
  TinyStories 99.98, XSum 99.79, WMT14 98.79, Sudoku 100.00 (%).
- Codebook utilisation (mean share of entries used across levels): 83.10, 89.31, 90.12, 86.20, 61.89, and
  80.73 / 83.85 / 80.73 for the three Sudoku difficulties (%). Range 62 to 90%.
- "Reconstruction errors that are visually imperceptible in images can be consequential in text." Observed
  errors are substitutions of related words or entities.

## Unconditional generation (L684-737)
- Generative perplexity with GPT-2-large as the reference model on TinyStories, LM1B, OpenWebText; mean
  per-sample unigram entropy H reported beside it (lower Gen-PPL can be bought with less diversity). Data:
  TinyStories Gen-PPL 9.67 (H 3.96); LM1B 53.51 (H 4.31); OpenWebText 14.15 (H 5.44).
- NCM: competitive or better Gen-PPL with about 11x fewer function evaluations (TinyStories, LM1B) and 10x
  faster per 1,024-token sequence (OpenWebText), entropy close to the data.

## Conditional generation (Table 2, L739-784)
- WMT14 De-En BLEU (generator size, NFE): AR 25.2 (99M, 64); MDLM 18.4 (99M, 64); DUO 21.3 (205M, 64);
  E2D2 24.8 (99M, 64); SeqDiffuSeq 21.3; ELF 17.2 (140M, 64). NCM 22.6 (120M, 11 NFE).
  With guidance or MBR: ELF + CFG 26.4 (128); NCM + CFG 23.9 (22); NCM + MBR 25.2 (132).
- XSum ROUGE-1 / 2 / L: AR 30.5 / 10.2 / 24.4; MDLM 33.4 / 11.6 / 25.8; DUO 31.4 / 10.1 / 25.0; E2D2 28.4 /
  8.3 / 22.0; ELF 34.2 / 11.1 / 26.4; AURORA-LM 34.7 / 12.2 / 26.6 (130M, 128 NFE).
  NCM 35.0 / 12.8 / 28.0 (88M, 8 NFE). With guidance or MBR: ELF + CFG 36.0 / 12.2 / 27.8 (128);
  AURORA-LM + CFG 36.3 / 13.4 / 28.6 (184); NCM + CFG 35.3 / 13.0 / 28.2 (16); NCM + MBR 37.3 / 14.0 / 29.6 (128).
- Each classifier-free guidance step counts as two function evaluations.

## Reasoning: Sudoku, fully solved boards in percent (Table 3, L787-807; 40 / 35 / 30 clues)
- AR sample 13.9 / 5.1 / 0.6 (25M, 128 NFE); AR greedy 14.6 / 5.1 / 1.0; MDLM 92.0 / 77.1 / 30.2;
  DUO 96.3 / 84.7 / 58.4; CANDI 79.3 / 45.9 / 16.7; FLM 94.2 / 82.7 / 44.5; S-FLM 94.8 / 85.2 / 45.0;
  FMLM+ 97.7 / 92.8 / 81.3 (29M, 16 NFE). NCM 25M at 12 NFE: 99.5 / 96.5 / 86.1.
- "NCM's coarse-to-fine generation is well suited to tasks that require global planning: NCM refines a
  representation of the entire board across levels, allowing later levels to correct earlier partial
  solutions. In contrast, the AR baselines struggle with left-to-right generation, which commits to individual
  tokens without revising earlier decisions."

## Scaling and efficiency (L856-908)
- Model scaling: generators of 97M, 317M and 725M on LM1B, all sharing one frozen tokenizer: quality and
  diversity improve with size at a fixed training-token budget.
- Test-time scaling: more candidates + MBR (pick the candidate with the highest average similarity to the
  others) improves BLEU and ROUGE-L; on XSum NCM beats the diffusion baselines at matched inference time.
- Wall-clock: 1,024-token sequences, batch 16, one H100: LM1B 11x fewer NFE than DUO and 21x faster at better
  Gen-PPL; XSum 16x fewer NFE than AURORA-LM and 31x faster at comparable ROUGE. Gains from fewer NFE and a
  lower cost per step (very few tokens at the coarse levels).
- Training tokens on LM1B (Figure 7): NCM tokenizer + generator 13.36B token positions against the
  baselines' 66B (4.9x fewer); bars: RDLM 295.4, CANDI 124.6, MDLM 115.5, DUO 97.3, FLM 112.3 billion.
  Possible reason: NCM's fixed coarse-to-fine order is simpler to learn than the many generation orders a
  diffusion model must learn.
