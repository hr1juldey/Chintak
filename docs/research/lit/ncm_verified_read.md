# NCM: verified second read (paper, repo code, issues)

2026-12-03. Sources read in full by the agent, not via subagents:
`ncm_2610.14162v1.txt` (pdftotext of the PDF, 2,430 lines, cached at
`cache/papers/ncm_2610.14162v1.pdf`, sha256 708a029c7f53d4f9...),
`ncm_repo_readme.md`, `ncm_blog.md`, the repo code at commit af2cf6f
(2026-11-28; sparse clone under `cache/ncm_repo`, evaluation only, 3,358
lines), and all 33 issues/PRs via the GitHub API including author comments.
Everything below cites a paper table or a code line. Items marked NEW were
not in the first-pass memos.

## 1. Structure, verified

- No pretrained LM, no AR head anywhere. Generator = 12 blocks x 768 x 12
  heads, 88 to 120M, trained from scratch (Table 6). Output head is tied to
  the codebook as a distance classifier: logits = (2 z.E_i - ||E_i||^2) /
  scale, the inverse of the quantizer's nearest-entry rule
  (`models/next_concept.py:9-35`, `_TiedCodebookHead`). The pen is the
  VQ-VAE decoder: 1 to 4 blocks, token CE at all L positions in one pass
  (Table 5, Eq. 9). It is a parallel decoder, not an LM head.
- The hierarchy is built directly over a learned token-embedding table
  (encoder blocks = 0, width 384). Downsample = area pooling
  (`F.interpolate(mode="area")`), upsample = linear interpolation plus an
  optional 3-tap conv (`Phi`), codebooks by EMA with GroupNorm before
  quantization (`models/quant.py:397-413`, `:11-38`, `:297-306`).
- Levels talk only through the reconstruction: each level's block attends
  to itself (block-diagonal), and the resized cumulative reconstruction is
  the input, passed through the generator's own token-embedding projection
  plus a level embedding (`next_concept.py:741`). Block-diagonal beats
  block-causal 15.41 vs 19.63 Gen-PPL (Table 9): less attention is better.
- Training: all K levels in one forward pass, teacher forced, CE over codes,
  equal weight per code (alpha = 0 is the ELBO term; App. A.2). Generator
  AdamW(0.9, 0.95), wd 0.1, clip 1.0, peak 3e-4 to floor 3e-5, warmup 500
  to 1,000, batch 256 to 2,048, 50k to 350k updates, dropout 0.1, RoPE base
  1e5, BF16, torch.compile, seed 42 (Table 6, App. C). Conditioning
  corruption mean 0.50, linearly decreasing across levels; zero is worse,
  too much destroys the conditioning (Fig. 13). Conditional tasks: unpaired
  text first, then pairs (App. C).

## 2. NEW: soft decisions (code only, not in the paper)

At inference the conditioning reconstruction is built from the softmax
EXPECTED codebook embedding (probabilities @ E at `soft_temperature`)
instead of the hard sampled code, at every level including the final decode
(`next_concept.py:510-518`, `:733`, `:760-769`). Hard codes are still
produced for output. On by default for XSum, WMT14, Sudoku (README). The
README numbers with it on beat the paper's: XSum ROUGE-L 29.57 vs 28.0,
WMT14 BLEU 25.27 vs 22.6, Sudoku hard 90.05 vs 86.1. This is the
inference-time analogue of training-time corruption: do not commit early.

## 3. NEW: tokenizer metrics are not generation quality

Kumbong, issue #16 (28 Oct): codebook restarts "make the reconstruction and
the codebook utilization great, but then on the downstream generation the
ppl or the downstream metrics were worst." Released configs keep
`restart_threshold` at 0. Same lesson as the loss-is-not-evidence rule.

## 4. Verified: the codec is unfit for exact strings

Paper: exact reconstruction 98.79 to 99.99%, errors on named entities,
numerals, diacritics, usernames, markup, word boundaries (Table 1, Table
11); "a single token error can alter meaning, prevent code from running"
(Sec. 2). Tokenizer training cost is real: LM1B 25,957 x 2,048 x 128 =
6.80B positions, OWT 78,432 x 768 x 1,024 = 61.68B (App. C.2). Independent
measurement, issue #17 (Red-fuchs, MLX port): pipe/JSON-like targets survive
the round trip 8% vs 99.9% for the same content as prose; rare names and
numbers 89 to 96%; masking known spans with surrogate words restores 100%.

## 5. Verified: deltas against AR

Same size 25M, Sudoku: NCM 99.5 / 96.5 / 86.1 vs AR 14.6 / 5.1 / 1.0
(Table 3). Same size ~100M, WMT14: NCM 22.6 vs AR 25.2 BLEU; XSum ROUGE-L
28.0 vs 24.4 (Table 2). The translation trajectory is non-monotonic: BLEU
51.7 at level 8, 38.9 at level 9, 77.8 at level 11 (Table 12). The paper
never claims to beat AR on speed; README H100 B=1: 128 tokens in 13 to 14 ms
for ~100M models. Issue #26 (closed) reports same-shape AR timings; its
numbers were not read in full here.

## 6. Verified: state of coding work

Issue #17 "possibility of a coding agent based on NCM?", Kumbong 23 Nov: "We
may explore extending NCM to handle these kinds of tasks in the future."
Issue #10: training code "Yes" (to be added); last commit 28 Nov is still
evaluation only. Community: one group grafting an NCM hierarchy onto frozen
Granite-3.1 and Llama-3.2-1B backbones hit a norm explosion
(||E||_2 0.7 to 19.6) in the quantizer (#16, mESmaC); another tested the
quantizer on 64-token Python AST chunks (#16, JoshZad), no results posted.
Nobody has published NCM on code.

## 7. Consequences for Chintak

1. AR head out, NCM head in is the paper's own structure; our head's output
   layer should be a tied distance classifier over a codebook, exactly
   `_TiedCodebookHead`.
2. The codebook for the finest level must be the trunk's own token
   embedding table (raw token ids), and the coarse levels defined by
   grammar (tool, file, span), not learned by VQ: no tokenizer training, no
   vocabulary corpus, no lossy codec on the edit text. The trunk's
   embedding table is reused as codebook; no LM-head weights enter the
   decode path.
3. Looped trunk mapping (RUNG 3): loop i = level i. The head reads the trunk
   state at loop i and predicts level-i codes; the reconstruction (plan so
   far) is fed back as the input of loop i+1; no cross-loop attention
   needed (Table 9). A looped trunk without the head has one target for all
   loops; the head gives each loop a different-resolution target. That is
   the delta, and Sudoku vs WMT14 is its measured sign.
4. Inference: soft decisions at coarse levels (expected embedding), hard
   tokens only at the final level.
5. Training: NCM's optimizer settings, conditioning corruption mean 0.5
   decreasing across levels, one forward pass over all levels, gate on judge
   pass rate; tokenizer-style metrics (codebook utilization, loss) are
   alarms, not evidence.
