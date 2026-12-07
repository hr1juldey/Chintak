# 02x. The NCM paper itself, first-hand: cache/papers/2610.14162.txt (2,429 ln). Slice 1: L1-630

"Next-Concept Modeling: Fast, Parallel Coarse-to-Fine Text Generation". Kumbong, Khare, Mlauzi, Woen, Ding,
Buchanan, Arora, Mirhoseini, Ré (Stanford, Together AI). arXiv:2610.14162v1, 9 Oct 2026. [P n] = txt line.

## Abstract and claims (L19-31, L357-379)
- Two-stage coarse-to-fine framework: a multiscale residual VQ-VAE encodes text into a hierarchy of discrete
  codes; a transformer generates one level at a time, predicting all codes within a level in parallel.
- At matched parameter scales: better generative perplexity than the strongest diffusion baseline on LM1B while
  running 21x faster; competitive on OpenWebText at 10x faster; matches the strongest diffusion model's
  ROUGE-L on XSum at 31x faster; on Sudoku beats AR and diffusion baselines at all difficulty levels with fewer
  function evaluations.
- Evaluated at about 100M parameters: 4-11x fewer function evaluations unconditional (TinyStories, LM1B,
  OpenWebText); 6-16x fewer conditional (XSum, WMT14); 10-31x faster generation; MBR decoding on the saved
  time gives about 7% higher ROUGE-L; competitive quality with 4-5x fewer training tokens (tokenizer and
  generator included) than strong diffusion baselines. Preliminary scaling: bigger model is better at a fixed
  token budget. Coarse levels capture global structure, finer levels add detail.

## Why diffusion language models fall short, as the paper states it (L325-349)
- (i) Many sampling steps: fewer passes degrades quality. (ii) Expensive steps: the full sequence at every
  step; bidirectional attention prevents AR-style KV caching. (iii) Large training budgets: DUO and MDLM were
  trained 1M steps on OpenWebText, over 500B tokens.
- Few-step samplers and distillation cost extra training stages and lose diversity; they leave the per-step
  cost unchanged. Block-autoregressive diffusion enables KV caching at the price of parallelism.

## Formulation (L502-554)
- Vector quantisation replaces each latent by its nearest codebook entry. Residual quantisation: level k
  quantises the residual left by the earlier levels: z_hat(k) = z_hat(k-1) + e_k(r_k); z(k) = z - z_hat(k).
- Multiscale: level k holds l_k codes with l_1 < ... < l_K = L; a reconstruction operator R_k maps the level's
  code vectors to a length-L contribution, so short coarse levels are followed by longer fine ones.
- Generator: p(r_1..K) = product over k of p(r_k | z_hat(k-1)); conditional on that reconstruction the codes
  within a level are independent, so all positions are produced in one forward pass. After the last level the
  tokenizer's decoder maps z_hat(K) to token distributions at all L positions.

## Tokenizer (L556-592)
- Encoder E maps x to L latent vectors of dimension d. At level k the residual is downsampled to l_k vectors
  and each takes the index of its nearest entry in level k's codebook.
- Nested dropout: during training only the first k levels are kept for a sampled cutoff, which makes earlier
  levels carry meaningful information instead of leaving it to the finer ones.
- Loss (Eq. 9): token reconstruction cross-entropy + beta * MSE (commitment) + MSE (quantisation), all
  evaluated at the sampled cutoff; a straight-through estimator passes gradients through quantisation.

## Generation and training of the generator (L594-622)
- With the tokenizer frozen, the transformer is trained on ALL levels in one forward pass; generation runs in
  K steps: resize z_hat(k-1) to l_k positions, project to the hidden width, predict the code distributions in
  one forward pass, sample all l_k codes in parallel, add the reconstruction, and after level K decode to
  tokens and take the argmax.
- Conditioning corruption: a fraction of the conditioning codes is replaced by other codes from the SAME
  level's codebook, the true codes staying as labels; replacement probabilities vary by level (ablation in
  Appendix F.3). Purpose: robustness to accumulating VQ code errors during generation.
- Loss (Eq. 10): sum over levels and positions of w_k * log p; with alpha = 0 every code position has equal
  weight, with alpha = 1 every level has equal weight.

## Attention patterns (L486-491, L625-628)
- Unconditional: block-diagonal attention restricts each input block to itself.
- Conditional: a prefix-LM pattern. Prompt tokens are embedded with the frozen encoder's token embedding
  table and projected into the hidden space; prompt positions attend to each other; each target block attends
  to the prompt and to itself; prompt positions never attend to target blocks.

## The picture of a trajectory (Figure 3, L399-415)
- German-English translation decoded after steps 1, 3, 6, 8, 11: "Coarse levels fix the high-level idea;
  finer levels fill in and correct the content." Step 1 already carries the topic; later steps repair words.
