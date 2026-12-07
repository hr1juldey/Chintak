# 02x. NCM paper first-hand. Slice 3: L971-2000 (ELBO, datasets, architectures, ablations)

## A. Probabilistic formulation (L1266-1354)
- NCM as a hierarchical latent-variable model. The tokenizer's deterministic nearest-neighbour assignment is a
  point-mass variational distribution; the ELBO reduces to the log joint: a RECONSTRUCTION term (decoder) plus a
  GENERATION term (generator). The gap to the true log-likelihood is minus the log-probability of the assigned
  hierarchy.
- "With clean conditioning and alpha = 0, the generator's loss is the negative generation term divided by the
  total number of codes; minimising it therefore maximises this ELBO." Conditioning corruption and non-uniform
  level weighting modify that objective. Nested dropout and the quantisation losses are not in the bound.

## B-C. Datasets and architectures (L1357-1459)
- Datasets (Table 4): OpenWebText (GPT-2 tokenizer, null prefix, target length 1,024); LM1B (bert-base-uncased,
  128); TinyStories (custom BPE, 128); XSum (GPT-2, context 512, target 48); WMT14 De-En (Qwen3-0.6B tokenizer,
  context 96, target 64); Sudoku (FMLM+ tokenizer, 89). A separate tokenizer and generator per dataset; the
  tokenizer first, then frozen. For XSum and WMT14 the generator trains first on unpaired text, then on pairs.
  Seed 42, BF16 mixed precision, torch.compile.
- Tokenizers (Table 5): OWT: vocab 50,304, L 1,024, K = 32 levels, 4,096 codes a level, latent width 384, 0
  encoder blocks, 1 decoder block, 6 heads, dropout 0.3, 111.2M parameters; 78,432 updates at batch 768; peak LR
  3e-4 to a 3e-5 floor, 1,000 warm-up; AdamW (0.9, 0.95), weight decay 0.01, clip 1; codebook EMA decay 0.99;
  nested dropout 0.5. LM1B: 30,528 vocab, 12 levels, 8,192 codes, 4 decoder blocks, 111.40M; batch 2,048.
  XSum: 8 levels, 60.63M. WMT14: 11 levels, vocab 151,680, 144.00M. Sudoku: 14.90M, codebook 16, width 256.
- Generators (Table 6): 12 blocks, hidden width 768, 12 heads (Sudoku: 8 blocks, width 512). Parameters: OWT
  94.65M, LM1B 97.07M, TinyStories 88.61M, XSum 88.02M, WMT14 119.96M, Sudoku 25.46M. Updates: 250,000 /
  100,000 / 50,000 / 350,000 / 150,000 / 50,000; global batch 256 / 512 / 2,048 / 512 / 2,048 / 1,024; LR
  3e-4 -> 3e-5; warm-up 500-1,000; AdamW (0.9, 0.95), weight decay 0.1, clip 1.
- Each generator block is self-attention then a feed-forward layer; the resized reconstruction and the prompt
  embeddings are projected to the hidden width before the first block; head dimension 64.
- Token accounting: LM1B tokenizer + generator 13.36B positions (6.80B + 6.55B); OpenWebText 127.22B
  (61.68B + 65.54B), about 4x fewer than the 500B+ of MDLM and DUO. "These budgets measure token exposure, not
  FLOPs."

## E. Additional results (L1496-1551)
- Table 7, Gen-PPL under four other reference models (Mistral-7B, Llama-3.1-8B, Gemma-2-9B, Qwen-3-14B):
  NCM 97M (13.36B tokens, 12 steps) average 83.24 against DUO 92.52, FLM 104.59, MDLM 114.31, CANDI 125.54,
  RDLM 541.90 (all 66B tokens, 128 steps).
- Table 8 (GPT-2-large reference): TinyStories NCM 15.41 at 12 NFE (H 3.98) against FMLM+ 15.43 at 128;
  LM1B NCM 93.05 at 12 (H 4.31) against DUO 97.30 at 128; OpenWebText NCM 83.12 at 32 (H 5.42) against FLM
  62.23 at 1,024 and FMLM+ 66.60 at 128 (lower PPL at entropy below the data partly reflects less diversity).

## F. Ablations (TinyStories unless stated) (L1554-1885)
- F.1.1 Number of levels K in {4, 8, 16, 32}, linear schedule 1 -> 128, own tokenizer (40k steps), generator
  10k steps, no corruption: Gen-PPL falls as K grows, with diminishing returns; all four reconstruct at least
  99.95% of tokens. "These ablations do not use code corruption, so errors can accumulate across levels; adding
  corruption may narrow the gaps between hierarchies."
- F.1.2 Level schedule (K = 12, 1 -> 128; linear, quadratic, square-root, logarithmic, exponential, cosine):
  final Gen-PPL differs by schedule (bar labels 57.7 to 196.7; the extraction does not fix which bar is which;
  read the figure before quoting).
- F.2.1 Attention over the cumulative-reconstruction blocks (12-level, mean corruption 0.50): block-causal
  19.63 (7.90 s), two-level sliding window 17.84 (6.83 s), block-diagonal 15.41 (5.65 s) at the same entropy.
  "Block-diagonal is the best option for generating low PPL and fast sampling time with good preservation of
  entropy": attention stays within the current block, whose input already summarises earlier levels.
- F.2.2 Context encoder (XSum): a frozen T5-small encoder gives +0.10 / +0.15 / +0.24 ROUGE-1/2/L over their own
  VQ-VAE encoder but adds 35.3M parameters (123.4M against 88.0M, about 40%) and a dependency on an external
  pretrained model, so they use their own encoder. (Chintak's prefix encoder is deliberately the frozen 1.5B
  Qwen body: a different trade, and the reason the nib cross-attends.)
- F.2.3 Loss weighting: raising alpha from 0 to 1.5 moves the coarse levels' share of the loss from 19% to 63%
  and lowers their validation loss, yet Gen-PPL stays 18.9-19.0 for alpha <= 1 and rises to 19.4 at 1.5.
- F.3 Code corruption: training conditions on clean codes, inference on the model's own codes; several errors
  can enter a level at once because positions are parallel. Replace some INPUT codes by uniform draws from the
  same level's codebook at a rate per level; targets stay clean. "Moderate corruption greatly improves
  generation quality, while excessive corruption weakens the conditioning signal and degrades quality." They
  use a linearly DECREASING rate across levels (mean 0.50 in the main recipe). "Corruption based on the model's
  actual errors may better match inference conditions; we leave this to future work."
- F.4 Sampling: classifier-free guidance in VAR's form (conditional and unconditional logits combined per
  scale): ROUGE peaks at w = 0.5, BLEU at w = 1.0; less gain on XSum than on WMT14. MBR: draw K candidates,
  keep the one with the highest average similarity to the rest: monotone gains with diminishing returns
  (+4.48 ROUGE-1 from K = 1 to 256); main settings K = 16 on XSum (128 NFE), K = 12 on WMT14 (132 NFE).

## G-H. Tokenizer analysis and probing (L1889-2000)
- OpenWebText: exact reconstruction rises across the 32 levels to 99.99%. Failure categories: named entities,
  diacritics, numerals, usernames, markup, word boundaries (identity, not structure: our D2).
- Probing the 12-level TinyStories model: fixing the first three levels and resampling the other nine keeps the
  broad theme while varying names, objects and wording (44-54% of tokens changed). Mixing coarse codes of two
  stories blends their narratives.
