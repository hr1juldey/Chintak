# 09x. docs/handoff/WRITER_EXP_DESIGN.md (341 ln, 2026-12-05), first-hand. "Nothing in this document is a result."

## The writer as designed for W1 (line refs = the file)
- Section 0 (L11-22): everything frozen except the writer: the codebook (a release: state dict + manifest,
  205,228,160 parameters) and the body (Qwen2.5-Coder-1.5B). The writer is a head on the body's features. For
  each level k = 1..32 it outputs, for each of the L_k units, a distribution over the 4,096 codes; trained
  teacher-forced on the dictionary's own codes of the true page, cross-entropy at every level, one pass covers
  all levels. Three context arms: SPAN (10-25% of the page removed and marked with the body's FIM markers),
  HEAD64, NONE (control). Gates: G0 repair loop's two rates, G1 the ceiling of dictionary + repair, G2 the
  writer in two arms; G5 Muon against AdamW optional.
- The frozen body (L84-112): width 1,536, 28 layers, 12 heads of 128, 2 KV heads, inner width 8,960, vocabulary
  151,936 (tokenizer 151,665), tied embeddings. On the card: float32 weights with bf16 autocast, plain SDPA.
  Markers: `<|fim_prefix|>` 151659, `<|fim_middle|>` 151660, `<|fim_suffix|>` 151661, `<|fim_pad|>` 151662.
  Body calls: `features(ids) -> [B, T, 1536]` (last_hidden_state, causal) and `propose(ids, targets)` (the
  body's own next-token argmax and its probability of the true token). Because the body is frozen the context
  features are a function of the ids alone: 3.2 MB a context (1,027 x 1,536 x 2 bytes).
- The arms (L114-133): span n = round(U(0.10, 0.25) x 1,024) = 102-256 tokens; context
  `[fim_prefix] + page[:a] + [fim_suffix] + page[b:] + [fim_middle]`, length 771-925. Head64: `page[:64] +
  [fim_middle]`. A unit j of level k covers the proportional range [j/L_k, (j+1)/L_k) of the page.
- The writer's shape (L147-187), width 768, 12 layers, 12 heads, dropout 0.1: per level, the body's features
  are L2-normalised (raw norm about 234), projected 1,536 -> 768, POOLED to L_k units by the codebook's own
  area pooling, and summed with recon_proj(previous reconstruction, 384 -> 768), a position embedding (1,024)
  that restarts at every level and a level embedding; then 12 pre-norm blocks with NO mask (every unit of a
  level sees every other); then a TIED CODEBOOK HEAD per level: Linear(768 -> 384) and distance logits
  s = (2 z E^T - ||E||^2) / d_scale, scaled by exp(log_inv_T) + bias over the 4,096 codes.
  Parameters: 85.1M trunk + ctx_proj 1.18M + recon_proj 0.29M + pos 0.79M + lvl 0.02M + heads 9.45M = about
  96.9M trainable, plus 50.3M frozen code vectors. "The paper's small generator is 88.6M."
- Generation (L189-192): for i = 0..31 in order, build x_i from the context and the sum of the writer's OWN
  codes so far, argmax over 4,096, append; the dictionary reads the page out.
- Loss (L194-207): loss_all = mean over all 5,109 units (equal weight a code, the paper's form); loss_span over
  the units overlapping the span; acc_all and acc_span; per-level CE and top-1 at evaluation.
- Training (L209-234): AdamW (0.9, 0.95), weight decay 0.1 on matrices, clip 1.0; warm-up 500 to 3e-4, cosine
  to 3e-5; G5: `--optimizer muon` (Newton-Schulz constants 3.4445, -4.7750, 2.0315). Evaluation: A_writer =
  tokens right of the readout of the writer's argmax codes; A1 = the dictionary's own codes; A2 = A_writer
  after the G0 repair at threshold 0.3; exact pages for each; 64 held-out pages a language.
- G0, the repair loop (L236-267): the body proposes a token at every position from the readout text as causal
  context. fix rate = proposals equal to truth where the readout is wrong / positions where it is wrong;
  false-fix rate = proposals differing where the readout is right / positions where it is right; selective
  rule at tau: replace only when the proposal differs AND p_readout < tau. "The dictionary's confidence
  separates its right from its wrong tokens much better" than the body's p_readout.
- G1 (L269-274): the ceiling of dictionary + repair on N held-out pages (34 a language = 102 pages).
- Commands (L300-318): G2 `train.py --release <v2.0> --arm span --steps 10000 --batch 16 --cache-dir <scratch>`
  and the same with `--arm head64`; G5 the same with `--optimizer muon`.
- Open design questions (L320-341): (1) context POOLING loses token resolution at coarse levels: "a
  cross-attention variant is a natural W2"; (2) which body layer (final, or a middle layer as the v1 nib
  cached layer 14); (3) level weighting (the fine levels hold 4,400 of the 5,109 units and dominate the loss);
  (4) embedding the readout TOKENS of the prefix instead of z_hat; (5) span seed variety; (6) the G0
  false-fix gate 0.001 looks out of reach under the brief's rule (dry run 0.31 plain, 0.23 at tau 0.1: DRY
  RUN): the dictionary's own doubt is the natural second selector.

## For the architecture page
- This is the exact, coded shape of "the NCM head on the frozen looping body": one pass writes all 48 levels
  teacher-forced; generation is one pass a level (48 passes) with the writer's own codes as context.
- Two things the design itself names as unfinished: how the body's 1,536-wide states meet 384-wide codes
  (pooling loses coarse-resolution detail -> cross-attention) and level weighting. These are the writer rung's
  design choices to settle in the page.
- The repair loop (G0) is the smallest form of "looping": the body re-reads what was written and proposes a
  token where the dictionary is in doubt.
