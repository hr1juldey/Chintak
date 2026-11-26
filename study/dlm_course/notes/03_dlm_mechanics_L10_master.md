# DLM course study notes — batch 3: dLM mechanics (L10–L18, workshop, master talk)

## L10 — ARM output + loss (the baseline's tail)
- FFN = expand 768→4×768 → contract 768 (GELU). Residual shortcuts = anti
  vanishing-gradient. Blocks stacked ×12/24/96.
- Output: final LayerNorm → logits matrix (d×V) → softmax → per-position argmax.
- CE loss = −Σ log P(target) summed over ALL positions (each position = one
  prediction task). Parameter inventory: embeddings (V×d, T×d), LN scale/shift,
  W_Q/K/V/O, FFN, logits head.

## L11 — ARM code (the reference implementation)
- TinyStories → BPE → input/target shift-by-one → architecture → CE → AdamW →
  20K iterations. **15M params, 30 min on ONE A100 → coherent grammar.**
  60–100K iterations improve further.

## L12 — dLM noising (the hinge)
- Text corruption = **masking** (discrete diffusion). "The next day is bright" →
  "The ⟨M⟩ is ⟨M⟩".
- Schedule: t ∈ [1..T], fraction masked ∝ t/T; Bernoulli per token.
- **MASK token added to the vocabulary** (tokenizer change, new embedding).
- Per training step: sample batch + sample RANDOM t, then mask.

## L14 — dLM inference (denoising)
- Start fully masked; run time BACKWARD (T→1). Each step: forward pass → logits
  at masked positions → sample → **unmask only the highest-confidence position(s)**
  (rule: after step k, exactly the schedule's mask count remains). BOS/EOS never
  masked. Any position can unmask at any time (not left-to-right).

## L15 — the four dLM↔ARM deltas (summary)
1. **Time embedding** (course variant adds it to token+position embeddings).
2. **No causal mask** — full bidirectional attention.
3. **CE loss only on masked tokens** (others ignored).
4. **Masked noisy input** (mask token in vocab).

## L16–L17 — the from-scratch code
- Config: d_model 512, ctx 256, vocab 26K BPE-from-scratch (specials: pad/unk/
  BOS/EOS/**MASK**), d_ff=4×d_model, **diffusion_steps=128**, AdamW lr 2e-4,
  wd 0.1, warmup 2K, gradient accumulation.
- Uses PyTorch `TransformerEncoderLayer` with **attention_mask=None** (= the
  bidirectional trick, one line).
- `corrupt_with_mask`: non-masked labels → **−100 (CE ignore_index)**.
- **dLM trains slower than ARM: 15K steps → loss 10→5.6 (dLM) vs 8→2.6 (ARM).**
  100K iterations → coherent TinyStories. L4 ~3h/60K steps.

## L18 + workshop — course position
- Teacher's open problems: SFT not covered, FineWeb-Edu dLM not yet done
  openly, "be the first". Research-mindset framing: open the black box so
  others can ablate.

## Master talk — "Language Diffusion Models From Scratch" (LLaDA recipe on
ModernBERT, 23K words; the textbook recipe the user wants followed)

### Training (pre-training)
- **t ~ Uniform(0,1) per sample**, expanded to (B,S); **clamp min 1e-5** (we
  divide by t later — div-by-zero guard).
- mask = **Bernoulli(t)** per token (variable masking — vs BERT's constant 15%).
- masked_ids = input.masked_fill(mask, MASK_ID); labels = input.masked_fill(
  ~mask, **−100**) — loss only on masked.
- **Attention mask = ALL ONES (attend to pads!)** — pads are TRAINED to be
  predicted (variable-length mechanism). LLaDA paper: 1% of pretrain sequences
  truncated to random length 1..4096 so the model learns to predict pads.
- **LOSS REBALANCING (LLaDA): per-sample loss ÷ t** (more masked = harder —
  scale down); CE with reduction='none', manual reshape → ÷t → mean.
- Gradient accumulation: scale loss manually if accelerator doesn't; clip
  grad norm 1.0; AdamW + cosine + warmup; W&B.
- **Fine-tuning an EXISTING masked LM (ModernBERT ~400M, 8K ctx, RoPE) is
  legitimate** — MLM models already predict masked positions. Roberta rejected:
  512-ctx too short. resize_token_embeddings after adding BOS/EOS/start/end/EOT.
- Data: FineWeb + FineWeb-Edu + Wikipedia, 40B tokens, chunk to ctx, PAD the
  remainder (pads trained). Model "undertrained at 2 days" (should be a week).

### SFT (Alpaca)
- Chat template: BOS ⟨start⟩user⟨end⟩ query ⟨EOT⟩ ⟨start⟩assistant⟨end⟩ answer EOS.
- **Answer mask = everything from the SECOND ⟨end⟩ onward** (query/prompt
  tokens are NEVER masked — never corrupt the condition).
- Pads = maskable (padding value 1 in query mask); attend to everything.
- **SFT loss ÷ (t · L′)** — also by answer length L′ (LLaDA's 0-L′ weighting).
- Filter examples exceeding context length.

### Inference (the reverse process)
- **num_steps = INFERENCE-TIME hyperparameter** (not trained!): times =
  linspace(1→0, N+1); consecutive pairs (t,s).
- Predict logits at MASKED positions only → softmax → **multinomial sample**
  (LLaDA original: Gumbel-max for speed).
- **REMASK with probability s/t** (rand < s/t, AND-ed with current mask —
  committed tokens never revert). Alternative: **low-confidence remasking**
  (remask near-uniform predictions first) — both in the LLaDA paper.
- Late steps remask ~half each iteration (s/t stays large) until final 0.
- Steps↔quality: 5 steps passable, 2 falls apart, 1024 = "inference-time
  compute" (self-correction opportunities). Same answer re-asked → different
  answers (stochastic, diffusion-like).
- Variable length: canvas = L masks; model predicts EOS/pads for the unused
  tail; choose canvas per task ("how much space do I need?").

### Why this matters (his words)
- "When humans think it's not sequential — ideas mesh together"; breaking the
  AR nature is the point.

## Where each edge case lands in the skill tree (the distribution)
- Training mechanics (t sampling/clamping, Bernoulli mask, −100 labels, ÷t and
  ÷L′ rebalancing, all-ones attention with pads, gradient accumulation scaling,
  resize-embeddings-after-token-adds, slower-than-ARM convergence) →
  `dlm-training-craft` leaf.
- Decoding mechanics (N as inference hyperparameter, remask s/t, low-confidence
  remasking, prompt-never-masked, canvas sizing, stochasticity) →
  `dlm-decoding-craft` leaf.
- Gym mapping (prompt=never-masked context, canvas=edit region, quality@NFE as
  reward component) → gym-router constraints + GATES.md G1b/G2 refinements.
- NCM-as-discrete-diffusion correspondence (level ladder = noising schedule) →
  `ncm-codec-operations` (already noted).
