# DLM course study notes — batch 2: the ARM baseline (L6–L9)

## L6 — Why AR is not sacred
- ARM = next-token prediction: predict one token, append it, predict the next.
- The founding argument (Karpathy + LLaDA authors): AR is just ONE approach that
  works; it is not what makes a language model a language model. The goal is the
  same probabilistic one — approximate the true distribution and sample.
- **AR's two structural flaws:**
  1. Slow inference — one token per forward pass; for the same amount of text,
     diffusion decoded in 14 iterations vs AR's 75.
  2. **Reversal curse** — "Tom Cruise's mother is Mary Lee" is learnable, but
     "Mary Lee's son is Tom Cruise" is not, because AR only ever conditions
     left→right. Unidirectional = no reverse reasoning.

## L7 — Architecture preview + the course's dataset
- **dLM = 80% ARM architecture + the three diffusion characteristics.** The
  transformer body is shared; the changes are concentrated in input/output/loss
  and the attention mask.
- Course dataset: **TinyStories** (2M stories, 3–4-year-old vocabulary) — same
  dataset family as one of the NCM checkpoints we already downloaded.
- Data construction: chop into context-size blocks; target = input shifted right
  by one; one block = many prediction tasks at once; batches → loss → update;
  2–3 epochs on big data.

## L8 — Input stage + transformer block anatomy
- Three stages: **input / processor / output** — and "when we look at diffusion
  language models, there are changes in ALL THREE stages" (bookmark for L12+).
- Input: tokens → IDs → token embeddings (V×d matrix) + position embeddings
  (context_len×d matrix), added element-wise.
- Transformer block: LayerNorm → (masked) multi-head attention → dropout →
  LayerNorm → feed-forward → dropout, with residual shortcuts.
- **The one structural swap: causal mask → full bidirectional attention.**
  Everything else in the body is shared.

## L9 — Attention, the part that matters for dLMs
- Q = XW_Q, K = XW_K, V = XW_V (all trainable). Scores = QKᵀ (T×T); scale by
  √d_k; softmax per row → weights sum to 1; context = weights·V (weighted sum of
  value vectors — each token's output now encodes its neighbors).
- Causal attention = zero the upper triangle (no peeking at the future) —
  necessary ONLY because of next-token training.
- **In a dLM there is no causal mask: diffusion models are bidirectional, every
  token sees the whole sequence.** Multi-head = split QKV across heads, each head
  a different relational perspective, pooled.

## How this lands on Chintak
1. **The reversal-curse argument IS the argument for diff-based editing.** A code
   diff depends on what comes before AND after the hunk; an AR editor generates
   the diff left-to-right and can never look ahead to the surrounding context
   after the insertion point. Bidirectional attention (dLM) sees the whole file
   at once. The user's "no autoregressive" rule is theoretically grounded, not
   just preference.
2. The three-stage framing (input/processor/output) tells us exactly WHERE our
   liquid cell grafts: the processor's cross-level carry, plus the output head.
3. ~~TinyStories starter template~~ CORRECTED (user directive 2026-11-26):
   TinyStories = G0-class smoke/sanity anchor ONLY, never training data —
   stories ≠ code. Training data = mined git history of mature pre-LLM repos
   (see LNCM DATA LAW + docs/design/GYM_DESIGN.md). The NCM TinyStories
   checkpoint remains useful as a bit-faithful G0 reference, nothing more.
4. NCM's 9-level ladder rides the same bidirectional body — level k's codes are
   denoised conditioned on ALL of level k+1's prefix tokens (both directions),
   which is why it is a diffusion-family model, not an AR model.

Next: L10–L11 (output + loss blocks, pre-training code) then L12 (the noising
schedule — where diffusion language modeling actually begins).
