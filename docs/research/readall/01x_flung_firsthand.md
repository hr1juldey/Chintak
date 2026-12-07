# 01x. FLUNG_LANGUAGE_FLOW_STUDY.md, first-hand (1457 ln, 2026-12-06). Slice 1: L1-260

Tags of the study: [P n] paper text line, [C file:n] released code, [X] computed from cited numbers, [M] ours,
[H] hypothesis, [OWN] the owner's idea. Line refs here (L..) are the study's own lines.

## What FLUNG is (L25-56, L74-160)
- Paper: "Towards Training Your Language Flow Model from Scratch", Abdessaied, Addanki, Sauer, Podell, Rombach,
  Black Forest Labs; arXiv:2612.06003v1, submitted 3 Dec 2026, 21 pages.
- 7.9B parameters (9.032B with embeddings): 34 layers, width 3,584, 56 heads; 231.67M a block; 544.5M
  embedding table; 544.7M output head; 66.08M time-embedding, self-conditioning and flow-map layers.
- Mechanism: every token is a learned point on a sphere of radius c = 1.2; noising slides it along a straight
  line to a fresh Gaussian: x_t = (1 - t) x0 + t eps. A BIDIRECTIONAL transformer reads the noisy points and
  t and gives, per position, a softmax over the 151,936 vocabulary; trained with plain cross-entropy against
  the clean tokens at EVERY noise level (variational flow matching). No mean-squared-error term on embeddings.
- Generation: start from pure noise; the expected clean embedding x_hat0 = sum_v p(v | x_t, t) e(v); velocity
  v = (x_t - x_hat0) / t; integrate t = 1 -> 0; last step argmax. t enters through adaptive layer norm (DiT).
- Semi-autoregressive: blocks of 128 tokens written left to right, conditioned on the clean prefix through a
  K/V cache; the prompt is shifted so the reply starts on a block boundary (first training block has random
  length r ~ U{1..C}).
- Data: about 1T tokens, open-source only: 0.82T pre-training, 200B mid-training, 4.7B supervised. No
  pretrained initialisation except the Qwen3 BPE tokenizer (same vocabulary as our body: vocab.json sha256
  prefix ca10d7e9fb3ed185).
- Post-training: offline DPO (about 1.2M pairs) then online GRPO (prompt pools 435.3k), both with a
  one-readout cross-entropy "energy" in place of the log-likelihood a flow model does not have; code and math
  rewards are unit tests and reference answers, 64k to 129k prompts an environment.
- Distillation: 256 forward passes a block (teacher with guidance) down to 64 or 32 (2 or 4 tokens a forward),
  4.8 and 6.5 with early stopping, within 2 points on every benchmark.
- Release defaults: 64 steps a 128-token block, early stop after 4 unchanged steps, temperature 0.3, top-p 0.9,
  at most 2,048 new tokens, 16,384 context. Only six settings are adjustable.
- Hardware: weights 18,064,204,440 bytes (16.82 GiB bf16): 4.82 GiB over the 12 GB card; on a 24 GB card
  room for about 9,200 tokens of context. No grouped-query attention: K/V cache 487,424 bytes a token (0.465
  GiB per 1,000 tokens); 16,384 tokens = 7.45 GiB.
- Licence CC BY-NC 4.0 (non-commercial): reference only, never body or teacher under the owner's walls.
- Not released: training code, losses, the training attention mask, Self-Flow, data, RL environments,
  evaluation harness, DPO pairs. No quantisation, no vLLM/llama.cpp/GGUF, no FlashAttention, no gradient
  checkpointing, one conversation at a time.
- Stated limitations: semi-AR training packs every document twice (clean copy as context + noisy supervised
  copy: about 2x the compute a supervised token); sampling still denoises fixed-size blocks; 1T tokens is far
  below modern AR models and FLUNG trails OLMo 3 7B on most benchmarks.

## The one real discovery: the input can give the answer away (L203-232)
- Small-scale setup: a 360M DiT, 12 layers, width 768, about 10.5B tokens of FineWeb-Edu, Qwen3 tokenizer.
- Three symptoms, one cause: embedding row norms explode (8.4x); token recovery reaches 0.71 at t = 0.9 on
  almost pure noise and cross-entropy at that level falls from 7.6 to 0.6 nats (little gradient over most of
  the range); sampling locks in early (argmax changes only for t > 0.85).
- Cause: when the carrier of the answer (the token embedding) may grow, inflating row norms raises the
  effective signal-to-noise ratio and makes the noisy input trivially decodable.
- Fix part 1: keep the table learned but rescale every row to the norm of a standard Gaussian sample
  (||x0|| = sqrt(de)); part 2: a free constant c instead of sqrt(de), best c = 1.2 against the "intuitive"
  sqrt(de) = 27.7, and put the training mass where the input no longer decides the answer.

## Decodability boundary (Proposition 1) (L234-260)
- With unit rows behaving as random directions and nearest-vertex decoding, the noisy position alone still
  determines the token for every t below t* and fails above it: t* = 1 / (1 + r*/c),
  r* = sqrt(2 ln|V|) * (1 - 2 ln|V|/de)^(-1/2). Equivalently decoding succeeds when the log-SNR
  lambda_t = 2 ln((1 - t) c / t) exceeds lambda* = 2 ln r*, a threshold that does not depend on c.
- Proof sketch: the true token scores (1 - t) c + t g; the strongest of |V| competitors scores about
  sqrt(2 ln|V| * (t^2 + (1 - t)^2 c^2 / de)); decoding holds while (1 - t) c exceeds that maximum.

## For us, as the study ranks it (L46-53)
(a) the "answer given away" diagnostic on the writer's loss in the span arm (75 to 90% of the units are
outside the span and their answer is in the context; the loss backpropagated is loss_all,
scripts/writer_exp/train.py:160, the span loss is only logged); (b) the variable first block (W1 already has
it in training); (c) unit-test reward environments as the concrete form of the owner's judge; (d) the parts
of the GRPO recipe that transfer to an exact-likelihood writer; (e) the logs to keep from day one.
"Step distillation answers a latency question we do not have."
