# 01x. FLUNG study first-hand. Slice 3: L541-840 (post-training recipe, training settings)

## Order and data (L562-603)
- Order: SFT -> guidance distillation -> flow-map distillation -> DPO -> GRPO.
- Table 9, DPO pairs (1,201k in total): code and math 453k (function completion 44.5k and function synthesis
  239k, signal = unit tests in a sandbox; grade-school math 48.6k and competition math 121k, reference answer);
  chat 748k (general chat 495k by LLM judge; safety 27.0k; factual QA 189k; fictitious entity 27.6k and false
  premise 9.3k).
- Table 10, RL environments (pool 435.3k prompts; code and math pools 321k; judge Qwen3.5-122B-A10B):
  function completion: reward = fraction of passing unit tests, 64k prompts, max 512 tokens, KL weight 0.1,
  t_min 0.7; function synthesis: 64k, 256 tokens, 0.1, 0.7; grade-school math: 64k; competition math: 129k;
  general chat 72k; factual QA 13.5k (+-1, 0 for abstaining); fictitious entity 6.7k; false premise 2.5k;
  instruction following 19.6k (0.7 x satisfied constraints + 0.3 x judge).
- PopQA: abstention training cut wrong answers from 85.1% to 18.1%.

## Distillation (L605-629)
- Guidance distillation: the SFT teacher samples with self-conditioning guidance (scale 1.5), 128 steps a
  128-token block at two forwards a step = 256 forwards a block; the student reproduces the self-conditioned
  prediction in ONE forward and matches the teacher within seed noise on math and code.
- Flow-map distillation: a second student is trained to jump between distant nodes of the teacher's trajectory
  (KL against the teacher's prediction at its last step into the target time). Keeps most quality at 64 steps.
  "Up to 13x": 256 forwards a block down to 19.7 (32 steps with early stopping).

## DPO (L631-699)
- Pairs from the distilled model at 32 steps a block. Code: y_w passes all unit tests; y_l is the failing
  sample with the highest test-pass fraction. Decontaminated by exact and n-gram overlap, MinHash, code-
  assertion matching, dense retrieval.
- The flow model has no tractable log-likelihood: log pi(y) is replaced by minus a one-readout cross-entropy
  "energy" at a forward-noised state, summing log p over the block's positions. ONE (t, eps) draw a prompt is
  reused for policy and reference and for both answers, "so that the noise of the single draw cancels in their
  differences". t is drawn at or above t_min "to stay above the decodability boundary below which the noisy
  state alone determines each token and the energy carries no signal".
- Loss: -log sigmoid(beta * [delta(y_w) - delta(y_l)]) + lambda * E(y_w); "the anchor loss [is] necessary to
  stabilize DPO and avoid the likelihood displacement failure".
- Two DPO models (general: batch 1,024, lambda 0.3; chat: batch 128, lambda 0.15), averaged uniformly;
  AdamW lr 1e-6, t_min 0.4 on a 64-step linear grid; all parameters but the token embeddings.
- Offline RL raised the code/math mean from 41.4 to 50.8.

## GRPO (L701-743)
- Online because DPO pairs go stale as the policy drifts. Loss: (1/N) sum_i [ A_i E(y_i) + eta * k(-delta(y_i)) ]
  with k(d) = e^d - d - 1 (the k3 KL estimator): "the one-step estimate of d1 adapted to a flow model", more
  stable and easier to tune than Flow-GRPO (which uses the per-step likelihood of an equivalent SDE sampler).
- With one optimizer step per batch of rollouts the importance ratio is 1: GRPO's clipping is inactive.
- Algorithm step: 512 prompts in total over environments; G = 8 rollouts a prompt (32-step SDE sampler);
  degenerate answers get the lowest reward; advantage group-normalised, 0 when sigma <= 1e-6; grid index and
  noise drawn per block, shared within the group and between policy and reference; one AdamW step.
- Training: policy and frozen reference from the DPO model; token embeddings frozen; lr 2e-6; 1,000 steps;
  last checkpoint, no selection; 512 x 8 x 1,000 = 4,096,000 rollouts. Factual anchor 0.2 on positive-advantage
  correct rollouts.

## Training settings (L772-818)
- Table 3: small-scale 12 x 768 (about 360M); 8B = 34 x 3,584, 56 heads. Block size C: none (full sequence)
  / 32 with variable first block / 32 / 128. Positions a sequence (clean + noisy copy): 2,048 / 4,096 /
  10,240 / 16,384. Budget: 10.5B / 0.82T / 200B / 4.7B supervised tokens. LR: 3e-4 WSD / 3e-4 WSD /
  1.5e-4 -> 0 linear / 2e-5 WSD. EMA decay 0.999 / 0.9999 / 0.9999 / 0.999. Self-conditioning p = 0.5 in every
  stage. Self-Flow: ablated / on / off / off. AdamW (0.9, 0.95), wd 0.1, clip 1.0.
- Pre-training: 500k steps on 0.82T tokens (about 1.64M tokens a step), blocks of 32, sequences up to 2,048
  tokens; mid-training at 5,120 tokens for 200B (Dolmino mix with replay); SFT from the mid-trained checkpoint.
- Table 4, pre-training mixture: web 63%, code 25%, math 12%.
