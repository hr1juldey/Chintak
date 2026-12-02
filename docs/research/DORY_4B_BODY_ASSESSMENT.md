# Dory 4B as Chintak Body — Feasibility Assessment

**Date:** 2026-12-02 (research session, GPU busy with pl003)
**Question (owner):** how to run Dory 4B at full precision with this training, so the body can later be replaced with a Dory body. Not an autoregressive head — Dory as the body.
**Status:** research only. No code, no GPU work, no downloads yet. pl003 untouched.

## What Dory is (verified from primary sources)

**NVIDIA Nemotron Labs Dory1.0-4B** — released 2026-10-16, paper arXiv:2611.03998,
HF `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16`.

- **Looped (latent-recurrent) normalized-GPT (nGPT).** NOT a diffusion LM; it generates
  left-to-right, but the middle of the network is a shared recurrent block applied
  L times — extra compute per token goes into LATENT space, not longer outputs.
- **72 physical layers** (16 input + 40 shared recurrent + 16 output; each layer is
  one mixer: attention at even indices, MLP at odd). Effective depth at inference:
  72 (L=1), 112 (L=2), 192 (L=4). Same checkpoint, loop count is a serving dial.
- Config (from repo config.json): `hidden_size 2560`, `vocab_size 131072`,
  `head_dim 256`, `16 Q / 4 KV` GQA, `intermediate 7168`, SWA window 1024 with 3:1
  sliding:full interleaving (RoPE theta 10K SWA / 10M full), `tie_word_embeddings false`,
  dtype bfloat16, `n_recurrent_loops 2` default, `recurrent_kv_cache_mode per_loop`.
- Pretrained 6T tokens (first 4.5T in NVFP4, then 1.5T BF16 WITH loop training +
  truncated backprop), +300B context extension to 256K. SFT + GRPO RLVR.
- English; 43 programming languages in pretraining mix.
- **License OpenMDW-1.1 — commercial use allowed.**

## Benchmarks (NVIDIA harness, from the model card)

| Benchmark | L=1 | L=2 | L=4 | Qwen3.5-4B | Qwen3.5-9B | Gemma4-26B-A4B |
|---|---|---|---|---|---|---|
| SWE-bench Verified | 50.3 | 59.5 | **61.8** | 54.7 | 61.0 | 57.4 |
| SciCode | 27.3 | 34.94 | 35.11 | 25.82 | 28.21 | 40.32 |
| Terminal-Bench 2.1 | 12.5 | 18.1 | 22.2 | 15 | 24 | 35 |
| IFBench | 74.29 | 77.94 | 79 | 53.83 | 59 | 77.89 |

**61.8 SWE-bench at 4B beats Qwen3.5-9B (61.0)** — the best intelligence-density-per-
parameter answer found to date for the owner's 2026-11-29 directive (max intelligence
density trunk for SWE-bench-class competitions).

## How to run it on this machine (verified)

- **We already have the runtime:** Chintak venv transformers **5.24.1** —
  `from transformers import DoryForCausalLM` imports clean (verified 2026-12-02).
  Dory merged into transformers main 2026-11-19; 5.24.1 postdates it. No install needed.
- **Full precision = BF16.** That is the native unquantized checkpoint (training itself
  continued in BF16). MXFP8/NVFP4/GGUF-Q5_K_M are post-training quantizations —
  excluded by the owner's full-precision requirement (and precision law for the writer path).
  FP32 would be ~16 GB of weights: does not fit, and is not the checkpoint's precision.
- **VRAM math (RTX 3060, 12,288 MiB):** BF16 weights ~7.5–8.0 GB → **fits ALONE with
  ~3–4 GB headroom** (64M head fp32 ~0.26 GB + VQVAE ~0.17 GB + activations + GQA KV
  (~0.1–0.25 GB at 1.6–2k ctx, halved in `last_loop` mode) all fit in the remainder).
  **Cannot co-reside with pl003** (training currently holds ~8.7 GB). Timing: after
  pl003 finishes (~20:30 tonight) or CPU-only wiring meanwhile (62 GB RAM holds the
  8 GB of weights easily; forward speed minutes/seq — wiring/smoke only, not caching).
- **Hidden states:** the transformers path exposes `output_hidden_states=True` — this
  is the path the graft needs. vLLM (PR #60149, unreleased) and llama.cpp (PR #30306,
  pinned commit, GGUF-only) serve text, not latents — irrelevant for the body role.
- **Caveat (measured nowhere yet):** NVIDIA's validated hardware list is Hopper/
  Blackwell. Ampere (our GA106) runs BF16 PyTorch fine in principle, but the nGPT
  fused Triton normalization kernels on SM 8.6 are UNVALIDATED — first GPU session
  must be an instrumented smoke (forward, hidden-state shape check, s/forward at
  L∈{1,2,4}, VRAM read) before any plan depends on it. Launch-telemetry discipline.

## What changes for the graft (body swap: Qwen trunk → Dory trunk)

PROVEN vs HYPOTHESIS split:

**Proven (from config/paper):**
1. `task_proj` input contract changes 1536 → **2560** (Qwen hidden 1536, Dory 2560).
   Head reshape; fresh training — pl003 head weights do NOT transfer.
2. Tokenizer changes (Qwen ~151k vocab → Dory 131,072): all task/ctx text re-encodes;
   the trunk-latent cache for 17,784 episodes must be rebuilt from scratch (one-time
   GPU cost — rough estimate hours at L=2 on the 3060; NOT measured, budget a smoke
   first).
3. nGPT hidden geometry: nGPT normalizes representations (sphere), no final norm
   before the LM head, per-vocabulary logit scales. Latents the head cross-attends
   to are bounded-magnitude — a fundamentally different distribution than Qwen's
   unbounded ones. Reinforces fresh-head training.
4. Loop count is a free serving dial on the SAME frozen weights (L=1 fast … L=4 deep);
   `recurrent_kv_cache_mode last_loop` halves KV with near-unchanged accuracy per the
   paper.
5. One-writer doctrine unaffected: Dory replaces the frozen BODY only; NCM head
   stays the sole production writer ("body is replaceable, head is not" — owner
   ruling 2026-11-30).

**Hypothesis (needs a pre-registered measurement):**
- Whether deeper loops give the HEAD better latents. The 61.8 SWE-bench number is the
  AR-mouth benchmark; latent quality for a graft at L∈{1,2,4} is unmeasured anywhere.
  First experiment after any body swap: same probe suite (first_code needle) across
  loop counts.
- Whether looped latents help a diffusion head at all — this is rung-3's core bet
  (looped brain + NCM head), now testable at 4B instead of waiting for a 26B looped
  model. The ladder's rung-3 concept can be pulled forward cheaply.

## Position in the campaign

- Rung 3 definition ("natively LOOPED transformer brain + NCM head") — Dory is a
  looped transformer brain at 4B. It lets rung 3's concept be measured at rung-2 cost.
- User's two-arm rung-2 race (Qwen2.5-Coder-3B vs LFM2-2.6B) stands as planned; Dory
  is a THIRD candidate body — decision belongs at the Dec 3–4 bench with the promotion
  contract, not before.
- Sequencing law: pl003 finishes ~20:30 tonight; kill gate ~14:45. Nothing GPU-touching
  before then. First Dory GPU contact = after pl003 completes (or at the bench).

## Sources

- HF model card: https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16
- config.json (raw, fetched 2026-12-02): hidden/vocab/layer facts above
- Paper: https://arxiv.org/html/2611.03998v1 (architecture, loop training, TBPTL, benchmarks)
- transformers docs (merged 2026-11-19): https://huggingface.co/docs/transformers/model_doc/dory
- Local verification: `uv run python -c "from transformers import DoryForCausalLM"` — OK on 5.24.1
- Ecosystem notes: vLLM PR 60149, llama.cpp PR 30306 (both unreleased; not needed for the graft path)

## Local receipt — 2026-12-02 22:58 (weights on disk, CPU-verified)

- `hf download nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16` rc=0 in 10 min;
  snapshot `ee517dd388a9b348890ae1e00dacc5eb4d0c750d`; `model.safetensors`
  = 7,950,515,472 bytes (7.95 GB), Xet-backed (blob symlinked into
  `hub/blobs/`, so `du` of the model dir under-reports — follow links).
- config.json measured: hidden 2560, 72 layers = 16 input + 40 recurrent +
  16 output, `n_recurrent_loops` 2, `recurrent_kv_cache_mode` per_loop,
  16 heads / 4 KV heads, head_dim 256, intermediate 7168, vocab 131072,
  bf16, max_position 262,144, **sliding_window 1024**.
- Graft-relevant: the sliding window means latents for positions beyond
  1024 tokens attend only to the trailing 1024 — the trunk input contract
  (task text + context, currently ~1,050 tokens on the Qwen path) must
  either fit inside the window or be chunked; decide at the instrumented
  smoke by measuring latents at the graft socket with and without overflow.
- `from transformers import DoryForCausalLM` OK on 5.24.1; tokenizer
  (TokenizersBackend) loads in 0.5 s, vocab 131,072.
- Still unvalidated: GPU forward on Ampere (sm86) — instrumented smoke
  only after the pl005 run frees the card; body stays frozen (doctrine).
