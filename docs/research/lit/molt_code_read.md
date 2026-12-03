# MoLT code read (hustvl/MoLT @ 0e84679, 2026-12-01)

Read 2026-12-03, first-hand, from a full clone at `cache/molt_repo`.
MoLT-specific code in the repository is exactly six files; everything else
(117k lines) is the upstream BlaGPT research tree, untouched
(`UMOLT_UPSTREAM.json`: erogol/BlaGPT @ f89d38c, "additive U-MoLT files
only"). Read in full: `bla_gpt/u_molt.py` (487 ln), `libs/mola_triton/__init__.py`
(191 ln), `tests/test_mola_triton.py` (76 ln), `README_UMOLT.md` (139 ln),
`configs/umolt_s.json`, root README (MoLT parts). Not read: the BlaGPT
trainer/data/optimizer library the model plugs into.

## 1. What is released, and what is not

Released: U-MoLT only (the balanced variant), its Triton MoLA kernel, the
S-size recipe for paper Table 2 method (26), two CUDA tests.
NOT released (README TODO unchecked): MoLT-R, MoLT-KV, MoL-Hybrid decoding,
the 700M/1.5B/3B-MoE pretraining recipes, and the Qwen3.5-0.8B graft code.
No checkpoints anywhere. No licence file at root or in BlaGPT/ (the earlier
memo said "MIT unstated": there is no statement at all). Code cannot be
lifted; only the paper's equations can be reimplemented.
Scope: token-level LM on FineWeb through BlaGPT's loader (targets pre-shifted,
-1 ignore). Nothing about code, tools, agents, or pretrained bodies.

## 2. Verified mechanics (u_molt.py)

Encoder, loop r (`MoLTEncoder.forward`, :287-314):
- x restarts from `embed_tokens(input_ids)` every loop; depth bank is empty.
- Each layer: `q, own = query(attn_input), project_kv(attn_input)` where
  attn_input is the pre-normed x. KV is computed from the layer INPUT, never
  the block output; `bank.append(own)` always (:313).
- Feedback layers (`loop_kv_layers`): in loop 1 (`memory is None`) the
  sequence is their own local KV with `strict=True`, i.e. j < t. In loops
  r > 1 the sequence is `project_memory(memory)`, memory = previous loop's
  `boundary_norm(x)` = `source`, with dedicated `memory_k_proj/memory_v_proj`
  and `memory_k_norm` (:223-227), still strict j < t. So a feedback layer
  NEVER attends to its own position's keys; the token's own information
  reaches it only through the residual path and its depth slot.
- MoLA readers (`mola_layers`): depth = `bank + [own]` for feedback layers
  (own slot added because the sequence is strict), `list(bank)` for ordinary
  readers (own already on the sequence diagonal). `depth_sources="first"`
  reads writer 0 only.
- Returns `(x, boundary_norm(x))`.

Decoder (`MoLTDecoder.forward`, :325-334): starts from the raw encoder x,
cross-attends to the normalized source with `j <= t`, computes its OWN KV
projection of the source per layer (:329: the "re-proj." that beat shared
in every matched triplet), no self-attention, no depth bank, no feedback
into the encoder. `last_token_only` computes one query.

Joint attention (`_joint_attention`, :169-196): one softmax over
[sequence logits; depth logits]; fully masked rows are zeroed; depth
slots stacked per position. GQA by repeat_interleave.

Training (`forward_unrolled`, :371-403): N parallel loops over the full
sequence; per loop a decoder pass and CE (sum/non-ignored); train loss =
sum(w_r CE_r)/sum(w); eval loss = last-loop CE. `detach_loop_memory`
detaches only the cross-loop source (default True; config (26) sets False).
`num_eval_loops` is a separate dial from `num_loops`. Intermediate decoders
are skipped when targets is None (the Proposition-2 omission).

MoL decoding (`recurrent_step`, :415-433): one token = one encoder + one
decoder pass. Feedback layers read `cache[i]` = memory KV of previous
tokens; the current token's memory KV is published only AFTER the whole
encoder pass (:428-430), preventing same-position feedback. Depth bank
lives only within the current token. README states plainly: token-ordered
recurrence "generally does not equal fixed two-loop unrolling"; do not use
equality as a correctness criterion. `generate` has schedules
"unrolled" (recompute) and "recurrent".

## 3. The recipe (configs/umolt_s.json = Table 2 method (26))

6+6 layers, hidden 768, 12/3 GQA, ffn 2048, block 1024, RoPE 1e4, QK-norm,
pre-norm, tied embeddings. `loop_kv_layers=[0,2,4]`, `mola_layers=[0,2,4]`,
`depth_sources=full`, `num_loops=2`, `num_eval_loops=2`,
`loop_loss_weights=[1,1]` (code default is [1,2]), `detach_loop_memory=false`,
`mola_backend=auto`. Muon lr 1e-3, momentum 0.95, nesterov, ns 5, wd 0;
batch 512 (device 32), 5,722 iterations = 3B tokens, warmup 250, warmdown
2,000, val 10.5M tokens every 125 iters, seed 11, compile on. One GPU via
torchrun nproc_per_node=1. Data: FineWeb10B binary shards (not included).

## 4. The Triton kernel (libs/mola_triton), read line by line

FlashAttention (`_scaled_dot_product_flash_attention`, causal) does the
sequence part. `_depth_merge_fwd` merges the depth slots into the SAME
softmax with the online-max update (m_new = max(m, score); acc, o rescaled;
stores joint LSE). `_depth_merge_bwd` computes depth gradients from the joint
LSE (prob = exp(qk - lse); d_score = prob (do.v - delta)) and runs
FlashAttention's backward with the JOINT output and LSE so the sequence
gradients also use the shared softmax; dq = dq_seq + dq_depth. Strict mode:
the first query attends to depth slots only (eager); the rest shift Q by one
position so strict prefix becomes ordinary causal over k[:, :-1].
Gate (`can_use_flash_mola`): sm >= 8.0, fp16/bf16, head_dim in
{8,16,32,64,128}, GQA group in {1,2,4,8,16,32}, aligned T, CUDA only; else
eager. RTX 3060 (sm86) qualifies. Test tolerances: forward and all
gradients within 1% relative norm of eager; logits atol 0.015 / rtol 0.02;
memory_k_proj gradient within 4%. Recurrent inference always eager.

## 5. Deltas against the earlier memo (MOLT_STUDY.md)

- Memo: "u_molt.py ~400 lines, Triton kernel not read line-by-line."
  Now: 487 lines, kernel read.
- Memo did not state that loop-1 feedback layers are strict-prefix on their
  OWN local KV (not just loops > 1 on memory). Verified above.
- Memo presented MoL decoding via the paper's Proposition 1; the code's own
  README says the recurrent interface is not equal to fixed unrolling.
  Treat MoL decoding as an approximation with a paper-side stability
  argument, not an identity.
- Memo: "MIT-license unstated". Verified: no licence text exists.
- New recipe numbers: warmup 250, warmdown 2,000, device batch 32, ffn 2048,
  Muon wd 0, momentum 0.95, ns 5; `num_eval_loops` dial.

## 6. What this means for the NCM head placement

- MoLT's diagnosis is the mechanism my Dory probe measured today: residual
  feedback between loops converges (cos 1.000 between loop-end states).
  MoLT-KV's answer is to forbid same-position reads across loops (j < t) and
  restart from embeddings each loop.
- NCM needs the opposite channel: level k at position i reads the coarser
  levels AT position i (same-position, cumulative). That is U-MoLT's
  decoder channel (cross-only, j <= t, per-layer re-projections of the
  normalized source), not its encoder channel. So an NCM nib on a looped
  body is structurally U-MoLT's decoder; the loop-KV encoder is the body.
  Placement B in NCM_HEAD_PLACEMENT.md is this shape with a frozen trunk
  as the encoder.
- Per-layer independent KV projections of the body states in the nib
  (one projection per nib layer) instead of one shared task_proj: the
  ablation evidence is paper Table 2; the code shows the exact form
  (one `project_kv(source)` call per decoder layer, :329).
- Nothing here trains a head on a frozen pretrained body; that step
  remains ours. The graft precedent (Qwen3.5-0.8B) is paper-only.
