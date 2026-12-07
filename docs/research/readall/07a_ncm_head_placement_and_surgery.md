# 07a. NCM_HEAD_PLACEMENT.md (249 ln, 2026-12-03) and ARCHITECTURE_SURGERY.md (110 ln, 2026-11-26)

Read first-hand. Line refs = the document's own lines. Tags: [P] NCM paper 2610.14162, [C] NCM repo code,
[M] measured on this machine, [H] hypothesis, [D] owner decision/ruling.

## NCM as a procedure (PLACEMENT L13-45)
- L13-24 [P/C] tokenizer: z = E(x) (embedding lookup, 0 encoder blocks, width 384); GroupNorm + dropout;
  residual levels: u = area_pool(z_rest, l_k); r_k = nearest EMA codebook entry; q = interp(r_k, L) + 3-tap conv
  (blend 0.5); z_hat += q; z_rest -= q. Loss = token CE(decoder(z_hat), x) + 0.25 MSE + MSE (nested dropout).
- L25-33 [P/C] generator trained from scratch on codes: input at level k = area_pool(z_hat after level k-1);
  wte + level encoding + RoPE reset per level; transformer with a block-diagonal mask (level k sees prefix +
  level k only); logits_k = head_k(h[level k]); CE against clean codes, equal weight per code (alpha = 0);
  corruption: inputs built from uniform codes at a rate U(0,1) per sample, level 0 clean;
  AdamW(0.9, 0.95), wd 0.1, clip 1.0, 3e-4 -> 3e-5, warmup 500-1,000, dropout 0.1, BF16.
- L34-39 [C] inference: prefix KV once; for k = 1..K one forward over l_k positions attending to prefix +
  themselves (bidirectional), sample codes; next input = area_pool(z_hat after level k); soft decisions =
  softmax-expected codebook embedding; frozen decoder maps final z_hat to tokens, argmax.
- L41-45 [P] the three things that make it work: conditioning corruption, block-diagonal attention
  (15.41 vs 19.63 Gen-PPL against block-causal), the ELBO form of the loss. Nothing in the generator is
  pretrained; the generator is 88-120M.

## Graft interface (L49-56)
- encoder E -> the body's forward pass over the context (its hidden states are the latents).
- codebooks: coarse levels = grammar vocabularies (tool, file, span); finest level = the body's own embedding
  table. No decoder needed when the finest level is raw token ids [M: D8 53% episode round-trip was the cost
  of a learned codec on code].
- generator -> the nib (10-90M there) cross-attending to body states; level loop -> same, on Dory through the
  loop feedback.

## Measured on the RUNG-1 trunk, Qwen2.5-Coder-1.5B base (L58-75) [M]
- tie_word_embeddings = True; logits = h_final_norm @ E^T to 1.5e-5. The "AR head" is the causal decode loop
  plus {final RMSNorm, embedding table}.
- NCM's tied-distance form over that table starts within KL 0.13 nats of the body's own distribution.
- State norms at the last position: emb 0.7, layer 7: 25, 14: 33, 21: 51, 27: 173, after final norm: 234.
  A head reading raw states sees norm ~200: read with L2 normalisation.
- A 4D attention mask is accepted: bidirectional-within-block changes the block's logits and leaves the prefix
  unchanged (0.0). [H] a causally pretrained body under it is untested.

## RUNG 1 placements (L77-117)
- Placement B (recommended): body processes the context once, states cached; nib = the NCM generator,
  cross-attention to cached body states replaces NCM's prefix attention. Levels (ours): 1 tool (5 entries),
  2 target file, 3 span (start, end), 4 the raw tokens of the edit, parallel within the level.
  Training: all levels in one nib pass, teacher forced, CE per level, corruption on nib inputs only; runs on
  cached states. Inference: K nib passes; soft decisions on levels 1-3, greedy tokens on level 4.
  Cost per turn: one 1.5B forward (cached) + a few ms.
- Placement A: levels in-stream in the body; one body forward per level; the ablation against B.
- Control arm: the base body through its own AR head on the same episodes.

## RUNG 3 looping LLM: Dory 1.0-4B (L119-148) [M, CPU bf16]
- 36 physical modules: 8 input, 20 recurrent, 8 output; n_recurrent_loops is a load-time dial (2 and 3 load);
  72 or 112 unrolled layers.
- Each loop starts from norm(prev loop end) + input_hidden; loop-start norm 2.0 (loop 1), 1.44 (loops 2+);
  loop-end norm 3.72.
- Loop-end states across loops: cosine 1.000, distance 0.08 then 0.03: the loops converge to a fixed point
  when nothing changes between them. "Loop k = level k" needs an injection to differ per loop.
- Per-loop states exposed (output_hidden_states: 77 entries at 3 loops; index 28 = loop 0 end).
- Injection at loop start (pre-hook on the first recurrent module) works: a unit vector at one position moves
  logits by up to 7.2 (logit range -12.6 to 21.2), once per loop.
- AR head DoryLMHead: tied table + per-vocabulary logit_scale; states bounded (final norm 1.00, nGPT sphere).
- Mapping: at the end of loop k the nib reads the state, predicts level k; the embedded codes are upsampled
  and injected at the start of loop k+1: the body's own feedback channel carries the reconstruction.
  One Dory forward with K loops IS the teacher-forced pass over all levels. Injection scale must be tuned [H].
  Open [H]: the body was trained with 2 loops; K = 4 loops is off its training distribution.

## Block-diffusion body (L150-161)
- DiffuCoder type, design only; DiffuCoder is 7B = 14 GB bf16, over the card. Tokens inside a block attend
  bidirectionally and are produced in parallel; blocks are causal on previous blocks: exactly NCM's
  within-level attention. Purest form: the nib predicts each level's codes in parallel from the body's block
  states at the masked step; the body denoises the final block conditioned on the plan codes.
  Cheapest stand-in: the RUNG-1 trunk with a 4D bidirectional-within-block mask [M mechanism works; H quality].

## Nib recipe and sizes (L163-193)
- Loss: CE per level, equal weight per code; mask padded positions; no loss on observation tokens.
- Batch 32-64 on 1-3k trajectories; early stop on the judge gate, never on loss.
- Nib: width 768, 12 heads, ffn 2048, cross-attention to the 1536-d trunk states in every layer.
  nib-S 4 layers = 40M (plumbing proof); nib-L 16 layers = 153.4M (v1 default) [D "use 16 layers to 25"];
  nib-XL 25 layers = 238.3M (scale step). The 233M embedding table is frozen and shared.
- Inference: soft decisions on levels 1-3 (temperature 1.0), greedy on level 4; no repetition penalty
  (it would corrupt repeated code).
- Gate: judge pass rate, paired base vs nib, 3 seeds, 160 episodes, McNemar (PROMOTION_CONTRACT).

## Ledger mapping, element -> old mistake prevented (L195-210)
F1 news-codebook on code (VQ vocabulary domain-locked, 1.5% round-trip) -> no learned codec; D1 codebook
collapse (small batch kills EMA codebooks) -> no EMA codebooks; D2 rare-token tail -> raw tokens at the
finest level; D8 retention 53% -> no codec on the edit text; F17 copier -> level-4 input never contains
level-4 tokens; F19 task-blind trainer -> plan levels depend on the task, zero-task ablation required;
F20 impossible ruler (exact-800-code metric) -> per-level top-1 + free-run + judge; F22 freebie mask ->
loss only on plan/action positions; pl001/pl006 token-level loss on reassembled code -> CE on the
judge-verified action sequence; fresh head loses the prior (16.8M head 60.5 vs 66.0) -> tied distance head;
seam norm explosion -> L2 read; exposure bias -> corruption + soft decisions.

## Probes and order (L212-249)
- V6 grammar parse; V7 base zero-shot tool-call rate; V8 cached-state nib vs in-stream; V9 4D mask quality;
  V10 Dory injection scale sweep, loops-as-levels with 2 and 4 loops; V11 collapse alarms.
- Order [D "we test on small nib and then scale fast"]: nib-S plumbing -> nib-L v1 (3 seeds, 160 episodes vs
  base) -> nib-XL -> the looped body -> RL after SFT.
- Stop rules: V6 below 95% changes the levels; zero accepted edits after SFT means the graft is wrong;
  nib not above base on any seed means the rung-1 memo, not a scale-up.

## ARCHITECTURE_SURGERY.md: two parts, one pen (L1-17) [D 2026-11-26, three stacked corrections]
- Writer (the mind): a pretrained code model (looped, or a normal FIM coder); runs its loops over task + code
  and PREPARES THE CONCEPT; its AR head is cut during generation (the 11-26 law; later revised: see the
  product writer note, body's own upper stack + output layer).
- Nib (the writing tip): the NCM head welded where the AR head was: coarse -> fine ladder, level-wise
  refinement, edit-action head.
- Ink flow: a CfC liquid cell (~1-5M) carrying a constant-size concept state across loop passes, concept
  levels and gym rounds; dt-gated.
- Paper: the gym (tests, dangling edges, rules) = the accept/reject step.
- Generation law (L15-17): knowledge learned autoregressively, used as pure representation; the only output
  path is the nib: level-by-level parallel decode + remasking; no next-token generation anywhere in the loop.
- Surgery (L19-28): take the writer; cut lm_head (it becomes the control arm); weld the nib; train only the
  graft (LoRA on the writer a named fallback, never the default); same trunk two heads = the clean ablation.
- Graft options (L30-44): (a) token-alignment adapter (fuzzy boundaries), (b) fresh codec on the writer's
  tokenizer (10-50k updates), (c) cross-attention weld, recommended: attention learns the alignment.
- FIM is the writer's gift (L46-51): Qwen2.5-Coder is FIM-trained: complete the middle given both sides.
- Writer selection (L53-75) [D locked 2026-11-26]: Qwen2.5-Coder-1.5B-Base bf16 3.1 GB primary; 3B stretch
  (6.2 GB, tight); CodeGemma-2B weaker; LFM2-1.2B optional second writer (writer-agnostic proof);
  Inkling-2-Mini 26.4B reference only; ARLoop 140M/370M loop-mechanics rehearsal; 7B-class 14.1 GB rejected.
  Precision law: bf16 never quantized (quantization noise lands on the projections the nib reads).
- Loops at our scale (L84-92): repeat the trunk pass K in {1,2,3} with the CfC cell as the cross-pass state
  carrier; K is the test-time-compute knob (Inkling: 12 shared layers x 3 passes with cross-pass message
  gates). "This is the looping x NCM combination the literature does not have" (the open hypothesis), tested
  at G4, gated by quality-per-FLOP.
- Gates (L94-104): G1a codec as nib material; G1b the graft gate; G5 same-trunk ablation AR head vs NCM head;
  G2 the accept/reject channel.
- L106-110: closed-form CfC cells only in the ink-flow position; no fast-weight associative memory, no
  chunked/prefix scans (the collaborator's LGA-Net territory).
