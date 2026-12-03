# MoLT study — Mixture-of-Loops Transformer (arXiv:2611.34923)

Studied 2026-12-02. Sources: paper (full text, incl. Appendix B proofs), repo
github.com/hustvl/MoLT, implementation `language_tasks/BlaGPT/bla_gpt/u_molt.py`
(read in full), recipe `configs/umolt_s.json`, and the Softmaxedd explainer video
(transcript cached at ~/.hermes/cache/scratch/molt_transcript.txt).
Authors: Zhu, Wang (lead), Wang (corresponding), Bai, Wang, Bai — HUST + ByteDance
Seed + U Toronto. Released Nov 26 2026. Purpose of this study: rung-2/3 body
decisions and decode-design lessons for Chintak.

## 1. The problem

A looped transformer re-runs a shared layer stack N times ("loops") for
expressivity without new parameters. The standard feedback between loops is the
residual stream: each token's final output vector becomes its input for the next
loop. Two measured defects:

1. Information dilution: everything loop r-1 computed across L layers must be
   squeezed into ONE vector per token before loop r reads it. Intermediate
   results are gone.
2. Sequential waiting: token t's loop-2 input is token t's own loop-1 output, so
   generation must run all N loops per token, serially. 2 loops = 2x decode
   latency (measured: 1,974 ms vs 1,001 ms for the same non-looped model,
   4,096-token prompt + 64 decode steps, S-size, Table 7).

This is exactly the telephone-game framing of the video, and it is exactly the
loop-recurrence family Dory1.0-4B belongs to (residual-state recurrence).

## 2. The three answers

### MoLT-R (expressivity)
Keep loop residual, but let MoLA also read KV directly: current-loop local KV
from earlier layers at the same token, and ALL layers' local KV of the
preceding loop at the same token. Nothing is squeezed; intermediate KV stay
readable with their original projections. Zero added parameters. Still
sequential at inference (N traversals per token). Best quality at 700M
(59.2% 10-task avg vs OLMo3's 56.6%) but no speed win.

### MoLT-KV (efficiency)
Two changes that kill the waiting:
1. Embedding restart: every loop starts from e(x_t), never from the token's own
   previous output. The residual stream no longer carries self-dependence.
2. Strict-prefix memory KV: the preceding loop's normalized output z^{r-1} is
   projected into fresh keys/values (memory KV, separate projections), readable
   ONLY at positions j < t — never at the query's own position t.

Information still flows across loops, but forward along the sequence: token t
cannot read its own last loop, but token t+1 can read token t's. The paper's
classroom metaphor: you cannot read your own notebook from yesterday, but you
can read everyone's notebook seated before you. The waiting disappears because
everything a token needs is already computed.

### U-MoLT (balanced, the headline)
Split the stack: LE-layer MoLT Encoder (loop KV, builds memory) + LD-layer
cross-only MoLT Decoder (predicts). Decoder starts from the raw encoder output,
cross-attends to the normalized encoder output z^r through INDEPENDENT per-layer
KV projections ("re-proj."), never feeds back into the encoder. Because decoder
outputs are outside the feedback path, all intermediate decoder traversals can
be skipped at inference without changing predictions (Proposition 2). This is
the key efficiency unlock: fixed 2-loop U-MoLT already runs only N*LE + LD
blocks instead of N*(LE+LD).

## 3. MoLA — the joint attention

One query, one softmax, over the union of sequence KV (other tokens) and depth
KV (same token, other layers/loops). No gate, no switch: the query alone
decides how much to read from other words vs. its own earlier thoughts. Math is
ordinary attention over a bigger KV set; both source kinds share one
normalization (per-head affine RMS QK norm then RoPE). Cost: depth attention is
O(L_E/T) of sequence attention — negligible at real sequence lengths.

## 4. Loop forcing and MoL decoding

Loop forcing = teacher forcing for loops: each feedback loop trains in parallel
across all positions, conditioned on the PRECEDING loop's strict-prefix memory
(rather than sequentially decoded prefixes). N parallel passes instead of T
sequential steps. Multi-loop loss: weighted per-loop CE (weights 1:1 in the
paper's main ablations; 1:4 leaning on the final loop lowers loop-2 CE
3.279->3.272 while RAISING loop-1 CE 3.306->3.322 — you choose which loop you
care about; Table 3).

MoL decoding: each new token traverses the shared stack ONCE from its
embedding, reads cached prefix memory KV + current-loop local KV, and appends
its own memory KV for later tokens. 64 tokens = 64 traversals, not 128. First
single-traversal scheme that runs a looped transformer BEYOND the training loop
horizon (Proposition 1 + Corollaries 1-2: strictly triangular recurrence,
finite-prefix stabilization at r >= t+2, no contraction assumption needed).

MoL-Hybrid: parallel k-loop prefill (k=1 or 2) fills the memory cache in one
sweep, then single-traversal decoding. Cost: 0.04 PPL vs exact (Table 6).
Endgame: U-MoLT MoL-Hybrid-2 matches non-looped OLMo3 latency at 996.6 vs
1,000.6 ms while reaching 3L/2 blocks of prefix path depth.

The honest cost (Table 11): training U-MoLT costs 2.01x FLOPs / 1.99x wall
clock (219.2 h vs 110.1 h at 700M/400B). The win is TOKEN efficiency (1.7x —
matches OLMo3's 400B loss at 232.8B tokens) and a better final model at equal
tokens, plus inference at non-looped speed. Not cheaper training.

## 5. Results summary

- 400B tokens, OLMo3 pipeline: 700M +2.5 pts 10-task acc (59.1 vs 56.6), all 10
  domains PPL better; 1.5B +1.4 pts; 3B MoE (660M active) +2.1 pts, PPL 13.99
  -> 13.24, ALL 10 tasks improved.
- Qwen3.5-0.8B continued pretraining 100B tokens: U-MoLT adaptation beats plain
  CT on ALL 11 domains, 1.4x token efficiency, +3.15M params (+0.42%). This
  proves the loop-KV interface can be GRAFTED onto an existing pretrained
  backbone — the adaptation path, not just from-scratch.
- Ablation matrix (Table 2, 32 configs): depth sources help monotonically
  (none < own < cross-layer < cross-loop); sparse MoLA placement (alternating
  layers [0,2,4]) beats dense for MoLT-KV; re-proj. decoder beats shared beats
  self in ALL 6 matched triplets (0.014-0.021 CE); best overall = dense
  cross-loop re-proj. 3.273, best speed/quality = sparse cross-layer re-proj.
  3.279 (the released umolt_s.json config).

## 6. The code (u_molt.py, ~400 lines, self-contained)

- `UMoLTConfig`: all paper concepts as fields — loop_kv_layers, mola_layers,
  depth_sources ("full"/"first"), num_loops, loop_loss_weights,
  detach_loop_memory, mola_backend ("auto"/"eager"). Config-truth friendly.
- `_joint_attention`: the eager MoLA kernel — sequence KV [B,Tk,Hkv,D] + depth
  slots [B,Tq,Hkv,D] each; concat logits, ONE softmax, split the output
  weighted sum back. Strict mode = j<t mask; the t=0 empty row is zeroed
  safely. Clean reference implementation of the paper's Eq. (5).
- `MoLA`: GQA + per-head RMS QK norm + RoPE; feedback layers get separate
  memory_k/v projections (the "re-proj." mechanism).
- `MoLTEncoder.forward`: per loop — x from embeddings; each layer computes
  query + own KV from its INPUT (never block output); feedback layers in loop
  r>1 read memory KV projected from z^{r-1} (strict prefix); depth bank stores
  local input KV (never memory KV — noted explicitly in comments).
- `MoLTDecoder`: cross-only, per-layer KV from the normalized encoder source,
  cache-append for recurrence, last_token_only flag (the Proposition-2
  omission).
- `UMoLT.forward_unrolled`: N parallel loops, per-loop CE, weighted loss;
  intermediate decoders skipped when targets is None.
- `recurrent_step` / `forward_recurrent`: token-ordered recurrence for MoL
  decoding — one encoder + one decoder pass per token; boundary memory
  published only AFTER the full encoder pass (prevents same-position feedback).
- Triton fused kernel exists (libs/mola_triton, sm80+, BF16/FP16) with eager
  fallback; RTX 3060 is sm86 — inside the supported range; "auto" falls back
  safely.
- The exact S-size recipe (umolt_s.json): 6+6 layers, 768 hidden, 12/3 GQA,
  sparse [0,2,4], depth full, 2 loops, 1:1 loss, OPEN cross-loop gradients,
  Muon lr 1e-3, batch 512, 5,722 iters = 3B tokens, seed 11, compile on.
  Runs on ONE GPU (torchrun nproc_per_node=1).

## 7. What this means for Chintak

Ranked by directness:

1. **A published critique of Dory's recurrence family.** MoLT's Section 1
   diagnosis — residual-stream loop feedback causes information dilution AND
   forces sequential N-loop inference — is the measured weakness of exactly the
   loop paradigm Dory1.0-4B uses (16-in/40-shared-recurrent/16-out, loop count
   as serving dial). Dory's loops are residual-recurrent. If rung 2 adopts
   Dory as body, its latent quality per loop is bounded by the squeeze; MoLT-KV
   is the alternative topology (KV memory, strict prefix) with single-traversal
   inference. This belongs in the Dec 3-4 bench comparison table.

2. **Chintak is ALREADY a U-MoLT shape.** Frozen trunk (encoder) + 64M head
   reading trunk latents through task_proj (cross-attention decoder, re-proj.)
   with no feedback into the trunk. MoLT's ablations read as direct evidence
   about our own design choices:
   - re-proj. (independent per-decoder-layer projections of the encoder
     output) beat shared by 0.009-0.018 CE in ALL matched triplets. Our single
     task_proj 1536->640 is ONE shared projection; multiple independent views
     of the trunk latents (one per head layer) is a cheap, measured-backed
     upgrade candidate for the head.
   - the prediction/memory decoupling argument (Section 5): layers near the
     prediction head face two competing pressures — collapse toward next-token
     logits vs. preserve clean memory for later readers. Our frozen trunk is
     immune (never trained for prediction through our head), which is a point
     IN FAVOR of the frozen-trunk doctrine we already run.

3. **Loop forcing is the training recipe for any rung-3 looped brain.** The
   natively-looped CfC/rung-3 plan inherits the exact parallelism problem
   (sequential recurrence training is prohibitive); loop forcing supervises
   every loop in parallel from the preceding loop's memory. Also their B.2
   exposure-bias analysis (2-loop training never sees its own recursive
   outputs) is the loop-world twin of our teacher-forced/free-decode gap and
   58/64 first-code deaths — and their medicine (corrupt/shift the memory
   source + supervise all loops + normalization bounding) is the same family
   as pl003's corruption-0.25. Published confirmation that the direction is
   real.

4. **The graft-onto-pretrained-backbone result is the rung-2 precedent.**
   Qwen3.5-0.8B + 3.15M params + 100B tokens → all 11 domains better. The
   U-MoLT adaptation splits an EXISTING 24-layer backbone into 12+12 and loops
   the encoder half. A future rung could do this to our Qwen2.5-Coder-1.5B
   trunk (loop the trunk's layers with KV feedback) WITHOUT training the trunk
   from scratch — though this breaks the frozen-trunk doctrine and would need
   its own bench gate.

5. **S-size economy is our scale.** 113M params, 3B tokens, ONE GPU, 5,722
   iterations, Muon. The code is minimal, self-contained, eager-fallback, and
   the config is one JSON. A MoLA/loop-KV smoke on the 3060 is a weekend-sized
   experiment if rung 3 wants it. Note: MoLT is token-level language modeling,
   not code-edit episode training — the transfer to our setting is the
   experiment, not a given.

6. **Depth-across-tokens, not depth-within-token.** Under MoL decoding the
   causal path depth over earlier tokens grows as (t-j+1)*L blocks — effective
   depth accumulates ALONG the sequence. For our 800-code windows this is a
   different notion of "how deep does the model see": early codes are read
   shallow, late codes deep. Maps to our F3 finding that position 0 is the
   weak spot — in MoL-style recurrence, position 0 is also the emptiest
   (stabilizes at r>=2 from nothing).

## 8. Actions

- Add MoLT row to the Dec 3-4 bench body-comparison table (Dory vs LFM2 vs
  Qwen trunk vs MoLT-style KV-loop adaptation).
- Candidate head upgrade (cheap, pre-registerable): per-layer re-projections
  of trunk latents in the head (multiple independent views), ablation A/B
  against the single shared task_proj. Evidence: Table 2 triplets 21-26.
- Rung-3 note: loop forcing + MoL decoding are the reference recipe for any
  looped brain; u_molt.py is the reference implementation. Licence: there is
  NO licence file in the repository (verified 2026-12-03, see
  lit/molt_code_read.md); code cannot be lifted, only the paper's equations
  reimplemented.
- No code changes to Chintak from this study yet; nothing here unblocks the
  current pl003 run.

Study confidence: high on paper content (full read + proofs); high on code
(u_molt.py full read; Triton kernel not read line-by-line — noted).
