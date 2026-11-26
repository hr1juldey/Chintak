# The surgical architecture — writer + nib (v1, 2026-11-26)

User-corrected design law (2026-11-26, three stacked corrections): the system
is TWO parts, one pen. The 88M NCM stack is the NIB, not the brain.

## 1. The pen

| Part | Metaphor | Implementation |
|---|---|---|
| **Writer (the mind)** | the writer and its mind — Inkling | pretrained code model that CAN code (looped, or a normal FIM coder model). Runs its loops/forward passes over task + code and PREPARES THE CONCEPT: rich projections of what the edit should be. Its AR head is CUT — during generation it never writes autoregressively |
| **Nib** | the writing tip | the NCM head welded where the AR head was: concept codec's 9-level ladder (coarse→fine), level-wise refinement, edit-action head |
| **Ink flow** | the nib's feed | CfC liquid cell (~1–5M): carries the constant-size concept state across loop passes, concept levels, and gym rounds; Δt-gated. A nib, not a mind — correct at this size |
| **Paper** | what pushes back | the gym: execution feedback (tests, dangling edges, rules) = the accept/reject step |

Generation law: knowledge was LEARNED autoregressively (pretraining) but is
USED as pure representation. The only output path is the nib: level-by-level
parallel decode + remasking. No next-token generation anywhere in the loop.

## 2. The surgery ("surgical evolution")

1. Take a pretrained open-weight code model (the writer).
2. Cut the lm_head (AR head). Keep it aside — it becomes the control arm.
3. Weld the nib where the head was: graft = adapter / cross-attention +
   codec machinery + edit-action head + CfC cell.
4. Train ONLY the graft (assemble/fine-tune law). Writer stays frozen
   (LoRA on the writer is a named fallback, never the default).
5. The same trunk with TWO heads = the cleanest paper ablation:
   AR head vs NCM head, identical knowledge, identical conditioning.

## 3. The graft (the real problem — the weld, not the cut)

Speculative-decoding law, remapped: drafter and verifier must share a
tokenizer; writer and nib must share the GRAFT INTERFACE. Options:

- **(a) Token-alignment adapter:** canvas is retokenized into codec space
  (GPT-2, 48-token spans), trunk reads its own tokenizer; align via offset
  mapping. Scar tissue: token boundaries differ, alignment is fuzzy.
- **(b) Fresh codec on the writer's tokenizer:** one tokenization, no
  alignment scar; costs 10–50k updates (the G1a-fail branch, now more central).
- **(c) Cross-attention weld (RECOMMENDED):** the NCM refinement transformer
  cross-attends to the writer's hidden states at canvas-region positions.
  Attention LEARNS the alignment; no offset surgery; the writer exposes
  projections, the nib consumes them — "projections already ready from the
  base model," made literal.

## 4. Conditioning geometry: FIM is the writer's gift

Coder backbones (Qwen2.5-Coder line) are FIM-trained: prefix + suffix +
[canvas] ordering means the writer already knows "complete the middle given
BOTH sides" — exactly the canvas-completion geometry. Non-FIM chat models
(qwen3, gemma4) lack this; do not use them as the surgery subject.

## 5. Writer selection + precision law (locked 2026-11-26)

**Writer: Qwen2.5-Coder-1.5B-Base, bf16, HF weights** (Apache-2.0, FIM-trained,
strongest small coder). Alternatives measured against the criteria (fits 12 GB,
fast, codes well, NOT heavily quantized):

| Model | Verdict |
|---|---|
| **Qwen2.5-Coder-1.5B-Base** | PRIMARY — bf16 3.1 GB, headroom for batches |
| **Qwen2.5-Coder-3B** | stretch arm if 1.5B base benchmark too weak (bf16 6.2 GB, tight) |
| **CodeGemma-2B** | Gemma-family FIM coder, weaker + Gemma license — not primary |
| **LFM2-1.2B** (Liquid) | OPTIONAL second writer later — proves graft is writer-agnostic; not a coder, no FIM |
| **Inkling-2-Mini** | REFERENCE + eval-only — Mini (26.4B) IS the smallest in the lineage; 20 GB NVFP4 won't run on Ampere anyway |
| **ARLoop 140M/370M** | loop-mechanics rehearsal checkpoints (not coders) |
| 7B-class writers | bf16 = 14.1 GB > 12 GB card — only via quantization/offload (rejected); the SAME graft on 7B/14B is the H100 scale-up chapter |

**Precision law (user theory, confirmed):** the writer runs **bf16** — never
quantized in training or benchmarking. Mechanism: quantization noise lands
exactly on the hidden-state projections the nib learns to read (noise-specific
shortcuts); small models degrade more; and a frozen writer needs no optimizer
states, so full width is affordable. fp32 for the writer is waste (2× memory,
zero gain). Trainable graft: fp32 master weights, bf16 compute. Quantization
appears only in human-facing demos, labeled.

**Execution order (user-set, 2026-11-26):**
1. Gym prerequisites FIRST (miner, episodes, G1v audit, probe, MLflow) — CPU.
2. Then pull ONE writer from HF; **benchmark the base as-is** (AR head intact)
   on gym episodes = the control arm.
3. Then cut the head, weld the nib, benchmark again — **the delta is the NCM
   head's value**, which is the target measurement.

## 6. Loops at our scale (poor man's varloop)

Inkling loops 12 shared layers ×3 passes with cross-pass message gates. Our
frozen-writer equivalent: repeat the trunk pass K∈{1,2,3} with the CfC cell
as the cross-pass state carrier (Δt = pass gap) — K becomes the
test-time-compute knob, exactly Inkling's varloop `loop_num_passes`, at our
scale. This is the looping×NCM combination the literature does not have
(user's inkling note §3: the open hypothesis) — tested at G4, gated by
quality-per-FLOP, not vibes.

## 7. Changes to the gate ladder

- **G1a** (unchanged mechanics, repositioned role): measures the XSum codec
  as NIB MATERIAL on code. Fail → fresh code codec (option b), budget
  10–50k updates.
- **G1b** becomes the GRAFT gate: SFT trains adapter + NCM head + cell on
  the frozen writer with the AR head cut.
- **G5** adds the same-trunk ablation: AR head vs NCM head, identical
  conditioning, identical writer — the surgical claim's cleanest evidence.
- **G2** unchanged and MORE meaningful now: it is the accept/reject channel
  (the "verifier") of the speculative-decoding analogy.

## 8. Distance-from-Arian rule (unchanged)

Closed-form CfC cells only in the ink-flow position. No fast-weight
associative memory, no chunked/prefix scans in the carry — that is the
collaborator's LGA-Net territory.
