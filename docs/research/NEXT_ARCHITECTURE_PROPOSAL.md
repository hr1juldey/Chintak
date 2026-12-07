# 13. THE PROPOSAL, closed to the shape (owner's rule, 7 Dec 2026: "matrix dimensions have to be coherent,
# weight transfers and projection transfers have to make sense; don't Frankenstein a small head into a big
# body with asymmetric hands"). Every number below is computed in 12_dimensions.txt (2 FLOP a multiply-add,
# 8 TFLOP/s prior from END_PRODUCT_PATH, to be measured) or measured and named.

## 0. The rule
- One state width wherever a transformer lives: the body's 1,536. The codebook's 384 is touched only by two
  small projections (one in, one out per level). Every borrowed weight is an exact body tensor: never sliced,
  never resized, never re-widened.

## 1. Parts, shapes, and where each weight comes from
| part | shape | weights | trained? |
|---|---|---|---|
| body (Qwen2.5-Coder-1.5B base) | 28 layers x 1,536; 12 heads x 128; 2 KV heads; inner 8,960; 46.798M a layer; embedding 151,936 x 1,536 tied to the output layer; 1,543.7M | pretrained | frozen (LoRA r = 64 on the top 12 layers optional: 31.7M) |
| codebook v2 | 48 levels x 4,096 codes x 384 = 75.50M; readout 10 layers x 384; output layer 384 x 151,936 = 58.34M; 230.39M | ours, measured | frozen |
| recon_proj | Linear 384 -> 1,536, no bias: 0.59M | fresh | yes |
| level embedding | 48 x 1,536 = 0.074M, initialised from the body's own row for `<|fim_middle|>` | fresh | yes |
| code head, one a level | Linear 1,536 -> 384 (no bias) + bias[4096] + log temperature[1]; distance logits s = (2 z E_k^T - ||E_k||^2) / d_scale; 48 x 593,921 = 28.51M | fresh; E_k is the codebook's own table | yes |
| token head | the body's output layer: h_final_norm @ E^T (151,936) | the body's | no |
| plan: tool | 1,536 -> 4 over the body's final state at the last context position: 6,148 | fresh | yes |
| plan: file, span start | one bilinear pointer 1,536 x 1,536 = 2.36M shared; query the body's final state at the last context position; keys the body's own states at the candidates | fresh | yes |
| plan: span end | the same matrix and the same keys; its QUERY is the body's state at the span's START (the teacher's in training, the predicted at inference), a value read from the page; 0 new weights (section 10) | the same | yes |
New weights in all: 29.17M + 2.36M + 6,148 = 31.5M. Nothing else is added.

## 2. The three projections and why each is the size it is
- IN, 384 -> 1,536: the cumulative reconstruction z_hat (1,024 x 384) is area-pooled to level k's L_k units
  (the codebook's own pooling, quant.py:399), so the writer reads exactly what the readout reads.
- OUT, 1,536 -> 384 a level: puts the body's state into the codebook's metric space; the distance form is
  the inverse of the quantiser's argmin (next_concept.py:9-34); measured on this body: the tied-distance
  form over the body's own table starts within 0.13 nats of the body's distribution (NCM_HEAD_PLACEMENT).
- TOKEN: none. The body's final state already feeds its own output layer.

## 3. The passes (inference)
1. Tokens in: issue text + three-tier context (global, regional, local) + the target page with the span
   marked by the body's own `<|fim_prefix|>`, `<|fim_suffix|>`, `<|fim_middle|>`. One body forward; K/V
   cached for all 28 layers (112 MiB at 4,096 tokens).
2. Plan: tool (4-way), file (pointer), span start (pointer), span end (pointer whose query is the
   state at the predicted start; section 10). The span's length is now fixed.
3. Encode the page as it stands: the codebook's own codes for all 48 levels (given codes).
4. For k = 1..48: build L_k unit tokens: recon_proj(pool(z_hat after level k-1)) + level_k; RoPE position
   = T + the first token the unit covers; attention: all context, bidirectional within the level (a 4D
   mask; mechanism measured to work on this body, quality untested: probe V9). One body pass per level.
   At level k the units covering the span are AUTHORED; the other units are GIVEN (the file's own codes).
   Output: code logits over 4,096 a unit (code head) and the body's own token logits (token head).
5. Readout: the codebook's decoder turns the page's z_hat into 1,024 tokens in one pass (17 ms).
6. Correction loop (the owner's, 5 Dec): check by the readout's doubt, the body's score of each name, a
   linter, the tests; rewrite only suspect positions through the token head; loop; never guess silently.
7. Splice the span into the file; run the tests; a failure re-enters step 1 with the output as evidence.

## 4. Costs (computed; seconds at 8 TFLOP/s)
| passes | FLOP a unit | span 49 tok (1,096 units) | span 171 tok (3,651 units) | whole page (21,493 units) |
|---|---|---|---|---|
| A from-scratch writer 768 x 12 (coded as W1) | 226 MF | 0.03 s | 0.10 s | 0.61 s |
| G body layers 25-28, a copy | 475 MF | 0.07 s | 0.22 s | 1.28 s |
| G body layers 17-28, a copy | 1,425 MF | 0.20 s | 0.65 s | 3.83 s |
| I the body itself, 28 layers (PROPOSED) | 3,325 MF | 0.46 s | 1.52 s | 8.93 s |
| I with the top 4 layers run twice | 3,800 MF | 0.52 s | 1.73 s | 10.21 s |
| D Dory 4B, 72 layers | 14,722 MF | 2.02 s | 6.72 s | 39.55 s |
Body reads the context: 0.76 s at 2,048 tokens, 1.70 at 4,096, 4.12 at 8,192. Readout 17 ms.
End to end, proposed, 4k context: 1.70 + 0.46..1.52 + 0.02 + a repair pass (about 0.3): 2.5 to 3.5 s.
Whole-page authoring is out (8.93 s): three of four real edits fit a sixth of a page, so spans only.

## 5. Training cost of one pass (about 3x the forward), mean span taken as 85 tokens (1,846 units)
| passes | a page | 20,000 pages | 50,000 pages |
|---|---|---|---|
| A | 0.16 s | 0.9 h | 2.2 h |
| G top 4 | 0.33 s | 1.8 h | 4.6 h |
| G top 12 | 0.99 s | 5.5 h | 13.7 h |
| I proposed | 2.30 s | 12.8 h | 32.0 h |
| I with loops | 2.63 s | 14.6 h | 36.5 h |
| D Dory | 10.19 s | 56.6 h | 141.5 h (the XTX's job) |

## 6. Memory (bytes counted; measured anchors named)
- body weights: bf16 2.88 GiB, fp32 5.75 GiB (W1 measured 6.1 GB).
- K/V cache 112 MiB at 4,096 tokens, 448 MiB at 16,384.
- codebook release fp32 0.86 GiB (file 1.02 GB).
- new 31.5M with AdamW (fp32 master, two moments, bf16 copy, gradient): 0.53 GiB; LoRA 31.7M: 0.53 GiB.
- activations through 28 layers for the units of a 171-token span: about 5.85 GiB without checkpointing,
  1.76 GiB for 49 tokens; with gradient checkpointing on the units well under 3 GiB.
- Sum for the proposed stage, fp32 body, batch 1: 5.75 + 0.86 + 0.11 + 0.53 + (0.53) + 2 to 6 = 9.8 to
  14.5 GiB: AT OR OVER 12 GB without checkpointing; with checkpointing on the units and bf16 body weights
  (2.88): 7 to 9 GiB. FITS with those two switches. Measured anchors: codebook trainer 8.33 GB; v1
  production 8.3 GB; Dory bf16 7.95 GB.

## 7. The staged training (each stage its own gate, each on the 3060 unless named)
| stage | what is trained | data | card | VRAM | time |
|---|---|---|---|---|---|
| 0 codebook | the codebook (done Tuesday night) | The Stack, 3 languages | 3060 | 8.33 GB measured | 1.79B tokens so far |
| 1 ruler | nothing: freeze, reproduce | 256 held-out pages a language | 3060 | under 2 GB | 1 h |
| 2 plan | pointers + tool (8.5M) on cached body states | 9,323 teacher turns | 3060 | under 4 GB | hours (v1: head A in hours) |
| 3a writer, adapters | 31.5M, body frozen, teacher forced, span arm | 20,000 span pages | 3060 | 7 to 9 GiB | 13 h |
| 3b writer, + LoRA | + 31.7M on the top 12 layers | the same | 3060 | 8 to 10 GiB | 13 h |
| 3c controls | A (from scratch) and G (top 4) on the same data | the same | 3060 | under 8 GiB | 0.9 h, 1.8 h |
| 4 corruption | conditioning corruption decreasing with level; free-decode gate | the same | 3060 | as 3b | 13 h |
| 5 RFT | keep the writer's own pages that pass the tests | SWE-rebench V2 | 3060 + CPU runners | as 3b | 1 to 2 days (tests dominate) |
| 6 RL | GRPO on the exact page log-probability; graded reward | pools of thousands | XTX for rollouts | XTX 24 GB | 1 to 2 days |
| 7 body rung | Dory 4B in-stream, fresh heads; the readout's output layer retrained for its 131,072 vocabulary | the same | XTX | Dory 7.95 GB bf16 + heads | 57 h a pass over 20,000 pages |

## 8. What this design refuses, with the reason
- A from-scratch generator at another width (W1 as coded): three widths and three projection families
  (1,536 -> 768, 384 -> 768, 768 -> 384) between the parts: the "small head on a big body". Kept as a control.
- A writer in the codebook's 384 space borrowing the readout's layers: the context would pass a 4x
  bottleneck before any attention.
- A body swap without the codebook: the tokenizer is the weld (the readout writes the body's vocabulary).
- A diffusion head as a separate module: it is the same stack with different unit tokens.

## 9. Addendum, Monday 7 December 2026, 10:23 IST: the code head
- The per-level head of section 1 (28.51M) is now the ablation, not the default. The default reads
  recon_proj from both sides: Linear 384 -> 1,536 at the input, its transpose 1,536 -> 384 at the code
  head, plus a bias and a log-temperature a level. New in the writer: 860,208 (0.86M). Untied: 1.45M.
  A head a level: 29.17M. With the plan (2,365,440) the tied form has 3.23M new weights in all.
- Grounds: the body ties its embedding table to its output layer the same way; three of NCM's six
  releases tie the head to the codebook and LM1B uses one shared projection with a bias a level
  (next_concept.py at af2cf6f); on this body the distance form over the body's own table started
  within 0.13 nats of the body's distribution (NCM_HEAD_PLACEMENT, 3 December).
- The page built from this sheet is docs/design/NEXT_ARCHITECTURE.html. Its stage table adds two
  stages this sheet lacked: stage 1, the data (a canvas in every episode; the ruling of 3 December),
  and stage 3, the repair loop's two rates (G0; open, the dry run read 0.31).
- The numbers for a span of 128 tokens, the span drawn in the page's picture, are in the addendum at
  the end of NEXT_ARCHITECTURE_DIMENSIONS.txt.

## 10. Correction, Monday 7 December 2026, 19:10 IST: the plan's two span pointers

- The flaw, found while coding stage 4 (scripts/writer_exp/plan_head.py, commit b325f08): as first
  written, span start and span end shared one matrix, one query (the last context state) and one
  candidate set, so their logits were the same function; the loss could only make that one
  distribution bimodal over the two ends, and argmax could not tell the ends apart.
- The fix, at no weight: the END pointer's query is the body's state at the span's START, a value read
  from the page ("keys and values are the body's own states", as the row already said). The teacher's
  start in training, the predicted start at inference. File and start keep the last context state as
  their query. One matrix behind the three pointers still; the count stays tool 6,148 + 2,359,296.
- Why not a learned query a pointer (2 x 1,536): it would be a new weight for information the body
  already carries in its own states at the start position, and it would break the row's "keys and
  values are the body's own states" symmetry for nothing. Owner's word, 7 December: "update the
  proposal and fix the flaw so that you actually can fix it".
- Proven in tests/test_plan_head.py: the end's logits equal h_start^T W h_j; moving the state at the
  start moves the end and not the file; moving the last state leaves the end's query alone (the last
  state is only a key there); the mutation that queries the end with the last state (the original
  flaw) fails two tests.
- Also found: the mined PR episodes carry edits only (418 turns from 111 click episodes, all "edit"),
  so the 4-way tool head takes its labels from the session turns (runs/nib_night/turns.jsonl, the v1
  source of 9,323 turns) and its file and span pointers from the episodes. Both go into stage 4's data.
