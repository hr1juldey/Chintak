# Placing the NCM head on a frozen body: normal LLM, looping LLM, block-diffusion LLM

2026-12-03. Tags on every claim: [P] paper 2610.14162v1, [C] repo code
(af2cf6f, file:line), [M] measured today on this machine (probe scripts in
`~/.hermes/cache/scratch/probe_ncm_placement.py`, `probe_dory_loops2.py`),
[H] hypothesis, to be tested before anything depends on it. Our own ledger
is cited by FAILURE_LOG id. Nothing in this document is a result; it is the
reverse-engineered recipe plus the graft design plus the probes that still
have to run.

## 1. What NCM does, as a procedure

Stage A, tokenizer (trained alone, frozen) [P Sec 3.3, C quant.py]:
```
z = E(x)                     # embedding lookup, 0 encoder blocks, width 384 [C vae.py:102-179]
z = GroupNorm(z, affine=False); z = dropout(z)       # [C vqvae.py:59-71]
z_hat = 0; z_rest = z
for k in levels:                                   # l_1 < ... < l_K = L
    u = area_pool(z_rest, l_k)                     # [C quant.py:397-404]
    r_k = nearest_codebook(u, V_k)                 # EMA codebooks, not gradients [C quant.py:487-502]
    q = linear_interp(r_k, L); q = q + Phi_k(q)    # 3-tap conv, blend 0.5 [C quant.py:11-38, 406-413]
    z_hat += q; z_rest -= q
loss = token_CE(decoder(z_hat_truncated), x) + 0.25*MSE + MSE   # nested dropout [P Eq. 9]
```
Stage B, generator (trained from scratch on codes) [P Sec 3.4, Alg. 1, C next_concept.py]:
```
inputs_k = area_pool(z_hat_after_level_{k-1}, l_k)   for k = 2..K        # [C quant.py:674-697]
x = wte(concat(prefix_z, inputs_2..K)) + level_encoding + RoPE(reset per level)   # [C :381-411]
h = transformer(x, mask = block-diagonal: level k sees prefix + level k only)       # [C :273-297]
logits_k = head_k(h[level k])           # CE against clean codes r_k, equal weight per code (alpha=0) [P Eq. 10]
corruption: inputs built from r~ (uniform codes, rate per sample U(0,1), level 0 clean) [C lm1b.yaml:118-124]
AdamW(0.9, 0.95), wd 0.1, clip 1.0, 3e-4 -> 3e-5, warmup 500-1000, dropout 0.1, BF16 [P Table 6]
```
Inference [C :728-778]: prefix KV once; for k = 1..K: one forward over l_k
positions attending to prefix + themselves (bidirectional), sample codes,
next input = area_pool(z_hat after level k); soft decisions = feed the
softmax-expected codebook embedding instead of the hard code [C :510-518];
the frozen decoder maps the final z_hat to tokens, argmax with repetition
penalties on two tasks [C generation.py:14-45].

The three things that make it work, per the paper's own ablations:
conditioning corruption [P F.3], block-diagonal attention (less attention
than block-causal: 15.41 vs 19.63 Gen-PPL) [P Table 9], and the ELBO form of
the loss (equal weight per code) [P A.2]. Nothing in the generator is
pretrained; the generator is 88-120M.

## 2. The graft interface: what maps to what

| NCM part | NCM implementation | On a frozen LLM body | Known by |
|---|---|---|---|
| tokenizer encoder E | learned token embedding, 384 | the body's forward pass over the episode context; its hidden states are the "latents" | law v1.1 (ARCHITECTURE_SURGERY §1) |
| codebooks V_k | 4k-8k EMA entries per level | coarse levels: grammar vocabularies (tool, file, span); finest level: the body's own embedding table | our decision; D8/F1 forbids a learned codec on code |
| decoder (pen) | 1 bidirectional block + Linear to vocab, needs repetition penalties | none: the finest level is raw token ids | [M] D8: 53% episode round-trip; issue #17: 8% on JSON |
| prefix | raw token embeddings of the prompt through wte | the body's hidden states over task + files + observations (cross-attention weld, surgery option c) | [H] V8 |
| generator | 12 blocks x 768 from scratch | the nib (same architecture, 10-90M) cross-attending to body states, or the body itself hosting levels | [H] |
| level loop | K passes, state flows only through the pooled reconstruction | same; on Dory the reconstruction enters through the loop feedback | [M] loop channel |

Facts measured today on the RUNG-1 trunk (Qwen2.5-Coder-1.5B base):
- [M] `tie_word_embeddings=True`; lm_head and embed_tokens share storage;
  logits = h_final_norm @ E^T to 1.5e-5. The "AR head" of this body is the
  causal decode loop plus {final RMSNorm, embedding table}. Cutting it can
  only mean removing the loop; the table stays as the codebook.
- [M] NCM's tied-distance form (2 h.E_i - ||E_i||^2) over that table is
  within KL 0.13 nats of the body's own distribution (same top-1). So a
  nib head built as `_TiedCodebookHead` starts at the body's prior; the
  "fresh head loses the prior" failure (Dead Weights, 60.5 vs 66.0) does
  not apply by construction. [H] that it trains well is untested.
- [M] state norms at the last position: emb 0.7, layer 7: 25, 14: 33, 21:
  51, 27 (last): 173, after final norm: 234. A head reading raw states sees
  inputs of norm ~200 (the norm explosion a community graft hit, issue #16).
  Read with L2 normalization or the final-norm state scaled.
- [M] a 4D attention mask is accepted: bidirectional-within-block changes
  the block's logits (14.3) and leaves the prefix unchanged (0.0). So a
  causal body can host NCM's bidirectional levels. [H] that a causally
  pretrained body behaves under it: untested.

## 3. Normal LLM (RUNG 1: Qwen2.5-Coder-1.5B base, frozen, bf16, HF)

Two placements. Both keep the body frozen and never run its causal decode
loop.

**Placement B, nib cross-attending to cached body states (recommended).**
Body processes only the episode context (task, files, tool outputs), one
forward per turn; states cached. The nib is the NCM generator: input at
level k = area-pool of the embedded plan-so-far (levels < k) at l_k
positions, through wte + level encoding; cross-attention to the cached body
states replaces NCM's prefix attention; block-diagonal within the nib.
Head = `_TiedCodebookHead` over the body's embedding table at the finest
level, plain small heads at the grammar levels. Levels (our definition):
1 tool (5 entries), 2 target file (pointer over the files in context),
3 span (start, end as tokens), 4 the raw tokens of the edit (old/new text
or bash command), predicted in parallel within the level, bidirectional.
Training: all levels in one nib pass, teacher forced, CE per level,
corruption on the nib's inputs only (random rate U(0,1), level 0 clean);
body states are constants, so the whole training runs on cached states
(minutes per epoch on 1-3k trajectories). Inference: K nib passes
(1 + l_2 + l_3 + l_4 positions), soft decisions on levels 1-3, greedy
tokens on level 4. Cost per turn: one 1.5B forward (cached) + a few ms.
Why recommended: it is the law verbatim (writer prepares projections, nib
consumes), it is NCM's structure verbatim (generator inputs = pooled
reconstruction), and the F17 copier test is structural: the nib's level-4
input never contains level-4 tokens.

**Placement A, levels in-stream in the body.**
Plan tokens are appended to the body's context; the head reads the body's
final-norm state at the plan positions through the tied head; one body
forward per level at inference (context KV cached, level block with a 4D
mask for bidirectionality). Training: one teacher-forced body forward per
trajectory with plan levels in-stream and corruption applied to plan tokens
in the input (no caching; but the body is frozen so each step is a forward
plus the head's backward only). Tests whether the body itself can prepare
each level, at 1.5B forward per level. Risk [H]: the base body has never
seen plan tokens; level-1/2/3 predictions come from a body that is
out-of-distribution on them. Measure as the ablation against B.

Either way the base-alone control arm is the body prompted through its own
AR head on the same episodes (PROMOTION_CONTRACT refinement, 2026-12-01).

## 4. Looping LLM (RUNG 3: Dory 1.0-4B, frozen, bf16, HF `DoryForCausalLM`)

Measured today [M], CPU, bf16, 20-token prompt:
- 36 physical modules: 8 input, 20 recurrent, 8 output; `n_recurrent_loops`
  is a load-time dial (2 and 3 both load); loops = 72 or 112 unrolled layers.
- Each loop starts from `norm(prev loop end) + input_hidden` (modeling code);
  loop-start state norm 2.0 (loop 1), 1.44 (loops 2+); loop-end norm 3.72.
- Loop-end states across loops: cosine 1.000, distance 0.08 then 0.03.
  The loops converge to a fixed point when nothing changes between them.
  A head reading "loop k = level k" sees the same state at every loop.
- Per-loop states are exposed: `output_hidden_states=True` returns 77
  entries at 3 loops; index 28 is loop 0's end state.
- Injection at loop start (pre-hook on the first recurrent module) works:
  a unit vector at one position moves logits by up to 7.2 (logit range
  -12.6 to 21.2), applied once per loop.
- AR head = `DoryLMHead`: embedding table (tied) + per-vocabulary
  `logit_scale`. States are bounded (final state norm 1.00, nGPT sphere).

Mapping: loop k = level k. At the end of loop k the nib reads the state
(through `output_hidden_states`), predicts level k; the embedded codes are
upsampled and injected at the start of loop k+1 through the pre-hook at
the plan positions. This is Dory's own feedback channel carrying NCM's
reconstruction; it is what makes each loop compute something different
(the convergence measurement says it must). Training: one Dory forward with
K loops per trajectory IS the teacher-forced pass over all levels (NCM's
Algorithm 1 shape); corruption at the injection; the body frozen, so
gradients only update the nib. Injection scale must be tuned [H]: a unit
vector is half the loop-start norm. Open [H]: the body was trained with 2
loops; running K = 4 levels as 4 loops is off its training distribution
(the paper's L = 4 results exist for the AR head, not for injected plans).

## 5. Block-diffusion LLM (DiffuCoder type): design only

Not read in code; no small checkpoint exists (DiffuCoder is 7B, 14 GB
bf16, over the card). What the type gives natively: tokens inside a block
attend bidirectionally and are produced in parallel, blocks are causal on
previous blocks. That is exactly NCM's within-level attention, so the
purest form of the law (no next-token loop anywhere, including the finest
level) lives here: the nib predicts each level's codes in parallel from the
body's block states at the masked step, the body denoises the final block
conditioned on the plan codes. RUNG-2b candidate, via the cheapest stand-in:
the RUNG-1 trunk with a 4D bidirectional-within-block mask [M: mechanism
works; H: quality unknown].

## 6. Training recipe for the nib (numbers, all from NCM unless marked)

- Levels: 1 tool, 2 file, 3 span, 4 raw edit tokens (ours). Level lengths
  1, 1, 2, l_4 variable; pad level 4 to the max in batch.
- Loss: CE per level, equal weight per code (alpha = 0, the ELBO form) [P
  A.2]; mask padded positions; no loss on observation tokens.
- Corruption: per sample, rate ~ U(0, 1), replace embedded plan codes with
  uniform entries of the same level, level 0 (tool) clean [C lm1b.yaml].
  The paper's words say "linearly decreasing across levels" [P F.3]; the
  only recorded recipe is the config. Use the config.
- Optimizer: AdamW(0.9, 0.95), wd 0.1, clip 1.0, peak 3e-4 to floor 3e-5,
  warmup 500-1,000 updates, dropout 0.1, BF16 compute, fp32 master [P T6].
  Batch: NCM used 256-2,048 sequences; we will have 1-3k trajectories, so
  batch 32-64 and early stop on the judge gate, not on loss.
- Init: nib GPT-2 style (c_proj std 0.02/sqrt(2 n_layer)) [C :308-310];
  tied head with projection W = identity and learned scale [C :9-35]; L2
  normalization at the state read on Qwen [M]; none needed on Dory [M].
- Nib size (user rulings 2026-12-03: "use a bigger head 120M NIB", then
  "use 16 layers to 25 layers"): width 768, 12 heads, ffn 2048, cross-
  attention to the 1536-d trunk states in every layer. nib-L = 16 layers =
  153.4M trainable (v1 default); nib-XL = 25 layers = 238.3M (the scale
  step). The 233M embedding table is frozen and shared. Depth is in NCM's
  released range (LM1B-large generator: 36 x 1280). Config-truth law: record
  these numbers in the run params before launch. nib-S (4 layers, 40M)
  remains the plumbing proof only.
- Inference: soft decisions on levels 1-3 (temperature 1.0, XSum's value;
  Sudoku needed 3.75-4.0) [C configs]; greedy tokens on level 4; no
  repetition penalty (it would corrupt repeated code) [M: XSum/LM1B use it].
- Gate: judge pass rate in the harness, paired base vs nib, 3 seeds, 160
  episodes, McNemar (promotion contract). Never loss; NCM's own codebook
  restarts improved tokenizer metrics and worsened generation (issue #16).

## 7. Ledger mapping: which element prevents which old mistake

| Ledger entry | What went wrong | Element here that prevents it |
|---|---|---|
| F1 news-codebook on code | VQ vocabulary is domain-locked, 1.5% round-trip | no learned codec; grammar levels + body table |
| D1 codebook collapse | small batch kills EMA codebooks | no EMA codebooks at all |
| D2 rare-token tail | error mass on identifiers | raw tokens at the finest level |
| D8 retention 53% | codec loses single tokens per episode | no codec on the edit text |
| F17 copier | target fed unshifted as input | nib level-4 input contains only levels 1-3; shift test kept as a unit test |
| F19 task-blind trainer | task latents never attached | plan levels 1-3 depend on the task by construction; zero-task ablation is a required check (plan must change) |
| F20 impossible ruler | exact-800-code metric | per-level top-1 and free-run per-level accuracy; judge pass as the gate |
| F22 freebie mask | half the exam free | loss only on plan/action positions, observations masked |
| pl001/pl006 objective | token-level loss on reassembled code | CE on the judge-verified action sequence, in the episode's own context |
| fresh head loses the prior | 16.8M head 60.5 vs 66.0 | tied distance head over the body table starts at KL 0.13 from the body's distribution [M] |
| seam norm explosion | graft onto frozen backbones blew up | L2 read on Qwen (norm 234 raw); bounded states on Dory [M] |
| exposure bias (pl00x) | trained on clean gold, run on own output | corruption on the nib inputs; soft decisions at inference |

## 8. Probes still to run (in order, each falsifies one assumption)

V6 grammar parse: fraction of the 76 passed corpus trajectories whose
actions parse into the four levels without loss (target: 100%; else the
levels change). V7 base zero-shot tool-call rate in the harness (format vs
reasoning). V8 cached-state nib (B) vs in-stream (A) teacher-forced per-level
accuracy with corruption off: B must not be worse by more than noise. V9 4D
mask quality: level-4 per-token accuracy bidirectional vs causal within the
block on the same cached trajectories. V10 Dory injection scale sweep and
loops-as-levels with 2 and 4 loops on cached trajectories. V11 collapse
alarms: level-1 entropy and per-level top-1 under corruption rate 0, 0.5, 1.

## 9. Order of work

Nib ladder (user ruling 2026-12-03, "we test on small nib and then scale
fast"; NCM precedent: its hardest task was solved by a 25M generator):
- nib-S, 4 layers x 768, 40M: the plumbing proof. Cached states -> train ->
  harness, end to end, in one night. Pass criteria: per-level teacher-forced
  top-1 well above chance on all four levels, F17 shift test and F19
  zero-task test pass, at least one judge-accepted edit in the harness. A
  nib-S that cannot do this means the graft or the data is wrong, not the
  size; fix that before any scale-up.
- nib-L, 16 layers x 768, 153M (section 6): v1 proper, same data, same
  recipe, 3 seeds, the 160-episode paired exam against the base. nib-XL,
  25 layers x 768, 238M, is the scale step after that.
- Scale fast only after nib-L beats the base: nib-XL, more workers and
  verified episodes (the 17k), then the looped body (section 4), then RL
  after SFT.

1. V6 (CPU, 1 h). 2. Cache Qwen states for the passed trajectories at the
action positions, last and middle layer (GPU after the Dory reference run
frees it). 3. Nib (Placement B) v1, trained on cached states, corruption
on, per-level metrics; F17/F19 unit tests in the trainer. 4. Harness eval:
base arm vs nib arm, 3 seeds, 160 episodes. 5. Ablation A vs B, causal vs
4D mask. 6. Dory: cache per-loop states, injection scale, loops = levels.
Stop rules: V6 below 95% changes the levels before any training; nib v1
with zero accepted edits after SFT means the graft is wrong, not the data;
nib not above base on any seed means the rung-1 memo, not a scale-up.
