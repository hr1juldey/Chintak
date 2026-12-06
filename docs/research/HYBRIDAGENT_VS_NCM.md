# HybridAgent against our body problem

Source: "Hybrid Reasoning Agents", arXiv 2610.18861v1, 13 October 2026 (Zou, Qi, Chen, Bianchi, Zhu, Lu, He,
Zou; Stanford, Together AI, UIUC, Meta). 45 pages. PDF text at `cache/papers/2610.18861v1.txt` (3,431 lines;
line numbers below refer to it). Code: `reference/HybridAgent` at 1b41ceb (2026-10-18), MIT. Video: YouTube
`iNVP35lZVNE`, "NCM: The LLM Killer?", Code Bear, 6:28. All three read whole on 2026-12-06/07. Nothing was
trained, installed or run from their repo. Tags: [paper L..] their text, [code file:L..] their code,
[measured] our numbers, [hypothesis] not shown by anyone.

## 0. Verdict

The owner's claim: "we can actually solve our problems with it ... the body problem can be solved".

1. Partly true. It is the best documented recipe for giving an ordinary pretrained LLM a latent pathway by
   post-training alone, and it confirms the shape we already chose: every exact token leaves through the
   body's own head; a small residual bridge joins the body's two spaces.
2. Not true as a method to adopt. Its latent is one continuous vector per step, made by one full body
   forward per step. Nothing in it predicts a codebook, levels, or many positions per pass.
3. Not true for our other two problems. It has no code result, and no answer for several users at once.

## 1. What it is (facts)

- Body: a stock Qwen3-Base model, architecture untouched; "no pre-training from scratch is required"
  [paper L459-461].
- Added: two anchor tokens and HybridLink, `R(h) = h + W2 gelu(W1 h)`, about `2 d^2` parameters
  [paper L258-264]; in code with a LayerNorm before and after [code hybridlink.py:L17-28].
- Text mode is ordinary sampling. When the model emits `<latent>`, the next inputs are `R(h_t)` instead of
  the sampled token's embedding; the link stands "in place of the LM head and token embedding layer"
  [paper L267-271]. The span ends when the nearest vocabulary embedding to `R(h_t)` is `</latent>`
  [paper L337-341], or at a step cap [code engine.py:L328-336].
- So a latent thought is the model's guess of its own next input embedding, without decoding a token.
- Training target at latent positions: `cos + MSE` against the embedding of the real next token
  [paper L480-487]; cross-entropy at every text position, including both anchors [paper L518-525],
  [code hybrid_sft/data.py:L74-102].
- Three stages: text SFT on the format; backbone frozen, link trained; then both trained on the model's
  own latent inputs [paper L474-526]. Then RL: GRPO ratios only on sampled text positions, recorded latent
  vectors replayed as constants, link frozen [paper L528-569], [code hybrid_rl/replay.py:L104-118].
- Data: existing text agent trajectories relabelled by an LLM judge plus the model's own token entropy;
  tool calls and audit-critical steps stay in text [paper L469-473], [paper L2518-2562].
- Memory: one KV cache per trajectory holding text, latent and tool-observation entries, reused across
  turns [paper L352-378]. It cannot be rebuilt from text [paper L353-356].

## 2. What is released

- Checkpoints `HybridAgent-8B-Agentic` (8.19B parameters) and `-14B-Agentic` (14.77B), licence MIT, not
  gated, last changed 2026-10-14. No 4B checkpoint, though the paper reports one [paper L2633-2692].
- Data: `HybridSFT-v1/v2` (54.6k trajectories), `HybridRL` (math.parquet, search.parquet), MIT.
- Code: 59 files, 5,619 lines. Read in full: link, readout, sampling, model, engine (644), SFT model,
  trainer, data, RL replay, batch inference, launcher, READMEs.
- Not in the repo: the data-labelling pipeline of Appendix E, the benchmark harness for the 11 tasks.
- Training hardware in the README: SFT "8 or 16 GPUs", RL "32 GPUs (4 nodes x 8)". The paper: "All
  training and inference are conducted on 32 H100 GPUs" [paper L2999].
- The video's statement that the 8B and 14B models and the training data were released is correct.
- Third parties have already run the SFT recipe on other backbones (`milkshake721/Gemma-4-12B-HybridAgent`,
  `Gemma-4-26B-A4B-HybridAgent`). The cards give no evaluation numbers.
- Outside coverage found: summary articles only (explainx.ai, aimoogh, a DAIR.AI listing). No independent
  re-measurement of the paper's numbers was found.

## 3. Their numbers, and where the headline reads better than the tables

Their results (all theirs, none reproduced here):

- Graft stages on Qwen3-14B-Base, MATH500: 47.0 base, 62.4 after format SFT, 73.8 after link training,
  84.2 after self-conditioned training; text SFT on the same data gives 83.8 [paper L922-1008].
- Link design on the same model, MATH500 / MedQA / MuSiQue: raw hidden state 71.4 / 73.7 / 24.5;
  one layer 83.6 / 79.7 / 28.5; two layers with residual 88.2 / 81.7 / 34.5 [paper L1294-1318].
- RL stage on math and search (Table 2, read from the page image, page 10): HybridAgent against GRPO,
  mean over six tasks, +3.17 at 8B and +2.07 at 14B; against ARPO, the stronger text baseline, +1.88 and
  +1.73. Their own reported standard deviation is +-0.031 on math (3.1 points) and +-0.018 on search.
- Agentic tasks (Table 1, page 9): HybridAgent 14B GAIA average 52.4 against ARPO 43.7 and GPT-5.6-Luna
  37.9; WebWalker average 49.5 against 40.5. At 8B: GAIA 43.7 against 38.8, WebWalker 42.5 against 32.0.
  The larger gains are here, on search and traversal tasks, not on math.
- Latent intervention on MATH500, 8B: 84.6 untouched; replacing each latent vector by its nearest token
  embedding 82.6; random token 41.2; latent mode blocked 80.4 [paper L1059-1180].

Two places where I read the tables differently from the abstract:

1. A latent step is not cheaper than a token step. Each is "one full backbone forward pass"
   [paper L2695-2698]. At 8B the vocabulary projection is 7.1% of a text step (my arithmetic from the
   parameter counts). The saving is writing less. On their own audit set the hybrid agent used 472 steps
   against 596 for the text agent at 8B (20.8% fewer) and 467 against 497 at 14B (6.0% fewer)
   (Table 7 [paper L1363-1407], my addition). The 2.7x to 3.7x cost claim comes from Table 9, whose
   accounting implies about 3,546 text steps against 1,046 per question at 8B, a different workload from
   the audit set; it excludes prefill, attention and tools [paper L2735-2736]. I cannot check it.
2. At the SFT stage hybrid buys almost no accuracy. HybridSFT against text SFT on the same data: mean
   +0.88 points over 12 numbers, 8 of 12 within one point, none worse than -0.5, best +3.0, all inside
   their reported noise except MuSiQue at 8B. The accuracy gains are an RL-stage result.
- Reading note: in Table 2 the lines "Qwen3-8B-Base" and "Qwen3-14B-Base" are block labels with no
   numbers. The plain-text extraction gives four values per column, which read as a shifted five-row
   table. Both tables above were transcribed from the rendered pages (`pdftoppm`, pages 9 and 10).

## 4. Where it sits in our lineage

- They cite NCM as prior latent-reasoning work (Tack et al. 2026, reference at [paper L1703-1705]) and do
  not use discrete codes anywhere.
- Their latent target is "regress the next embedding", the objective that was the worst generator in the
  LCM line (see `NCM_DEEP_DIVE.md`, Large Concept Models: lowest L2, worst output). It works here because
  it is only a bridge target, teacher-forced one step ahead; generation still belongs to the LM head.
- Their self-conditioning answers a failure we do not have. Their latent is fed back unquantised, so error
  drifts off the embedding set and compounds [paper L2087-2104]. Our codes are discrete, so an error snaps
  to a wrong code and cannot drift. Our own scheduled-sampling test (pl004, chronicle 009) was negative and
  stays closed; their +30.5% is evidence for their setting, not a reason to reopen it.
- Their central RL difficulty does not exist for us. They have no likelihood at latent positions, so they
  freeze the link and score text positions only [paper L528-557]. Every symbol we generate is a discrete
  code with a probability.

## 5. Mapping to our four problems

### 5.1 Grafting a bigger body

- Proven in their setting: a stock base model can host a latent pathway after post-training, with a bridge
  between its own output and input spaces, and the bridge is where a large part of the gain sits
  (71.4 to 88.2 on MATH500, Section 3).
- Proven in their setting: the stage order (format, frozen body with link, joint) reaches text-SFT parity.
- [hypothesis] The same order works with our codebook readout in place of the link, on a frozen body with
  adapters, for code.
- Why we cannot copy the recipe: it is full-parameter training on 32 H100s. For our 1.54B body, weights,
  gradients and AdamW alone need about 24.6 GB, 9.2 GB with 8-bit Adam, before activations
  [measured]; our ceiling is 11 GB. LoRA of rank 16 on q, k, v, o is 5.51M parameters [measured].
- A link sized for our body (hidden 1536 [measured from the local config]) is 4.72M parameters [measured];
  theirs is 33.55M at 8B and 52.43M at 14B.

### 5.2 The real decoder

- Proven: there is no separate decoder. Exact tokens are sampled from the body's own output layer
  [code engine.py:L443-477]; the nearest-token readout is an inspection aid, not a writer.
- This agrees with the 5 December decision: the product writer is the body's upper stack and output layer.
- [hypothesis] Our production path: codes, a small residual bridge into the input-embedding space, one body
  forward, the body's head. That costs one forward per exact position, which a span-only writer can afford
  (median 49 new tokens a turn).

### 5.3 Rare names

- Proven on their side: their latent readout garbles content words and keeps the skeleton. Their own README
  example at readability 0.84: "Wait, I me the the speed of speed in air at 20° is about 343 meters per
  second" (README L86-87). It does not hurt them because the exact content is restated in text mode.
- That is the signature of our pages (names are 76 to 92% of our errors; pages right with only names wrong
  18.8 / 51.6 / 39.1% at 21:23).
- [hypothesis] The fix is not a better codebook row for each rare name. Names should travel by a path that
  owns the whole vocabulary: the body's head, or copying from context.

### 5.4 Several users at once

- Proven: no solution. The engine runs rows of one question in lockstep over one prefill
  [code engine.py:L200-241]; batch inference takes one question at a time per process
  [code hybrid_inference/run_batch.py:L107-141]; the KV memory cannot be re-encoded from text.
  The paper names no multi-tenant path and defers a harness to future work [paper L1480-1487].
- [measured] On memory our discrete design is ahead of theirs, not behind. One 1,024-token page is 21,493
  codes; at 12 bits that is 32,240 bytes. The KV of the same page is 29.4 MB (28,672 bytes a token for our
  body: 28 layers, 2 KV heads, head size 128, bf16). The codes are 911x smaller. So "store the codes,
  rebuild the KV in one prefill when the user returns" is open to us and closed to them. Their replay code
  is the pattern: store the latent inputs, recompute the KV in one forward [code hybrid_rl/replay.py:L104-118].
- Their statement that serving engines cannot run this is confirmed in the paper [paper L603-604]; what
  they extended is their own loop, not vLLM.

## 6. What it does not solve

1. Discrete multi-level codebooks and block-parallel refinement: absent.
2. Code: no code benchmark. Code is written only in text mode as a tool call.
3. Identifier accuracy, diffs, page reconstruction: untested.
4. Training inside a consumer card: every result is full-parameter on H100s.
5. Several users at once: Section 5.4.
6. Frozen-body grafts: the body is frozen only in the middle stage.

## 7. Falsifiers not run (none executed; each needs a word)

1. Bridge value on our body: freeze the body, fit a 4.72M residual link from last-layer state to the next
   token's embedding on some pages, and compare the cosine with and without the link. If the raw state is
   already in their readable band, Table 6 does not transfer to our body.
2. Codebook against continuous bridge: nearest-token readout of the body's last-layer states on held-out
   pages, against our readout's 97.78 / 96.30 / 98.45 tokens right. If the readout alone is close, the
   codebook is buying robustness or speed, not accuracy, and should be sold as that.
3. Table 9's cost claim: needs their per-question step counts, which are not published.
4. The third-party Gemma ports: no numbers published; quality unknown.

## 8. Hops taken and recommended

Taken: NCM (Tack et al. 2026) as cited by them; Coconut (2412.06769, revised August 2026); the Gemma ports.
Recommended next, with what each would change:
- "Latent Reasoning with Normalizing Flows" (2606.06447): continuous thoughts with exact likelihoods, KV
  compatible, and it is evaluated on code generation. Would tell us whether latent thinking before code
  helps at all.
- "Demystifying hidden-state recurrence" (2606.13106): switchable latent reasoning with on-policy RL; the
  closest relative of their RL section.
- NSVQ (2606.11363): when to freeze an encoder in vector quantisation. Bears on when to freeze our body
  while the codebook trains.

## 9. Decision recorded (owner, 2026-12-07, after reading this study)

The owner's words, kept as the plan of record:

> "It will be a hybrid agent with NCM head and looping and diffusion head, diffusion writing or
> autoregressive writing that we will figure out later. I know I am compounding complexity but the code
> book, if the code book works out, rest of the things component by component we can figure out."

> "For now exact reproduction is the first thing we have to do. Then we have to train so that early short
> circuit checkout from the whole code book can be executed later."

What this study contributes to that plan:

1. The HybridAgent half of the target (one body, looped latent steps, exact text through the body's own
   head) is demonstrated end to end by them, with code and checkpoints [paper Section 3], [code
   engine.py]. The NCM head replaces their continuous link with discrete codes; nothing they report
   covers that substitution [hypothesis].
2. Their loop is one body forward per latent step, 16 to 256 steps a span [paper L2943-2945]. Their loop
   buys accuracy only after RL, and about +1.8 points over the stronger text baseline on math and search
   (Section 3), more on search and traversal tasks.
3. Their rule for what is exact (tool code, answers, names: text mode through the LM head; thinking:
   latent) is the division our name errors ask for (Section 5.3).
4. The diffusion head is not in this paper. Our own notes carry that evidence: FLUNG_LANGUAGE_FLOW_STUDY,
   CEILING_AND_LEVERS, and the block-diffusion serving numbers gathered on 2026-12-06 (HERALD 2606.21633).
5. Grafting order for a bigger body, taken from their three stages and from our own negative results:
   text/format first, body frozen while the code side trains, joint last (Section 5.1). Full-parameter
   training is outside our 11 GB; adapters or a frozen body are the open question [hypothesis].

The build-out, the order of components and the Tuesday-night rule are written up in
`BODY_PLAN_HYBRID_NCM_LOOP_DIFFUSION.md` in this directory.
