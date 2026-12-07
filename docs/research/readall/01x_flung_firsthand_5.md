# 01x. FLUNG study first-hand. Slice 5: L1151-1457 (what it means for us, falsifiers). Study read whole.

## G.1 continued: the boundary transposed to our geometry (L1151-1166)
- Codebook of 4,096 codes in 384 dimensions: 2 ln|V| = 16.64, r* = 4.170, lambda* = 2.856; t* = 0.2235 at
  c = 1.2 against 0.8245 at c = sqrt(384). The 151,936-word readout in 384 dimensions: 0.1922 against 0.7953.
  The body's 1,536-wide states: 0.1960 against 0.8884.
- But our corruption is not Gaussian and not additive: uniform replacement at rate rho lets a direct reader
  recover exactly the (1 - rho) clean positions; there is no band. The quantity that matters here is: how much
  of level k's target is already determined by the surviving coarser codes. That is a measurement (H1b).
- What transfers without translation: every vector that carries the answer into the writer should have a
  CONTROLLED SCALE. The body features are L2-normalised (raw norm about 234) but `recon`, the pooled
  reconstruction fed to `recon_proj`, is not (H5).

## G.2 The variable first block and our span-authoring question (L1168-1192)
- FLUNG never infills in the middle: semi-AR generation is append-only (clean prefix, new block at the end).
  Our context is prefix and suffix with fill-in-the-middle markers, which our body is trained for.
- Span authoring (END_PRODUCT_PATH.md section 7.1): 88.7 against 8.2 percent chance of a clean result, a
  median 49-token edit against the whole page, at the dictionary's ceiling.
- W1 already randomises the span's start over every offset and its length over 10 to 25 percent.
- H2, the given-region transplant: feed the true codes of the non-span units as GIVEN input and author only
  the span's units; the given units enter through the pooled reconstruction and the context term, exactly as
  NCM's generator consumes its prefix.

## G.3 Unit-test reward environments (L1194-1225)
- A graded reward (fraction of tests passing) gives a group of rollouts something to differ on even when
  none passes everything, which is what GRPO needs; on-policy beat offline for code.
- Not supported by FLUNG: a data-free engine (it used 64k to 129k prompts an environment), a speed reward, a
  judge that runs here (theirs is a 122B model). Data-free cousin on record: Absolute Zero.
- Our cost reality (END_PRODUCT_PATH.md section 6.2): a sample costs 0.2 to 0.5 s of writer and readout; the
  tests dominate at 5 to 60 s a run in Docker: 240 to 5,800 samples an hour with 4 to 8 runners. FLUNG's
  4,096,000 rollouts would be 29 to 711 days of verification here. So our GRPO, if any, runs on pools of
  thousands (H4); fallback = rejection sampling on verified samples.

## G.4 The one-readout proxy: not needed by us (L1227-1262)
- Our writer is autoregressive over levels and parallel within a level: a page's log-probability is an exact
  product over levels, so standard GRPO applies. "Our math is already the better one."
- What transfers: skip groups without variance (advantage 0 when the reward std is at most 1e-6; a graded
  reward keeps the variance); degenerate answers (do not parse, do not run, time out) get the lowest reward;
  share the random draws within a group so advantages reflect the codes, not the corruption; no clipping by
  construction (one optimizer step a batch: REINFORCE with group-normalised advantage); the anchor term = our
  "replay of verified samples" (RLEP); score the writer's log-probability on SPAN units, not the whole page.

## G.5 Logs from day one (L1264-1281)
- Scale of every carrier, per level: norms of `recon`, `recon_proj(recon)`, `ctx_proj(feats)`.
- Recovery of the target from the INPUT ALONE, per level, on span positions: how much of level k's answer is
  already in the input. The writer's informative band is where this is low.
- Span accuracy and non-span accuracy reported separately, never one number: "a run whose acc_all rises while
  acc_span stays low is learning to copy the context".
- Fraction of positions changed per level: a level that changes nothing is a candidate to merge with its
  neighbour (the owner's fewer-levels proposal).

## G.6-G.9 (L1283-1344)
- FLUNG as body or teacher: licence (non-commercial), 16.82 GiB, no training code, MMLU 48.65 against LLaMA3
  8B's 65.45, five times our body's size. Verdict: "a reference to learn from, not a part of the system."
- Step distillation: the writer's 32 passes cost 0.1 to 0.4 s because each pass attends only to its own
  level's units; the cost sits in the 5,109 codes, not the passes (launch overhead about 1.2 ms a pass).
  Distillation "answers a latency question we do not have". H3: merge levels that change nothing first.
- Hard commit by argmax, soft state for the next step: the same shape as NCM's "soft decisions".
- FLUNG's `vocab.json` is byte-identical to our body's (151,643 entries); `merges.txt` differs.

## H. Falsifiers (L1348-1403)
- H1 span-weighted loss against all-unit loss (equal steps, same cached features; read acc_span, acc_all).
- H1b the informative band per level (CPU, frozen release: 64 held-out pages a language, readout of the
  cumulative reconstruction through k, token accuracy on span positions against k).
- H2 given-region transplant against the all-authored arm.
- H3 level merging: count changed tokens per level; levels changing fewer than one token in a thousand merge
  for free.
- H4 unit-test reward at our scale: verification cost per 1,000 episodes first; 1,000 steps x 8 prompts x 8
  rollouts = 64,000 rollouts = 11 to 267 hours of verification.
- H5 scale and recovery logs from the first writer run.
- H6 does the decodability formula transfer to our codebook (numpy, nearest-row recovery against t; if
  recovery stays above 50% well past 0.2235 the codes are clustered and the boundary must be measured).
- H7 leak test for the span arm (span removed against a control with the span left in).

## The page's take from FLUNG
A diffusion or flow head over token embeddings is trainable only when the carrier of the answer has a fixed
radius and the training mass sits above the decodability boundary; its reward and preference training work with
a one-readout cross-entropy energy and need no likelihood. For Chintak the flow mode is a CANDIDATE WRITING
HEAD (block of tokens denoised in parallel on the body's states), never the body: the body stays the causal
Qwen-Coder trunk, and the NCM level hierarchy remains the plan.
