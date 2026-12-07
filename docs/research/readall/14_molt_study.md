# 14. MOLT_STUDY.md (224 ln, studied 2 Dec 2026), read first-hand

Source studied there: arXiv:2611.34923 (Zhu, Wang, Wang, Bai, Wang, Bai; HUST + ByteDance Seed + U
Toronto; released 26 Nov 2026), repo hustvl/MoLT, `u_molt.py` read in full by the earlier study.

- The two measured defects of a looped transformer that feeds each token's loop output back as its input
  (L13-24; this is Dory's family, "residual-state recurrence"): information dilution (all of loop r-1
  squeezed into one vector a token) and sequential waiting (2 loops = 2x decode latency: 1,974 ms against
  1,001 ms).
- MoLT-R (L31-37): read the KV of earlier layers and of the preceding loop directly; zero new parameters.
- MoLT-KV (L39-51): (1) EMBEDDING RESTART: every loop starts from e(x_t), never from the token's own
  previous output; (2) strict-prefix memory KV: the preceding loop's normalised output is projected into
  fresh keys and values, readable only at positions j < t.
- U-MoLT (L53-61): looped encoder + cross-only decoder with INDEPENDENT per-layer KV projections of the
  encoder output; decoder outputs outside the feedback path.
- MoLA (L63-70): one query, one softmax over the union of sequence KV and depth KV.
- Loop forcing (L74-80): teacher forcing for loops; every loop trained in parallel from the preceding loop's
  memory. MoL decoding (L82-92): one traversal a token. Honest cost (L94-97): 2.01x FLOPs, 1.99x wall clock;
  the win is token efficiency (1.7x) and a better model at equal tokens.
- Results (L99-113): 700M +2.5 points over OLMo3 at 400B tokens; 1.5B +1.4; 3B MoE +2.1; Qwen3.5-0.8B
  continued for 100B tokens with +3.15M params (+0.42%) beats plain continued training on all 11 domains:
  "the loop-KV interface can be GRAFTED onto an existing pretrained backbone".
- Ablations, 32 configs (L108-113): depth sources help monotonically (none < own < cross-layer <
  cross-loop); re-projection decoder beats shared beats self in ALL 6 matched triplets (0.014 to 0.021 CE).
- For Chintak (L157-206): re-projections are a measured-backed upgrade against one shared task_proj; the
  frozen trunk is immune to the prediction/memory conflict; loop forcing is the training recipe for a
  looped brain; graft onto the trunk is possible but breaks the frozen-trunk doctrine and needs its gate.
- Licence (L216-218): NO licence file in the repository (verified 3 Dec): code cannot be lifted; only the
  paper's equations may be reimplemented.

## What the proposal takes from it (13_the_proposal.md)
- EMBEDDING RESTART, in our terms: every level's unit tokens start from the pooled RECONSTRUCTION (the
  codebook's z_hat), never from the previous pass's hidden states. The loop passes codes, not states: no
  information dilution, and nothing of level k-1 is lost except what failed to become a code.
- RE-PROJECTION, in our terms: the context reaches the units through the body's own per-layer K and V
  projections (28 independent projections, the strongest form in Table 2). The units carry one shared
  384 -> 1,536 projection plus a level embedding, so one vector means the same thing at every level.
- LOOP FORCING, in our terms: stage 3a computes all 48 levels from the file's own codes in one pass with
  a block-diagonal mask; free decoding is a separate gate (stage 4).
- The Dory body (rung 2) carries the dilution defect by construction; if it is adopted, its loop count is
  a serving dial, not the level loop.
