# 07f. docs/design/GYM_DESIGN.md (280 ln, 2026-11-26, v0.1), first-hand

- Owner's hierarchy, verbatim intent (L3-6): code generation is one task; good code generation is
  frontier-lab tier; "good code generation under considerations/constraints drawn from the codebase, its
  rules, its tests, and its evolution history is the ultimate task: ours."
- The unit of supervision (L8-36): the PR-EPISODE, not the commit. CONDITION (never masked): task text, repo
  rules, code context at sha_base (the hunk's file + definition + encapsulation + consumption sites), feedback
  text of later rounds; CANVAS (the only maskable span): the edit region; ROUNDS: the PR's commit sequence is
  a real refinement trajectory; GOLD: the merged diff, verified by the PR's fail-to-pass tests.
- Reward, mechanical only (L95-106): correctness (primary) = fail-to-pass pass + pass-to-pass regression + the
  repo's own lint and ast-grep rules; integrity (tampering fails closed); diff minimality by tree-edit
  distance = SFT target / tie-breaker ONLY, never a primary reward; round efficiency = decode steps consumed.
- Curriculum (L108-113): L0 single-hunk single-file; L1 multi-hunk single-file; L2 cross-file (definition,
  encapsulation, consumption sites in context); L3 multi-round episodes with real review feedback; L4
  merge-conflict re-convergence.
- Training staging, the mistake-reduction law (L115-121): 1. SFT on mined episodes; 2. THEN RL against the
  gym's mechanical reward, only after SFT plateaus; 3. every stage gated.
- Temporal truth (L123-156): a merged PR is verified locally at merge time; the gym must see each PR's FATE
  (survived / evolved / reverted / superseded) as a training weight and curriculum signal, never a hard gate;
  eval needs a TIME split as well as a repo split.
- The model-agnostic gym API (L158-185): observe(condition) -> state; reason(state, budget) -> reasoning;
  propose(state, reasoning) -> canvas diff; env.execute(diff) -> feedback.
  "Chintak (the target architecture): reason() = looped-layer passes that build a latent concept state;
  propose() = NCM-level decode; the CfC liquid cell carries the state across reason() calls AND into the
  refinement, with dt = the env's round gaps and the level-ladder gaps: one clock for env and architecture.
  The gym exposes dt so the model can consume it."
  The human drafting loop (read, think, write v1, erase, rewrite, final) is architecturally native: observe =
  read; loop passes = think; NCM decode = write v1; remasking = erase; feedback-in-condition + re-decode =
  rewrite. "Today reason() is empty; G3/G4 fill it with loop passes and the liquid cell without the gym
  changing at all."
- Graph layer (L196-252): Graphify (tree-sitter, local, no LLM) builds the repo graph; "the graph is the
  STORE, never the CONTEXT"; three-tier conditioning with a fixed budget: GLOBAL tier (community map and god
  nodes: dozens of tokens, constant for any repo), REGIONAL tier (the 3-site slice around the canvas), LOCAL
  tier (the canvas subtree). Fast feedback lane: a proposal that calls a deleted symbol is a DANGLING EDGE:
  structural negative feedback before any test runs. Extracted edges are ground truth; inferred edges are
  soft signals. Context saturation = required-slice-tokens / available-condition-budget, reported per
  curriculum level.
- Honest risks (L254-280): hunk fit against the 48-token window (since answered: the 1,024-token page); the
  512-token condition budget; API rate limits; era correctness; scale honesty: after filters about 10^4-10^5
  PR-episodes, enough for 88M-scale SFT, not for base-model training ("we fine-tune/assemble only").

## For the architecture page
- This file already states the owner's target shape as an API: REASON (loop passes building a latent concept
  state) then PROPOSE (NCM-level decode), with one clock for environment rounds and level ladder. The page's
  inference animation should be exactly this loop: read, loop, write levels, run tests, re-enter.
- The three-tier context (global, regional, local) is the answer to "a task is a whole repository; the model
  edits a page": locating is a cheap read over a bounded view, before any writing.
