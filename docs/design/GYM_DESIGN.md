# Chintak gym design v0.1 — code evolution from real repos (2026-11-26)

User's hierarchy (verbatim intent): code generation is one task; good code
generation is frontier-lab tier; **good code generation under
considerations/constraints drawn from the codebase, its rules, its tests, and
its evolution history is the ultimate task — ours.**

## 1. The unit of supervision: the PR-episode, not the commit

A commit is a snapshot; a PR is a story with a verdict. Every accepted PR
encodes: a requirement (issue text), an evolution (commit rounds, review
comments), hurdles (failing CI runs = negative examples WITH feedback text),
conditions met at merge (tests passing, approvals), and a resolution (the
merged diff = gold label). The miner's job is to lift this structure out of
git + repo hosting metadata, losslessly and reproducibly.

```
Episode(sha_base, pr):
  CONDITION (never masked):
    - task text: issue body / PR description
    - repo rules: lint configs (setup.cfg, pyproject, .flake8), CONTRIBUTING,
      ast-grep/regex rule patterns where present
    - code context at sha_base: the hunk's file + DEFINITION site +
      ENCAPSULATION site(s) + CONSUMPTION site(s) (import graph, capped to the
      512-token raw prefix budget — context selection is a measured sub-task)
    - feedback text: review comments + failing CI output for rounds ≥ 2
  CANVAS (the only maskable span): the edit region — the hunks of the gold diff
  ROUNDS: commit sequence inside the PR = real refinement trajectory
      (attempt diff → CI/review feedback → next attempt)
  GOLD: merged diff; verification: the PR's fail-to-pass tests
```

The dLM geometry maps 1:1: condition tokens never masked; canvas = edit
region; multi-round PRs = refinement episodes (diverging attempts converging
to the accepted state); merge conflicts = re-convergence episodes (same change
re-expressed after the context moved).

## 2. The miner (pipeline design)

- **Source selection** (criteria, names are candidates pending user ruling):
  10–20 repos, origin ≤ 2015 (pre-LLM content), ≥ 8 years of history,
  test-suite discipline, PR/review workflow, clone < 2 GB each. Python-first
  (our sandbox/lint/ast-grep tooling is Python-native; era-correct versions
  pinnable per sha). Candidates: Flask, requests, numpy, scipy, Django,
  pytest, scikit-learn, SQLAlchemy, pandas, sympy, networkx, sphinx,
  astropy, Cython, ipython.
- **Split discipline (contamination law):** repo-level holdout — train on
  repos A..J, eval on held-out repos K,L never seen in training; within-train
  temporal split (pre-cutoff for content). The base model may have SEEN these
  repos — the holdout measures our fine-tune's added signal, honestly.
- **Extraction, minimizing API load:** everything derivable from the local
  clone (diffs, file states, blame, merge-conflict markers, test files) is
  computed offline; repo-hosting API (PR descriptions, review threads,
  check-run outcomes) is cached to disk, resumable, rate-limit-aware
  (authed ~5k req/h; PR metadata for ~10⁵ PRs = batched over hours).
- **Quality filters (each is a gate, each can fail):** merged PRs only; linked
  issue; ≥ 1 substantive review comment; fail-to-pass tests identifiable;
  hunks ≤ 48 tokens (the codec window — the G1b hunk-fit measurement runs on
  the mined corpus BEFORE any training); content pre-cutoff; no vendored/
  generated files; no pure-cosmetic PRs (docstring-only, rename-only) in the
  core split — those form a separate easy-tier for smoke tests.
- **Public datasets' role (user's create/curate/search trichotomy):** we
  CREATE the miner (primary corpus); we SEARCH for held-out eval anchors
  (SWE-bench-class real-PR sets: issue + repo@sha + gold patch + fail-to-pass
  tests — exactly our episode shape, small, never trained on); public
  instruction-style code sets (EditPackFT-class) = sanity anchors only —
  they are synthetic or de-evolutionized (no review history, no failing-CI
  rounds), exactly the thing the user's directive rejects as primary data.

## 3. The gym (environment spec)

> Harness control plane (taskset/harness/runtime/gateway/trainer separation,
> event ledger, verifier integrity G1v, reward robustness G2r): see
> `docs/design/HARNESS_CONTROL_PLANE.md` — external research integrated
> 2026-11-26, 3060-scaled. Reward amendment: correctness = F2P+P2P+rules
> (primary); gold tree-edit distance = SFT target / tie-breaker ONLY, never a
> primary reward.

**Arena:** per-episode deterministic checkout of the repo at sha_base in a
workdir; execution containment = subprocess with wall-clock timeout, no
network, memory rlimit, repo read-only except the canvas files; pinned
interpreter + deps from the era's lockfile (reproducibility = sha pins
everything).

**Episode protocol** (mirrors dLM decoding + the G2 conditioning loop):
```
state_0 = condition set (task + rules + context + failing test output)
for round r in 1..R:
    proposal = model.decode(canvas | condition)   # quality@NFE measured
    apply proposal → run test subset + lint + ast-grep rules
    feedback = mechanical signals (below), appended to CONDITION for r+1
    stop when tests pass AND rules clean, or R exhausted
```

**Reward (mechanical only — no LLM judges; amended 2026-11-26):**
- correctness (primary): F2P pass + P2P regression + repo's OWN lint/ast-grep rules
- integrity: tampering/shortcuts/invalid tree edits fail closed (G1v/G2r)
- tests: fail-to-pass rate on the episode's PR tests + module regression
- rules: the repo's OWN lint config + our ast-greek rule patterns (the
  "rules set in the codebase" context, made machine-checkable)
- diff minimality: tree-edit distance vs gold — SFT target / small
  tie-breaker ONLY, never a primary reward (imitation ≠ correctness; a
  valid patch may differ structurally from the merged one)
- round efficiency: NFE consumed (decode steps), not wall-clock alone
- fate: training weight + covariate, never a gate
- components reported separately; raw verifier vectors stored (G2r)

**Curriculum = mined difficulty ladder (data-driven, reproducible):**
- L0 single-hunk, single-file, own-PR tests (the "0 → some patch" starter)
- L1 multi-hunk, single-file
- L2 cross-file (definition/encapsulation/consumption sites in context)
- L3 multi-round episodes with real review feedback (refinement under critique)
- L4 merge-conflict re-convergence episodes

**Training staging (mistake-reduction law):**
1. SFT on mined episodes (gold diffs; feedback rounds as conditioning) — the
   evolution corpus IS the supervision.
2. THEN RL against the gym's mechanical reward, only after SFT plateaus —
   the gym doubles as the RL environment; the reward is already aligned
   because it is mechanical.
3. Every stage gated (G1b SFT gate, G2 conditioning gate, G5 held-out repo).

## 4. Temporal truth: the PR is a unit of TIME, not a unit of TRUTH

(user law, 2026-11-26) A merged PR is verified LOCALLY — tests pass, review
approves, w.r.t. the constraints that existed at merge time. But stakeholders
change, dependencies change, trade-offs shift: code that was right at T is
routinely wrong at T+k (planned regressions, wholesale rewrites). Treating
merge as the terminal reward optimizes for a local optimum. The gym must see
each PR's FATE, and the fate is mechanically minable from the same clone:

- **survived** — hunks untouched ≥ horizon H (~2y): load-bearing stability
- **evolved** — lines persisted but kept being shaped: the PR opened a
  productive direction (the good kind of "not final")
- **reverted** — explicit revert/rollback commits: a local optimum that was
  mistaken for the global one (negative example WITH its original rationale)
- **superseded** — subsystem replaced later: the trade-off itself moved

Usage law: fate is a **training-weight and curriculum signal, never a hard
gate** — survival correlates with quality but is not identical to it (ugly
load-bearing code survives too; good code gets superseded by strategy
changes). The G5 headline stays tests+rules+preference; temporal fate is a
reported covariate. Reverted/superseded episodes are NOT discarded — they are
the trade-off curriculum: "this was right THEN, under those constraints,
wrong NOW" is exactly the reasoning we want the model to internalize.

**Prerequisite chains:** an accepted PR sits on 5–6 enabling merges that
landed first (the PR-DAG prefix). The episode condition includes a
**recent-history digest** (what landed in the last k merges touching the
module) — the same edit is a different action under a different history.

**Goalpost-drift test:** eval must include a TIME split, not only a repo
split — train on history ≤ T, evaluate on (T, T+Δ] of held-out repos. Static
holdouts cannot measure whether the model tracks moving constraints.
**Stakeholder drift** (owner/reviewer sets over time, CODEOWNERS history) is
conditioning metadata, not noise.

## 5. Architecture-conducive interface (model-agnostic gym API)

The gym does not care what decoder implements it. Contract:

```
observe(condition)            -> state          # read the evidence
reason(state, budget)          -> reasoning      # think: explicit text OR latent
propose(state, reasoning)      -> canvas diff    # write the edit
env.execute(diff)              -> feedback       # tests + rules + fate context
```

- **Normal AR LLM:** reason() = chain-of-thought tokens (or empty);
  propose() = left-to-right decode of the diff.
- **Plain dLM:** reason() = empty; propose() = remasking decode of the canvas.
- **Chintak (the target architecture):** reason() = looped-layer passes that
  build a latent concept state; propose() = NCM-level decode; the CfC liquid
  cell carries the state across reason() calls AND into the refinement, with
  Δt = the env's round gaps and the level-ladder gaps — one clock for env and
  architecture. The gym exposes Δt so the model can consume it.

The human drafting loop (user's analogy: read → think → write v1 → erase →
rewrite v2/v3 → final, judged by education/common sense) is ARCHITECTURALLY
NATIVE here, not an analogy bolted on: observe = read; loop passes = think;
NCM decode = write v1; remasking = erase; feedback-in-condition + re-decode =
rewrite; converged canvas = final; frozen backbone + evolution prior =
education/common sense. The API is forward-compatible: today reason() is
empty (pure dLM path through G1/G2); G3/G4 fill it with loop passes and the
liquid cell without the gym changing at all.

## 6. Repo-generic operation ("point it at any repo")

No hardcoded repo assumptions. A per-repo **probe** auto-detects at each sha:
test runner (pytest/unittest/tox/nox via config files), lint rules
(setup.cfg/.flake8/ruff/pre-commit → executable rule set), era pins (python
version from classifiers/setup.py, deps from lockfiles), module/import map.
Probe emits a **manifest** (machine check + human veto) → episodes. Same code
path for every repo; the manifest is the only per-repo artifact.

## 7. Graph layer: Graphify as the gym's world state (v0.3)

Tool: Graphify-Labs/graphify (Apache-2.0, PyPI `graphifyy`, py3.11+, tree-sitter
AST, ~40 languages, deterministic LOCAL code parsing — `GRAPHIFY_BACKEND=none`
keeps it code-only, no LLM, nothing leaves the machine; `graph.json` carries
`schema_version` + `graphify_version` for reproducibility).

**Role law: the graph is the STORE, never the CONTEXT.** Whole-repo graphs are
megabytes; the model's condition is a bounded VIEW of the graph. The global
context "stays in context" as EDGES (≈15 tokens per relation), not as code
text. Without the global slice, concept modeling fails (user law): a local
edit that severs or creates relations is only learnable if the relation
endpoints are visible while editing.

**Three-tier conditioning (fixed budget, community→local granularity):**
1. **Global tier** — community map + god nodes (Leiden subsystems, the
   most-connected concepts): dozens of tokens, constant-size for any repo —
   the megabyte graph's abstract.
2. **Regional tier** — the 3-site slice around the canvas: definition,
   encapsulation, consumption sites as node+edge+signature entries.
3. **Local tier** — the canvas subtree (full detail).
Truncation under budget: rank by (edge proximity, recency of change,
prerequisite-chain distance); drop the farthest regional entries first, NEVER
the global tier.

**Incremental re-index (never full rebuilds):**
- The graph at `sha_base` is a pure function of (repo, sha, graphify version)
  → content-addressed cache, built on demand only for episode shas, not every
  sha.
- Per refinement round: the applied diff names the touched files → tree-sitter
  incremental re-parse of those files only → dirty-symbol propagation
  (renames/ deletes re-resolve edges in affected neighborhoods). O(changed
  files), mirroring git's own changed-file design.

**Fast feedback lane (pre-test):** edge validation is near-instant vs
seconds-to-minutes for tests. A proposal that calls a deleted symbol or
imports a missing module shows as a DANGLING EDGE in the updated graph —
instant structural negative feedback BEFORE execution. Only structurally
sound proposals spend test budget. This is also how "relations get learned":
the feedback channel directly punishes relation-breaking edits.

**Edge-confidence discipline:** EXTRACTED edges (explicit in source) are
ground truth — usable in hard checks and rewards. INFERRED edges (resolved by
heuristics) are soft signals only — never gate on them.

**Context saturation accounting (user law: account for short windows):**
gym metric per episode = required-slice-tokens ÷ available-condition-budget.
Reported distribution per curriculum level. If saturation > 1 dominates,
concept modeling is STARVED and the architecture must answer: (a) compress
harder (structure tokens only in regional tier — cheap per the AST analysis),
(b) shrink regional tier k, (c) context-length extension in the fine-tune
(positional adaptation — costly, a gate decision, not a default). Saturation
is a measured covariate in every gate report from G1b on.

**PR-ripple mining:** Graphify's PR-impact analysis (per-PR subgraph deltas)
accelerates the §2 miner's cross-file episode extraction and §4 fate mining
(did the edited subtree's edges survive?).

## 8. Honest risks (named before they bite)

1. **Hunk-fit vs 48-token codec window** — real repo hunks often exceed 48
   tokens; the G1b hunk-fit measurement on the MINED corpus decides between
   hunk splitting, per-hunk sequential decoding, or the G1a-fail(b) fresh
   codebook branch. This is the single biggest known unknown.
2. **512-token condition budget** — the 3-site context rarely fits whole;
   context selection (which sites, which slices) becomes a measured
   ablation, not a vibe.
3. **API rate limits** — review/CI metadata is the slowest input; cache +
   resume + offline-first design. GPU-free: the miner can run NOW while
   Drishyam trains.
4. **Era correctness** — old shas need old interpreters/deps (repo
   pyenv/env per era, or dockerless pinned venvs); wrong-era execution = fake
   test failures that poison feedback.
5. **Scale honesty** — after filters: ~10⁴–10⁵ PR-episodes, ~10⁵–10⁶
   hunk-level pairs; sufficient for 88M-scale SFT, NOT for base-model
   training — which is fine, we fine-tune/assemble only.
6. **Fate-signal confounds** (§4) — survival ≠ quality (load-bearing ugliness
   survives; good code gets superseded by strategy shifts); kept as weights
   and covariates, never gates. Time-split eval shrinks the eval set —
   budget the horizon accordingly.
7. **Graph-layer risks** (§7) — INFERRED edges are heuristic, never gate on
   them; Graphify version must be pinned (reproducibility law extends to the
   graph tool); per-sha graph cache needs LRU discipline on 556 GB NVMe;
   context saturation > 1 on giant repos may force the compression ladder
   before any training starts.
