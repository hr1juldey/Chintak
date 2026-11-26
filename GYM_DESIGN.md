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

**Reward (mechanical only — no LLM judges):**
- tests: fail-to-pass rate on the episode's PR tests + module regression
- rules: the repo's OWN lint config + our ast-greek rule patterns (the
  "rules set in the codebase" context, made machine-checkable)
- diff minimality: patch size vs gold (smaller-same-pass = better)
- round efficiency: NFE consumed (decode steps), not wall-clock alone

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

## 4. Honest risks (named before they bite)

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
