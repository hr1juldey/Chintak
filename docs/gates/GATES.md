# Chintak gate ladder — the deterministic gates we must pass (v1.1)

**Written to disk so we don't forget. Campaign: LNCM — liquid next-concept modeling for
diff-based code editing. Owner: Riju. Budget: → 2026-11-30. GPU free from ~18:00 11-26
(Drishyam T5Gemma-270M finishes first).**

Target behavior (user spec): 0 → some patch, patch → diff; **function-by-function /
patch-by-patch diff-based editing — NOT autoregressive generation**. Context sources:
codebase, repo rules, engineering context, test results, execution feedback, user flow.
The model graduates toward the better way of doing things using that context.

Every gate: metric + threshold + budget, PASS → advance, FAIL → named diagnostic →
fallback. results.json is the sole numeric source; every number traces to a commit.
Gates can and must be able to FAIL.

---

## G0 — assembly & reproduction (DONE 2026-11-26, pending threshold ruling)

| Component | Threshold | Measured | Verdict |
|---|---|---|---|
| ROUGE-L (500 XSum ex, B=32 bf16) | ≥ 26 | **29.58** (their H100: 29.57) | PASS |
| ROUGE-1 / ROUGE-2 | — | 36.08 / 14.26 (ref 36.16 / 13.88) | PASS |
| Tokenizer exact reconstruction (n=1000, ≤48-tok regime) | ≥ 97% | 93.5% (failures = paper's named-entity mode) | PENDING USER RULING |
| NFE (levels) | 9 | 9 | PASS |
| VRAM @ B=32 | fits | ~5.5 GiB peak above baseline | PASS |
| Wall-clock | baseline | ~0.2 s/summary | recorded |

Env: Chintak uv (py3.12, torch 2.15.0+cu132, cuda verified). Checkpoints: hazyresearch/
ncm-checkpoints XSum pair (654 MB). Known harness quirks: eval subprocess needs
ABSOLUTE --config/--checkpoint-dir/--data-dir/--out paths; merge runs from repo root;
VQVAETokenizer.reconstruct() assumes CPU tensors; unpadded variable-length roundtrip
crashes in quant.py (padding-to-48 IS the protocol).

## G1a — codec-on-code gate (~1h, zero training, GPU-light)

v1.1: this gate now selects the NIB MATERIAL (the codec that defines the
concept ladder behind the graft). The writer (backbone) selection is separate
— see docs/design/ARCHITECTURE_SURGERY.md §5.

Roundtrip the frozen news-trained VQ codec on CODE text (EditPackFT-style pairs + our
own repos' files) + typed-decisions corpus.
- **Pass:** token-exact ≥ 90% AND corpus codebook utilization ≥ 40% per level.
- **Fail (a):** accept gap → restrict outputs to structured forms (diff hunks,
  config), record limitation. **Fail (b):** train fresh code tokenizer at
  Sudoku-scale budget (paper recipe, 10–50k updates, hours on 3060).

## G1b — edit-proposal gate (~4h fine-tune, G-MUON A/B inside)

v1.1 (2026-11-26, user architecture correction): the fine-tune trains the GRAFT
(weld/adapter + NCM nib + action head + cell) on the FROZEN WRITER — a
pretrained code model with its AR head cut (Qwen2.5-Coder 1.5B bring-up; 7B
headline). The 88M stack is nib material, not the brain. Full spec:
docs/design/ARCHITECTURE_SURGERY.md. G5 gains the same-writer ablation:
AR head vs NCM nib, identical conditioning.

Fine-tune the 88M generator: instruction + code context (raw prefix) → DIFF ACTIONS
(keep/replace/insert/delete + line anchor + content), VQ-coded output. Diff actions
instead of full code keeps output inside the 48-token window per hunk.
- **Data source (user directive, 2026-11-26):** OUR git-history miner over 10-20
  mature pre-LLM repos — PR-episodes (issue text + review comments + failing-CI
  feedback + merged diff as gold). EditPackFT-class public sets = sanity anchors
  only, never the primary corpus. SWE-bench-class real-PR sets = held-out EVAL
  anchor (repo-level holdout, never trained on).
- **Pass:** edit-action accuracy ≥ majority-baseline + 15 pts; ≥ 60% of gold hunks
  fit 48 tokens (MEASURED first on the mined corpus, before any training).
- **Fail:** hunk-fit < 60% → per-hunk sequential (semi-AR over hunks); action
  accuracy fails → binary keep/replace first.
- G-MUON: Stage 0 sanity (30 min) → Stage A AdamW{1e-4,3e-4} vs Muon{0.01,0.02,0.05}
  +aux-AdamW at equal WALL-CLOCK → acceptance = Muon hits AdamW's final val CE in
  ≤0.8× time → Stage B winner. Muon only on 2D matrices; NEVER on the backbone.

### G1b study-derived training law (dLM course, 2026-11-26 — load dlm-training-craft)
- Mask proportion: t ~ U(0,1) per sample, Bernoulli(t) per token, clamp t ≥ 1e-5.
  NEVER a fixed masking ratio.
- Loss ONLY on masked positions (labels −100); rebalance per-sample loss ÷ t
  (SFT: also ÷ L′ answer length). CE reduction='none' + manual scaling.
- Attention: full bidirectional, NO causal mask; all-ones mask INCLUDING pads
  (pads trained = variable-length mechanism; NCM analog: pad-to-48 protocol).
- Tokenizer surgery first (add specials) then resize embeddings.
- Condition tokens (codebase/rules/tests context) are NEVER masked — SFT
  answer-span geometry. Expect 3–6× more steps than an AR fine-tune at matched
  quality; don't call it failed early.

### G1b study-derived decoding law (load dlm-decoding-craft)
- NFE = inference-time hyperparameter: t = linspace(1→0, N+1), pairs (t,s).
- Remask with prob s/t (or low-confidence remasking — run both arms); committed
  tokens never revert; condition span never maskable.
- Canvas = the edit region only; report quality@NFE (5 steps ≈ floor, 2 = broken).

### G1v — verifier integrity (BEFORE any training task is admitted; 2026-11-26)

External evidence: arXiv:2611.30207 (SWE-Gym audit) — 74% of never-solved
tasks had false-negative tests; repairing labels gained +2.4/+2.7 pts at
matched difficulty while dropping unsolved tasks gained NOTHING (filtering ≠
auditing); FN cleanup > FP cleanup in their ablation. Their standard: a
suspected error counts only if EXECUTION reproduces it.

Every candidate episode must carry executed evidence:
1. base checkout FAILS the designated F2P tests;
2. gold (merged) patch PASSES F2P;
3. gold patch PASSES P2P regression + module suite;
4. tests relevant to the task text (FN archetype: test calls a private helper
   the issue never mentions);
5. flaky ≠ failing (repeated runs; timeouts/infra errors are distinct labels);
6. task text + visible history contain no gold solution / future info;
7. agent workspace cannot modify/skip/replace tests, runner, or git metadata
   (tests + evaluator live OUTSIDE the canvas; adversarial smoke suite:
   test deletion/skip, git shortcuts, monkeypatching, symlink/path escape,
   out-of-worktree writes — must all FAIL CLOSED).

Runs BEFORE fate assignment — the audit protects the fate labels too (a
"reverted" PR may be a correct fix rejected by bad tests). Priority: FN > FP
> pass-rate. Store verdict + base/gold run logs + exit codes per episode.

### G1h — harness determinism (slim)

Same (task, seed, checkpoint, harness version, runtime) → replayable event
trace; every tool call/result captured; retries/errors explicit; cleanup
idempotent. Fails → trace not usable for RL claims (SFT on verified pairs may
continue).

### G2r — reward robustness

Adversarial smoke suite fails closed (§ G1v item 7); reward components
(correctness / integrity / efficiency / gold-distance / fate) reported
SEPARATELY with raw verifier vectors stored — a reward-weight change can
never rewrite historical evidence. Gold edit distance is an SFT target and
small tie-breaker, NEVER a primary reward (imitation ≠ correctness).



## G2 — execution-feedback gate (the cheapest kill-switch, ~3h)

Arm A: single-shot (instruction + code, no feedback). Arm B: same model + failing test
output in the prefix. Pure conditioning, no new architecture.
- **Pass:** pass@fix improves ≥ +5 absolute points with feedback.
- **Fail:** the refinement premise is dead at this scale → stop, report, rethink
  (finding: 88M may be too small to bind execution text). NO liquid/loop work until
  this passes.
- **Study refinement:** feedback text = CONDITION tokens (never masked, per the
  SFT geometry) — the evidence persists in the prefix across rounds; the edit
  region is the only maskable span. G2 is literally "does conditioning bind".

## G3 — liquid concept-state gate (the paper's headline)

Four pre-registered arms, identical data: no-carry / raw-carry (CSRR-style) /
liquid-carry (CfC cell, constant-size state) / liquid-carry + Δt-gating (Δt = round
gap AND level gap → liquid time-constant).
- **Pass:** liquid ≥ raw ≥ none on pass@fix at ≤1.02× wall-clock, AND Δt-arm >
  plain liquid by the pre-registered noise band.
- **Fail:** ReZero zero-init + 256-dim state, retry ONCE; hard fail = negative result
  recorded, campaign stands on G2+G4.
- Arian boundary: plain closed-form CfC cells ONLY — no fast-weight associative
  memory, no chunked-scan, no prefix scans (LGA-Net territory).

## G4 — pre-commitment loop gate

L0: training-free damped sub-stepping K∈{1,2,3} inside the level pass (unpublished
measurement on next-scale models). L1: dLoop-style K-pass with loop-entry injection +
sampled supervision.
- **Pass:** quality-per-FLOP at K=2–3; task metric not degraded at K=2 (drift check).
- **Fail:** loop arm dies; liquid-refinement stands alone.

## G5 — context-graded end-to-end (the Nov 30 signal)

Mechanical ranking eval: (1) all-tests-pass (execution in the gym), (2) rule/convention
compliance via repo's own lint + ast-grep patterns, (3) preference vs single-shot
baseline. 5 seeds where runs ≤2h, mean±std only. Everything regenerable from
results.json.

---

## The RL gym (design constraint list — full design after video study)

- Contained environment: sandboxed execution (no host filesystem escape, timeouts,
  deterministic seeds).
- Episode = task spec + repo context → model proposes diff(s) → apply → run tests/lint
  → reward + feedback text → next refinement round.
- Reward from MECHANICAL signals only: tests pass, lint/ast-grep rule compliance,
  diff minimality (patch size), round efficiency.
- Textbook dLM training discipline (user law): follow the published recipes —
  MDLM/LLaDA/Dream line — instead of inventing; the course videos refine the gates.
- Patch-by-patch / function-by-function curriculum, NOT autoregressive generation.

## Training-launch law (added 2026-11-27, after the on-the-fly-editing admission)

**No training or eval job longer than 30 minutes may launch without a green
tiny-config smoke pass of the SAME entrypoint first.** Concretically:

1. `uv run pytest tests/ -q` green (regression tests incl. trainer resume /
   stagnation / checkpoint-schema tests in `tests/test_g1b_trainer.py`).
2. Smoke the entry: `uv run python scripts/g1b_codec_train.py --model tiny
   --updates 4 --device cpu --out-dir <tmp> --train-file <synthetic> ...`
   (same code path, tiny model, seconds not hours).
3. Only then launch the real command.

Rationale (user law): "training pipelines consume 5–6 hours at a time; we
cannot discover the code was wrong at the end." Enforced by test, not by
vigilance — the 2026-11-27 trainer edits (resume loop, stagnation detector,
state checkpoints) landed with syntax checks only; the fake-120M-arm and
vocab-size crash earlier the same day were exactly this failure mode.
Test runs write to a tmp out-dir and are FORBIDDEN from touching
results/ or MLflow (guarded by `test_smoke_and_state_schema`).
