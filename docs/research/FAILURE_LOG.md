# LNCM Failure Log — the chronicle of what we did wrong and what it taught us

**Why this document exists (user directive, 2026-11-27):** this is new work —
porting the NCM tokenizer (arXiv 2610.14162) to code editing at ~1/50 of the
paper's compute. The failure modes encountered here are not documented
anywhere else; they are findings. Publication plan: the negative results are
as much a contribution as the positive ones. Every entry traces to a commit.
Entry format: belief → action → measurement → root cause → fix → lesson.

---

## F1 — News-codebook on code: the vocabulary transfer assumption
**Date:** 2026-11-26 (G1a) · **Commit:** results/g1a_codec.json (FAIL)
- **Belief:** the released XSum tokenizer's compression mechanism might
  transfer to Python.
- **Measurement:** 1.5% window-exact roundtrip on our repos. Live probe:
  `def`→`author`, `bool`→`Last`, `False`→`05` — the codebook has zero Python
  vocabulary.
- **Root cause:** VQ codebooks are domain-locked; mechanism transfers,
  vocabulary does not. NCM authors never transferred codebooks either (fresh
  tokenizer per task).
- **Fix:** pre-registered G1a-fail branch — fresh codec on The Stack Python.
- **Lesson:** never assume representation transfer; probe it (cost: ~1 h).

## F2 — `parse_hunks` silently dropped hunks at file boundaries (deepest bug)
**Date:** 2026-11-27 · **Commit:** ac07592
- **Symptom:** harness oracle failed on click#1402 with tests RUNNING (not
  import error) — splice produced wrong content; 4 hunks in raw diff, 2
  stored.
- **Root cause:** pending hunk discarded at every `diff --git` line —
  EVERY episode had incomplete hunk lists; broken canvas splice and
  under-counted f2p nodes.
- **Fix:** append before boundary reset + regression test
  (`test_parse_hunks_keeps_hunks_at_file_boundaries`). Re-mined corpus:
  148→160 verified episodes.
- **Lesson:** the harness must self-test against its own oracle; a data
  pipeline bug silently corrupts every downstream number.

## F3 — The 0.0/50 retraction chain (three bugs stacked)
**Date:** 2026-11-27 · **Commits:** fd96ccc→retraction→canvas-holdout rewrite
- **Symptom:** control arm scored 0.0/50 — suspiciously perfect failure.
- **Root causes (three, stacked):** (a) stale editable install — venv pointed
  at a DEAD worktree, every import failed; (b) single-hunk splice made the
  task impossible (other gold hunks missing); (c) canvas was not load-bearing.
- **Fix:** canvas-holdout protocol (full gold applied, canvas reverted, model
  middle spliced, venv reinstalled from the live workspace). Valid control:
  **8% (4/50)** — click #1591, #1807, #1913, #1915.
- **Lesson:** a 0.0 result is a bug until proven otherwise; a baseline that
  can't succeed proves nothing about the system above it.

## F4 — The fake capacity arm (our most instructive mistake)
**Date:** 2026-11-27 · **Commits:** codec_probe rewrite + param asserts
- **Belief:** we were training a "120M" arm against the 60M.
- **Measurement:** both arms had IDENTICAL losses — because they were the
  same model. `n_layers` is the HEAD COUNT in the reference codebase, not
  depth. 60.63M params on both.
- **Fix:** real knobs (embed_dim, dec_layers) + param-count asserts in the
  training script so fake arms cannot slip again.
- **Lesson:** verify the experimental unit differs before running the
  experiment. Identical-arm runs are accidental determinism proofs, not
  comparisons.

## F5 — The 144M explosion, misdiagnosed for a day
**Date:** 2026-11-27 · **Commits:** codec_probe results; root cause in
106cbbc/09b3d44
- **Symptom:** VQ loss → 1e10 at ~2.6k steps, token-exact 68.6%→0.
- **Initial read:** "bigger models are unstable" — WRONG.
- **Actual root cause (measured later):** LR 16× too hot for batch 64
  (paper: 5e-4 @ batch 4,096; sqrt-scaled to 64 ≈ 6e-5; we ran 1e-3) + noisy
  EMA codebook statistics at small batch. Bigger batch is stabilizing, not
  destabilizing.
- **Lesson:** "capacity is unstable" is usually an optimization-scale
  diagnosis wearing a capacity costume. Check the recipe's batch/LR before
  blaming the architecture.

## F6 — Numbers-law violations (two, both mine)
**Date:** 2026-11-27 · **Commits:** 106cbbc (on record)
- Told the user the codebook had **200** cells; truth: 4,096 per level × 9
  levels ≈ 36.9k. The g1a utilization metric divided by 200 (mislabeled).
- Claimed training ran **bf16**; diagnostics printed `torch.float32` — the
  trainer never used autocast.
- **Lesson:** numbers stated from memory are numbers invented. The dtype/
  size of every organ comes from `next(model.parameters()).dtype` and
  param-count asserts, not from documentation memory.

## F7 — The parse-rate ghost (noise read as signal)
**Date:** 2026-11-27
- **Symptom:** cond_ast_parse fell 100%→75%→100% across evals.
- **Root cause:** the metric's denominator is only the gold-parseable subset
  (~dozens of 500 windows) — 75% vs 100% is a swing of ~a dozen windows.
- **Fix:** eval records `n_gold_parse` (the denominator) alongside the rate.
- **Lesson:** a metric without its n is a mood, not a measurement.

## F8 — Curve fits as false confidence
**Date:** 2026-11-27
- Three fits (logistic/power/linear) agreed the run lands ~70%. They were
  right — for a bad reason: same 12 noisy points, taken under a changing LR.
  Not independent evidence, and silent about the WHY.
- **Lesson:** extrapolation tells you where; only diagnostics tell you why.
  The why (dead codebooks, rare tokens) came from measurement, not fitting.

## F9 — Trainer edits landed with syntax checks only (user-caught)
**Date:** 2026-11-27 · **Commits:** 2f7484b, 3e8f8a6
- The user: "did you write tests, or are you editing code on the fly with
  wrong code in the middle?" Answer was: syntax check only. Same day, my
  `--accum` patch accidentally deleted `--eval-n`; the new tests caught it;
  the commit chain initially masked the failing exit code.
- **Fix:** 10 regression tests (CPU, 33 s) covering resume round-trip,
  stagnation detector, checkpoint schema, accumulation; launch law in
  GATES.md: no job >30 min without green tests + tiny-config smoke.
- **Lesson (user's law, now enforced):** a training pipeline that consumes
  5–6 GPU-hours must never run on code that was only syntax-checked.

## F10 — Accumulation ≠ codebook fix (external review catch)
**Date:** 2026-11-27 · **Source:** Claude Sonnet review; fix 4db5624
- **My plan:** gradient accumulation (16×64 = effective 1,024) fixes the
  noisy-gradient problem.
- **The catch:** the EMA codebook update happens in the FORWARD pass, per
  micro-batch — accumulation cleans gradients but leaves the codebook
  eating 16 noisy 64-sample updates.
- **Fix:** per-micro-batch decay 0.999375 (16 micro-updates ≡ one 0.99
  update) + LR 1.5e-4 (paper-scaled) for leg 2.
- **Lesson:** know which update path each mechanism lives on (gradient vs
  forward-pass statistics) before claiming a fix touches it.

## F11 — The gate was miscalibrated from birth
**Date:** 2026-11-27 (disposition pending user ruling)
- **Belief:** window-exact ≥ 95% is the codec gate.
- **Measurement:** the paper's own tokenizers: XSum 99.79%, LM1B 99.86%,
  WMT14 98.79% TOKEN-level — none would clear 95% at window level (~90–93.5%
  equivalent, our G0 measurement). Our gate was stricter than the paper's
  own best conditional-task artifact, on a harder domain, at 1/50 compute.
- **Lesson:** thresholds inherited from review instincts need anchoring to
  the reference artifact's measured performance before they gate anything.
- **Open:** gold-edit retention gate (downstream ceiling) proposed; threshold
  pre-registration is a user ruling.

---

## F12 — Window size inherited, never measured against the task unit
**Date:** 2026-11-27 · **Commit:** this measurement (results/task_unit_measurement.json)
- **Belief:** codec window = 48 tokens, 9 levels — carried over wholesale
  from the paper's XSum recipe (their per-task windows: XSum 48, WMT14 64,
  TinyStories 128 @ 12 levels). Never measured against OUR edit unit.
- **Measurement (53,128 functions in our 9 repos; 141 gold edit middles):**
  function median **157** tokens (p90 621); gold edit median **153** tokens
  (p90 401). At 48: **6.4%** of edits fit one window; median edit needs
  **3.19 windows**. At 128: **38.3%** one window, **82.3%** two.
- **Root cause:** recipe carryover substituting for task analysis.
- **Lesson:** window size is a task-unit decision; measure the unit before
  porting the recipe. Pre-registered v2 codec: 128 tokens, 12 levels
  (paper-native TinyStories config), all leg-2 corrections baked in from
  step 0.
- **User ruling (2026-11-27):** stay on the 48-token plan for the current
  campaign; window scale-up (128 → 256) is a LATER stage, gated on fidelity
  at each size. 256 would be a beyond-paper design (~17-19 levels by ladder
  extrapolation; no released config) requiring its own task-unit measurement.

---

# Findings (the positive ledger — original measurements)

## D1 — Small-batch codebook collapse in NCM-style tokenizers
**Date:** 2026-11-27 · **Commits:** 106cbbc, 09b3d44
Training the paper's exact 60.63M recipe at 1/64 of its batch size (64 vs
4,096) yields **9–39% codebook utilization** vs the paper's 62–90% — the
codebook is 60–85% dead per level. Reference code has no dead-code revival.
**This is, as far as we know, an unreported failure mode for NCM ports.**

## D2 — Error mass is the rare-token tail
90% of token mismatches are tokens with corpus frequency < 1e-4 (214
mismatches across 24,000 tokens; 193 in the rarest three buckets). Position
uniform across the window. Errors are an identity problem, not a structure
problem.

## D3 — Domain shift is reversed, not present
Our 9-repo dialect reconstructs BETTER (71.6%) than random Stack windows
(61.2%). The port to code favors the target dialect already.

## D4 — Contamination is present but tiny
9/500 eval windows are literal corpus rows (The Stack contains click/
pytest). Filter file + eval guard committed (21b3c77).

## D5 — Corpus hygiene
5.5% exact duplicate rows (2.28M of 41.67M windows) in the Stack sample.

## D6 — Leg 2: corrected batch statistics double the codebook and add +19pt
**Date:** 2026-11-28 04:10 · **Leg:** g1b leg 2 (15k updates, eff-batch
1,024, EMA 0.999375/micro, LR 1.5e-4→5e-5, warm-start from leg-1 best)
Window-exact **71.6 → 90.55** (best = final @15,000; +19pt in 7.7 h),
token-exact **99.75%** (paper Table 1 range: 98.79–99.86), stagnation
detector fired @12.5k (<0.5pt × 3 evals, plateau 89–90).
Codebook utilization on leg-2 weights (`codec_diag2_leg2.json`):
**stack mean 28.9 → 50.7%** (top levels 0.611/0.619 = paper's lower bound),
**repo mean 13.4 → 23%** (narrow 9-repo domain — inherently fewer codes).
D1's causal chain is now confirmed experimentally: batch statistics →
codebook health → rare-token coverage → window fidelity. Verdict vs the
95% window gate: still FAIL; gate ruler decision (window-95 vs token-parity
vs retention) open, awaiting user threshold ruling.

## F14 — Successive legs overwrite the shared results filename
**Date:** 2026-11-28 04:10 (caught at leg-2 completion) · **Fix:** same hour
The trainer writes every leg's verdict to the same
`results/g1b_codec_train.json`; leg-2's completion silently replaced leg-1's
record (leg-1's verdict was never committed — the only on-disk copy was the
live file). Recovered from the evening's terminal capture + MLflow record;
archive now at `results/g1b_codec_train_leg1.json`; the MLflow logger
matches summaries to legs by best-step, not filename. **Lesson: a filename
shared by successive runs is a silent single-point-of-data-loss — archive
per-leg at completion, and commit verdicts at completion, not later.**

## F15 — GPU preflight threshold below the machine's idle baseline
**Date:** 2026-11-28 04:11 (caught by the chain log) · **Fix:** 04:15
launch_leg3.sh refused to launch on a FREE GPU: its "GPU busy" threshold was
1,500 MiB, but this machine's idle baseline (desktop compositing + a 423 MiB
Drishyam remnant) measures ~1,526 MiB — 26 MiB above the line. Result: the
overnight chain exited after leg-2 and the GPU sat idle for ~4 minutes
(user's no-idle-hours directive violated). Threshold raised to 3,000 MiB
(a real training job is 5.7 GB); leg-3 relaunched at 04:15 with +9,000
updates to still land ~09:00. **Lesson: a resource guard must be measured
against the machine's idle floor, not assumed zero.**

## D7 — Leg 3: the corrected recipe's ceiling is ~90.5%
**Date:** 2026-11-28 08:52 · **Leg:** g1b leg 3 (+9,000 updates 15k→24k at cosine
tail ~8e-5→5e-5, full-state resume from leg-2)
Final 0.9035, best **unchanged at 0.9055** (leg-2's final); evals 89.65 /
89.95 / 90.45 / 90.35 — 9,000 additional updates bought nothing measurable.
Confirms: same-recipe continuation is exhausted; remaining window-exact gains
require mechanism levers (dead-code revival, corpus v2 variety), not more
steps. Empirical basis for the "no leg 4 of the same recipe" decision.

## D8 — Retention text-only: 53% of gold edits round-trip perfectly
**Date:** 2026-11-28 09:09 · **Run:** codec_retention --text-only, 141 gold
edits (19 test-only skipped), 633 windows, best codec weights (0.9055)
Per-episode window-exact: **mean 81.4%, median 100%** — bimodal: **75/141
(53.2%) fully intact**, the rest lose ≥1 window to single-token errors.
Per-episode token-exact mean 99.59% (min 93.2%); char delta median −3
(total 62,937→62,350 chars, −0.9%). Worst tail: single-window click edits
decoding to 0% (rare-token identifiers, D2). Implication: the 95%-window
inherited gate is unreachable at this recipe; the honest rulers are token
parity (MET: 99.74% eval / 99.59% gold-edit) and the full test-run retention
(threshold = user ruling, pre-registered before first full run).

## F16 — retention harness reassembly tail bug (biased D8 downward)

**Date:** 2026-11-28 11:5x · **Found by:** the 3-episode full-mode smoke
(Task 1.2 of the B→A plan — the smoke did exactly its job: click#1455 decoded
330 chars vs 332 gold with window/token-exact 1.0).
`codec_roundtrip`'s final backed-up window emitted its FIRST r tokens (a
duplicate of earlier text) instead of its LAST r (the true tail) whenever
`len(tokens) % 48 != 0`. Systematic: D8's −0.9% char delta and part of its
"one window off" tail class were this bug, not codec errors — **D8's 53.2%
fully-intact was a lower bound** (the bug only ever corrupted text, never
improved it). Fixed with `slice(-t, None)` for backed-up windows (both stats
and reassembly); regression-tested over 15 length classes with an
identity-codec fake (`tests/test_codec_roundtrip.py`, 16/16; full suite
26/26). Consequence: full retention numbers measured after this fix are not
comparable to D8's text-only numbers without this note.

## D9 — full retention (Option B): gate PASS on the honest ruler; the raw
number was a mis-specified denominator

**Date:** 2026-11-28 12:17 IST · **Runs:** `retention-full_strict` /
`retention-full_keep` (MLflow 5020, g1b-codec; ids in
results/g1b_retention_full.json) · 160 episodes, F16-fixed harness.

**Raw pre-registered number (keep arm): 44.6%** (37/83) — below the 0.60 fail
line. But the raw metric counted as codec failures: 38 episodes where the
audit's own gold check had exit=4 (stale F2P node ids — the module exists,
the test name does not — so even the untouched original edit cannot run the
recorded tests), and 8 harness subprocess crashes (fd/process exhaustion
late in the run, consecutive click episodes). A ruler where perfect input
still fails is not measuring the codec.

**Honest layer — gold-verified subset** (audit gold_f2p exit==0, i.e. gold
provably passes): **strict (no safety net) 34/40 = 85%**; **keep (bypass
net, deployment-realistic) 37/37 = 100%**. Zero identical-text failures, zero
env failures; the 6 strict failures are the known rare-token tail (D2/D8
mechanism: window-exact 0.5–0.92, single identifier windows). Both arms
clear the pre-registered 0.80 gate.

**Consequence for the delta bench:** the writer-FIM control recomputed on the
same gold-verified subset is **16% (4/25)**, not the raw 8% — the McNemar
comparison must be paired on this subset (and the 38 stale-node + 8 crash
classes are bench debt to fix before December's bench: they drop episodes
from BOTH arms).

**Branch per user ruling B-then-A: PASS → freeze codec, build nib SFT
harness.** STOP-POINT observed: user confirms before Phase 2 training.

---
*Maintenance law: every future failure gets an F-entry at fix time; every
diagnostic gets a D-entry at measurement time. No entry without a commit.*

## F17 — SFT trained a copier: unshifted gold as AR input (2026-11-29)

**Found by:** the morning demo's free-decode path. `nib.generate()` crashed on
partial prefixes (mask shape, fixed same morning), and reading the call chain
exposed the real defect: `g1c_nib_train.py` line 168 and the eval block both
called `model(ctx, task, tgt)` — the gold target fed **unshifted** as the tgt
input, with the block-causal mask allowing output j to attend input j. The
network's optimal solution was transcription, not generation.

**What it corrupted (all numbers from leg1, 2026-11-28/29):**
- overfit-10 PASS (CE 0.0002, 10/10) — a copier trivially memorizes: the
  falsifier did NOT prove generation wiring, only copy wiring;
- `decode_exact 0.766` = copy fidelity on val codes (fails on rare codebook
  entries never seen in train) — NOT an edit-generation score;
- `top5_acc 0.9996` — the answer was in the input; nearly meaningless;
- flat-line at 0.766 from checkpoint 1 (step 2500) was the tell: a real
  learner does not plateau at the first eval; a copier does, at its
  rare-code ceiling.

**Fix (commit this entry rides):** `shift_right()` in `src/nib.py` — AR input
at position j = code j-1, position 0 = pad — applied at the trainer's train +
eval calls and in `nib_overfit.py`; `generate()` rewritten on the same
contract. Regression tests: `test_shift_right_contract`,
`test_generate_consistent_with_shifted_teacher_forcing` (fails on the old
wiring by construction), plus the partial-prefix mask slice test.

**Lesson (general):** teacher-forcing metrics cannot distinguish copy from
generation when the label is also an input at the attended position. Any AR
trainer must be validated by a FREE-DECODE path (no label in input) before
its teacher-forced numbers mean anything. The falsifier ladder gains a rule:
the overfit falsifier must measure free decode, not teacher-forced argmax.

---

## F19 — Task-blind trainer: instructions loaded, then dropped (2026-11-29)

**Cost:** leg2 SFT, ~5.2 GPU-hours (10:40–16:00, 1,053 episodes), plus leg1's
data-poorness misdiagnosis — leg1's "saturation" was F17 *and* this.

**Symptom (the tell the user caught):** `decode_exact 0.0000` and
`free_decode_exact 0/4` at the first eval while teacher-forced train accuracy
hit 96% — a 64M model that memorizes 948 episodes has capacity; a model with
instructions has signal. A hard zero with a healthy train curve is not
"small model" or "data saturation"; it is a missing input.

**Root cause:** `g1c_nib_train.py` built/loaded the task-latent pool
(`task_cache_leg2.pt`, 1053×16×1536, mean |latent| 2.95) and **never assigned
it to the dataset** — `ds.task_pool` stayed `None`, so every `ds[i]` returned
`task = torch.zeros(16, 1536)`. The falsifier `nib_overfit.py` line 54 *did*
attach it (`ds.task_pool = pool`), which is why the falsifier passed 10/10
while the trainer trained blind. Two scripts, one contract, no shared
enforcement. The curriculum was also a silent no-op: with task already zero,
"copy phase" and "task phase" fed identical inputs.

**Empirical proof (not code-reading alone):** cache holds nonzero latents for
1053/1053 episodes; the dataset's task tensor after the trainer's exact load
path is abs-max 0.000000.

**What it explains:** val_ce 4.38 vs train 1.49 (un-inferable mapping without
instructions); top5 55% (the model learned the marginal edit distribution —
guessing the average edit, exactly what a task-blind learner must do);
decode_exact 0 (per-code accuracy ~0.4 compounded over ~40+ codes per episode:
0.4^40 ≈ 1e-16 — the arithmetic FORCES zero until per-code ≥ ~0.93).

**Fix (commit this entry rides):** central `attach_task_pool(ds, pool)` in
`src/nib_data.py` — hard crash on pool/dataset length mismatch (stale cache
must not silently misindex), hard crash on all-zero pool, no-op only on
explicit None (CPU/zeros ablation). Trainer now calls it immediately after
loading. Regression test `test_task_pool_attachment_f19` (assign / length
crash / zero crash / None legal).

**Lesson (general):** "loaded" is not "delivered." Any tensor that gates
learning must be asserted at the point of use, not assumed from the loader.
The falsifier/trainer pair must share ONE data path (the falsifier passing
while the trainer fails is the signature of a forked contract). New launch
gate: a preflight script walks every model input (ctx codes, task latents,
keep mask, shift, split disjointness) and prints measured magnitudes — a
long run is not allowed to start until every row is green.

---

## F20 — Impossible ruler: decode_exact demands 800-code perfection (2026-11-29)

**Cost:** misread of leg1 AND leg2 progress. Every "0.0000" panic and every
"76.6% success" was the same metric artifact from opposite directions.

**Root cause:** gold targets are always the FULL 800-code window — short
edits are tail-filled with EOS-filler codes (never code 0; mask is all-true
by design, `mask.sum()==800` on every episode; measured 59/59 sampled).
`decode_exact` requires ALL 800 codes exactly right. Per-code accuracy p
compounds as p^800: p=0.99 → 0.03%; p=0.999 → 45%. An honest learner at
1k-episode scale sits near p≈0.4-0.6 → the metric is arithmetically pinned
to zero. The copier "passed" it (76.6%) only because transcription of all
800 inputs is trivial. `generate()`'s pad_code=0 self-stop convention also
never matches a real target code — stopping is expressed as EOS-filler
codes, not 0.

**What it corrupted:** all decode_exact / free_decode_exact read-outs
(legs 1-2); the morning "saturation" diagnosis; the user's correct
instinct that "fully 0 is too much" was misattributed to model size.

**Fix (commit this entry rides):** eval now logs `val_top1` (teacher-forced
per-code accuracy) and `free_decode_top1` (free-decode per-code accuracy) —
the metrics that CAN climb honestly at our scale; decode_exact stays for
continuity but is read as a perfection index, not progress. Launch gate
(preflight_g1c.py) gains a gold-length row so an all-full-window dataset is
a visible fact, not a surprise.

**Lesson (general):** a metric that requires N independent successes is
p^N — compute the floor BEFORE trusting zeros. All-or-nothing metrics on
long sequences are perfection indices; pair every exact-match metric with
its per-position accuracy. The falsifier ladder holds: an overfit copier
and an overfit generator BOTH pass 800-code exact — only free-decode
per-code + val generalization separate them.

---

## F21 — Unbounded mining clones: the disk disaster (2026-11-30)

**What happened:** the never-stop miner (built 2026-11-29 night) cloned
2,101 repositories to data/repos with no disk budget, no size cap, and no
cleanup after episode extraction. Total: **454 GB** of clones against a
durable product of 163 MB of episodes — a **2,700:1
scaffolding-to-product ratio**. The disk hit 95% (44 GB free of 907 GB).
pl001 (launched 08:38, step ~500) died on an MLflow sqlalchemy flush
error when the disk pressure killed the DB write. The user ordered a full
stop; 2,101 clones were deleted (44 → 498 GB free, 575 GB after further
rulings); AIRA's re-derivable pathology cache (78 GB) went too.

**Root cause:** the miner treated *transient* scaffolding (a clone exists
only to extract episodes) as *durable* data. Nothing bounded the loop:
no free-space check before a clone, no per-repo cap, no delete-after-use,
no stop condition on the bank. "Get more data" was implemented as "clone
everything, keep everything."

**What it corrupted:** pl001's first attempt (~40 min lost; task cache
survived); the user's trust in autonomous mining; a panic deletion streak
(the raw Stack corpus went; the codec's lineage survived — verified
byte-identical, sha 20c7bdb684b09c56).

**Fix (commit this entry rides):** `src/storage_guard.py` — the F21 law
as code, 10 tests + 5 state-hardening tests, plus a live proof (a real
partial clone of Textualize/rich through the guard, deleted after use;
the starve gate blocks on the real bank: 17,309 episodes, trained 0):
1. **Disk floor 100 GB**, checked before EVERY clone — refusal, not hope.
2. **Partial clones** (`--filter=blob:none`) — history without blobs.
3. **Transient by construction** — clone → extract → ALWAYS delete in
   `finally` (success or failure); gym referee repos are the only KEEP.
4. **Per-repo cap 1.5 GB** — oversized clones abort and delete.
5. **Starve gate** — mining only while bank < 2× trained; a fed machine
   sleeps. Legacy non-KEEP clones found on disk are consumed once, then
   deleted (self-healing).

Also hardened: `PipelineState` now survives a corrupt/empty state file
(the disk crunch zeroed pipeline_state.json and killed the supervisor at
startup — the load sat outside the retry loop; state is derived, not
truth: degrade to defaults + warn).

**Lesson (general):** every transient resource must be bounded at
acquisition time — floor before fetch, cap on size, delete in `finally`.
A machine that cannot refuse work will eat its own disk. And measure the
scaffolding-to-product ratio of every pipeline stage: if it is 2,700:1,
the scaffolding is not data, it is debt.

## F22 — The freebie mask: half the exam was free points (2026-12-01)

**What failed:** the training/eval loss mask marked ALL 800 target
codes as content (`mask[:len(tgt)] = True` with len(tgt) always 800 —
`_encode` pads short golds to 4 windows with EOS-window codes). The
pad region is near-constant filler: it trained to 99.1% accuracy
while real content ran 37.4%. 39/64 val episodes are ~49% filler.
Every absolute score before 2026-12-01 (62.47 headline, 47.6 leg3)
blended real accuracy with free points; the training loss was equally
diluted — half the gradient budget taught predicting EOS-window
garbage.

**How it hid:** comparisons within the same mask stayed valid (pl001
> leg3 is real: same inflation both sides), so every promotion
decision was sound while every absolute number was inflated. The
dashboard "climbing" curve was partly the model getting better at
filler it had already mastered. decode_exact flickering at 1/1778 on
short (mostly-filler) episodes was the tell nobody read.

**What exposed it:** the owner's demand to decode the text. Decoding
GOLD episodes through the codec produced garbage tails ("UNUN...
L Water Daily") in 5/8 spot checks — investigated the mask semantics,
measured filler vs content accuracy directly, found the split
(99.1 vs 37.4).

**Fix (commits a211573, riding this entry):** `src/train_augment.content_len`
— the honest mask boundary from the F16 windowing law (ceil(n_ids/48)
windows carry content, capped at 4). `NibDataset.__getitem__` now
masks only real content. Known caveat kept on the books: golds
shorter than 48 tokens still carry intra-window EOS junk inside
their single content window (codec-level; a reason to prefer golds
>= 48 tokens in future mining filters).

**Lesson (general):** audit the mask before trusting the metric. A
loss mask is part of the instrument, not part of the data — a mask
that marks filler as content launders the headline. And the
interpretability probe the owner insisted on (decode and LOOK at the
text) was the only thing that could have caught it: no scalar on the
dashboard ever showed the split between 37% skill and 49% free points.

## F23 — Nib head lost to the nearest random direction (2026-12-04)

**Cost:** ~2.5 h of GPU and three training restarts on nib night; every
eval line read "tool top-1 0.37" (always bash, never END) and was first
misread as "needs more steps".

**Root cause:** the tied head was an UNNORMALISED distance over 151,936
embeddings: logits = (2hE - ||E||^2)/scale. The trunk's states are
trained to align with its table; the nib's are not. Measured at step
400 of the first run: ||h|| = 45 at the tool position and 127 one
position later; random CJK tokens won at 17.55 nats against END at
17.27. The nearest random direction in a 151k set grows with ||h||.

**Fix (a1db959):** cosine form, both sides L2-normalised, learnable
temperature starting at 0.05. Raw table kept on CPU for the input
projection only.

**Lesson:** a tied head over a frozen table inherits the table's
geometry, not the trunk's alignment. Normalise, and read the top-5
tokens at the failing position before touching the step budget.

## F24 — Embedding hub: END was 0.94 along the mean direction (2026-12-04)

**Cost:** one more training run (3,600 steps, early-stopped) with the
cosine head still flat at 0.36-0.39; the budget explanation was wrong
again (3.1M tokens at step 1,200 vs 0.56M for the first run's 1,000).

**Root cause:** the Qwen table is anisotropic (norm of the mean of the
normalised rows = 0.415). Any constant output direction scores highest
against hub tokens ('.py', '0', '/'), so the gradient toward a target
is diluted by hundreds of near-equal competitors. Overfit test, 16
fixed turns, 120 steps at lr 1e-3: END at position 1 reached 0.00
uncentred, 0.81-1.00 centred; input/output scale changes alone (gain 8,
GPT-2 scaled init) did nothing (0.00) or were erratic.

**Fix (319493a):** subtract the table mean before normalising
(`NibConfig.center=True`). Gain knobs kept, default off.

**Lesson:** a budget diagnosis needs an overfit test first. If one
batch will not fit, the step count is not the variable.

## F25 — END learned, then lost every 200 steps (2026-12-04)

**Cost:** two runs (l1_exact 0.27 -> 0.00; then 0.0 -> 0.105 -> 0.0025
with END targets at levels >= 2 down-weighted to 0.2).

**Root cause (two parts):** (1) ~60% of the loss mass was "predict
END", most of it at level 2-3 boundaries whose INPUT tokens corruption
replaces with random tokens (r ~ U(0,1)) - high-entropy noise dragging a
position-independent bias back and forth. (2) The nib had NO positional
encoding: level-1 slot 0 (tool) and slot 1 (END) differed only through
the token embedding, norm 0.67 against random block outputs of norm ~28
each - a 0.5% signal in the residual stream.

**Fix (ce327df, 6aededc):** END targets at levels >= 2 weighted 0.2;
temperature clamped at >= 0.030; position-in-level embedding (16 slots)
added next to the level embedding, same function in training and
serving.

**Lesson:** "the level embedding is learned but the token is not" means
the input that is learned is the one that is explicit. Make position
explicit too.

**Resolution (03:35, the third and real cause):** with both fixes above
the spike still returned: l1_exact 0.69 at step 800, 0.37 at 1,000 and
1,200. The END logit at slot 1 was 18.2 against bash 5.1 - END WAS
learned - and one token, `\tTokenNameIdentifier`, sat 0.1 nats above it
every time. Measured on the trunk's own table (`nib_end_iso.py`):
`<|im_end|>` has cosine **1.000** with thousands of other rows (the
chat specials and untrained Thai tokens are identical in the BASE
model), and 89,409 of 151,936 tokens have a neighbour above 0.5. A tied
head cannot rank a token first among its duplicates: the argmax lands on
an arbitrary twin and exact accuracy flips while CE falls. Fix
(4afbeb2): the nib's marker is `<|fim_middle|>` (nearest other token
0.434; neighbours are unused specials, not spaces). Result at step 200:
tool top-1 0.87, level-1 exact 0.87, level-1 CE 0.64 (4.3 before).
F24's hub and this entry's two fixes were real but secondary.

**Lesson:** before training ANY head tied to a frozen vocabulary, print
the target tokens' nearest neighbours. "Learned then lost" with CE still
falling is a tie, not forgetting.

## F26 — Night-chain supervisor bugs found only when the stages ran (2026-12-04)

**Cost:** a garbage alarms receipt (CE 12.26 on a fresh random model)
and a crashed exam stage; a nib server left holding the GPU.

**Root cause:** the alarms command never passed `--resume`, so it
evaluated an untrained model; in `stage_exam` the MLflow handle was
named `run`, shadowing `run(cmd, log)` -> UnboundLocalError before the
first episode; the server kill sat after the crashing line with no
finally.

**Fix (319493a):** alarms load the round's ckpt; handle renamed; exam
body in try/finally; the base arm's ledger is reused across rounds
(same locked episodes). Exam path smoke-tested end to end on GPU (2
episodes, rows, judge, exit 0).

**Lesson:** a stage that has never executed is untested code. Smoke
every stage on the real device with limit 2 before an unattended night.

## F27 — The teacher died silently; one worker killed by a work-dir race (2026-12-04)

**Cost:** the data engine was off from 22:48 (c0), 00:19 (c1), 00:20
(c3) and 01:07 (c2) until 02:41 - about 2.5 h of the 12-h window, ~200
episodes short of the ~880 projection.

**Root cause:** worker c3 hit `FileExistsError` in `checkout_base`
(rmtree then mkdir) on `runs/func/work/pip__6635`: the verifier shares
that tree. The other three windows' deaths are not logged at all - the
pipe-pane captured one window.

**Fix (84c0f12):** trajectory runner gets its own tree
(`runs/func/work_traj`) and `exist_ok`; launcher takes a timeout
(ceiling 07:40) and pipes every window to its own log. Relaunch at
02:41 with 4 workers.

**Lesson:** per-process logs or a death is invisible; two writers on
one directory is a race even when the window is milliseconds.

## F28 — A fuzzy patch doubled the key-export escaping (2026-12-04)

**Cost:** one teacher launch (02:40) ran with a malformed `GYM_API_KEY`
export; killed within a minute. A `pane_start_command` inspection
printed a fragment of the key into the agent transcript (reported to
the owner for rotation).

**Root cause:** a block-anchor fuzzy patch re-escaped backslashes in a
line that is itself escaping-heavy (`\\\"\\$(` became `\\\\\\\"\\\\$(`).

**Fix (ec9a22e):** restored the line byte-for-byte from git and applied
only literal single-token sed edits.

**Lesson:** never fuzzy-patch a line whose content is escapes; and never
print a process start command for a process that exports a secret.

## F29 — Teacher-forced accuracy is not generation (2026-12-04)

**Cost:** the whole night's metric ladder (top1, exact, CE) said 0.82-0.88
on level 1; the first free-running exam episode produced a garbage first
command (`grep -n "def/mail/mail/look.py django`), then edit/bash
alternation with wrong content for 12 turns, 1,024 tokens per action.

**Root cause:** every metric conditions on the gold prefix of the level
with corruption 0. In the harness the nib conditions on its OWN prefix.
One wrong token puts it off distribution; END stops firing and the action
runs to the cap (exposure bias). The structure it did learn is real: the
tool sequence, the alternation, the clean stop.

**Consequence:** at this rung the judge pass count is 0 on both arms and
says nothing; the verdict now reports paired behaviour (explore before
edit, verify after edit, clean stop, parse rate, turns) and the
teacher-forced numbers are labelled for what they are. Content quality
is a size-and-data question (nib-L/XL, ~1,000-pass pool), and a
free-running metric (per-level exact match under own-prefix decoding)
is owed before the next rung is believed.

**Lesson:** a head that must generate needs one measured number produced
by generating. Add it the day the head is written, not the night it fails.

## F30 — A passphrase prompt froze a worker in state T (2026-12-04)

**Cost:** one teacher worker dead 55 minutes, twice (02:55, 03:47),
~10 episodes; found only because its usage file stopped moving.

**Root cause:** an episode setup tool printed `Enter PEM pass phrase:`
(OpenSSL reads /dev/tty directly, so `< /dev/null` does not help). Inside
a tmux pane the read raised SIGTTIN and the runner sat in state `T`
(wchan `do_signal_stop`) with a defunct harness child.

**Fix (4e98c8f):** each worker is a generated script run under
`setsid -w`, own session, no controlling terminal; the prompt fails and
the episode errors out.

**Lesson:** `ps -o stat` showing `T` on a worker is a tty signal, not a
hang; a worker whose usage file has not moved for 10 min while its
peers' have is stuck, not busy.

## F31 — An agent's `git stash` reached the main repository (2026-12-04)

**Cost:** 13 of 23 nib-arm exam ledger rows (06:04-06:49) were written to
an orphaned inode and lost from the file (recovered from the runner's
stdout, without event dumps); every uncommitted edit in Chintak was one
agent command away from being stashed or hard-reset. Demonstrated live:
a `git stash` from a `.git`-less work tree stashed this session's own
uncommitted patches.

**Root cause:** the episode work tree (`runs/func/work_traj/<repo>__<pr>`)
sits INSIDE the Chintak repo and has no `.git`. The nib's bash commands
(learned from the teacher's distribution) include `git stash` /
`git reset`; git walks up from cwd, finds Chintak's `.git`, and operates
on the main repo: tracked files get replaced (new inode) while the
runner's append handle keeps writing to the old one. Signature in the
main reflog: `reset: moving to HEAD` once per episode.

**Fix (9afaade):** every work tree is now its own repository
(`git init` + base commit, 1.9 s for django) so agent git commands stay
inside the episode and `git diff` works for the agent; plus
`GIT_CEILING_DIRECTORIES` in the harness environment so git can never
search above the work trees. Verified: a stash of a tracked file inside
a work tree reverts it there and leaves the main reflog unchanged.

**Lesson:** an agent's cwd is a trust boundary. Anything the agent can
run with a "walk up to find a repo/dotfile/config" rule must find its
OWN instance of that thing before it can find yours.

## F32 — One model for tool, path and text collapsed to the marginal tool (2026-12-04)

**Cost:** three training attempts in 35 minutes of GPU (12:05-12:40), and
the "one joint model" form of the codebook head was abandoned. The joint
trainer (`scripts/nib_train_codes.py`) is kept for the record only.

**Belief:** a 16-layer head with a code head for the text levels would
learn tool, path, old text and new text together from 8,372 turns.

**Measurement:** every attempt, validation tool top-1 fell from 0.895 at
step 200 to 0.60 at step 400 and stayed there: 0.60 is the share of the
most frequent tool, i.e. a constant answer. Identical under lr 1e-4 and
2e-4, tool weight 1 and 3, fine-code weight 0.5 and 0, clip 5. The
token-only nib on the same turns reached tool 0.845 (step 4400).

**Root cause:** a turn carries about 592 code positions (mean) against 2
positions for the tool level, in one summed loss. The shared blocks are
pushed by code noise before the tool level consolidates. The grammar-mask
fix (raw slot) removed target masking; it did not change the imbalance.

**Fix:** split form. The frozen nib-L (step 4400) supplies tool and path;
a separate 6-layer CodeDecoder (80.9M) emits the code levels
(`scripts/nib_train_cd.py`). Tool calling cannot be damaged by
construction. The decoder reached next-code top-1 0.205 (new text) and
0.197 (old text) on its best checkpoint (step 3600, early stop at 4,500).

**Lesson:** when one loss sums levels of very different length, the short
level dies first. Freeze what already works before adding a long, noisy
objective to it. Open item: no collapsed attempt was left running as a
control, so recovery after step 640 was never measured.

## F33 — An edit with an empty anchor reported success (2026-12-04)

**Cost:** none in a ledger. Found by a test 40 minutes before the first
exam of the codebook head, whose free samples carry an empty old text in
2 of 3 turns.

**Root cause:** `Workspace.edit` appended the (oldText, newText) pair only
when both were non-empty. An empty oldText, or an empty newText (a
deletion), became a silent no-op answered with "replaced 0 block(s)". With
an empty file, `count("") == 1` would have inserted the text at the top.

**Fix:** an empty anchor fails with the cause named; an empty newText is
a deletion; an empty edits list answers "no edits given". Test:
`tests/test_tolerant_edit.py::test_edit_with_empty_oldtext_fails_and_leaves_the_file_alone`.

**Lesson:** a tool answers with what it did. "Replaced 0 block(s)" is a
success message for nothing, and a head trained against it learns that
editing needs no anchor.

## F34 — The server ran out of memory at 12k tokens: the LM head was computing logits nobody read (2026-12-04)

**Cost:** the first nib-codes exam attempt died inside its smoke episode
(104 turns, the conversation reached 11,988 tokens); no ledger row. Any
earlier nib exam whose conversation passed about 12k tokens would have hit
the same wall.

**Root cause:** `_trunk_states` called the full `AutoModelForCausalLM`
wrapper to obtain hidden states. In transformers 5.24 the wrapper applies
the LM head to every position: [tokens x 151,936] logits, 6.79 GiB at the
24,000-token cap, 3.43 GiB at 12k. The states are read from
`.hidden_states[-1]`; the logits are never used.

**Fix:** call the body (`self.lm.model(...).last_hidden_state`). Measured:
identical states (max abs diff 0.0 at 2,000 tokens); peak 4.69 GB at the
cap; the old path runs out of memory at the cap even with the GPU otherwise
empty.

**Lesson:** the "causal LM" wrapper is a head on top of a body. When only
the body is read, call only the body. An out-of-memory that appears "at
long contexts, sometimes" is a logits tensor.

## F35 — The normal baseline had never run once: four defects, one of them silent (2026-12-04)

**Cost:** none to a ledger; 25 minutes. Found when the baseline's first
real launch was attempted (13:49).

**Defects:** (1) `load_rows` returned the validation indices under a key
that a count of the same name overwrote (crash: 'int' object is not
subscriptable). (2) The loss received a [1, T] target where cross-entropy
wants T (crash). (3) SILENT: the model was fed the context without the
action tokens, so only the FIRST action token of every turn carried a
training signal. A baseline trained this way would have looked far worse
than it is, and the comparison would have been a lie. (4) Validation ran
with gradients on (out of memory at a 4,096 context).

**Fix:** indices under their own key; targets flattened; teacher forcing
(`context + action[:-1]` predicts the action); validation under
`no_grad`; the trainable-parameter count is now A and B only (18.46M; it
was reported as 1,328.72M); an out-of-memory guard retries an example on
the last 2,048 context tokens, then skips it and counts both. Smoke: 200
turns, rc 0, peak 4.7 GB.

**Lesson:** a comparison arm needs the same smoke test as the candidate
before its number is quoted. "Written and unit-tested" (the LoRA had three
passing tests) is not "it ran".
