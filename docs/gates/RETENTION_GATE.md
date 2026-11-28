# RETENTION GATE (Phase B) — pre-registered 2026-11-28 11:39 IST

Written BEFORE any full-run retention numbers exist. Only the 3-episode
full-mode smoke (harness-integrity check) may run before this commit.

## What is measured

Full retention run, Option B (user ruling 2026-11-28: "choose option B and A",
practicality criterion = "at least the code compiles or runs without any
error"). Gold edit text -> frozen codec -> decoded text spliced into the
episode's repo at the FIM middle -> the episode's REAL F2P pytest nodes run.

- Checkpoint: `runs/codec/best.pt` (leg-2 best: window-exact 0.9055,
  token-exact 0.9975).
- Episodes: the locked set — 141 with parseable gold (19 test-only of the 160
  are auto-skipped by `pass_episodes()`; they count in `skipped`, not in the
  denominator).
- Arms:
  - `full_strict` — decoded text as-is (codec ceiling).
  - `full_keep` — failed windows bypass to literal gold (deployment-realistic:
    what the refinement loop fixes). **Primary gate metric.**

## Decision rule (threshold delegated by user, chosen: 0.80)

retention = passed / (episodes - skipped), keep-failing arm.

- PASS >= 0.80 -> Phase 2 (freeze codec + nib SFT harness per plan
  `.hermes/plans/2026-11-28_112824-chintak-b-then-a-nib.md`).
- WEAK in [0.60, 0.80) -> Phase 2 proceeds, flagged `weak-retention` (D9 +
  MLflow tag), and the two cheapest Phase 2' levers (dead-code revival,
  corpus v2) are scheduled BEFORE the overnight nib SFT (a codec change
  invalidates an SFT done against the old codec).
- FAIL < 0.60 -> Phase 2' only.

Strict-arm number is recorded as the codec ceiling; it is NOT the gate.

## Output contract

- Per-arm MLflow runs on port 5020, experiment `g1b-codec` (`retention-*`),
  live per-episode metrics.
- `results/g1b_retention_full.json` (new file; F14 law: no overwrites).
- D9 entry in `docs/research/FAILURE_LOG.md` at measurement time, with a
  commit.
- STOP: report the number + branch decision to the user before Phase 2
  launches any training.

## Fallback pre-registration (if mining in Task 2.6 yields < 500 clean episodes)

Synth-edit augmentation: apply gold-hunk-style edits to fresh The Stack files
at the measured edit-length distribution (median 147). This substitution is
declared here, not at bench time.
