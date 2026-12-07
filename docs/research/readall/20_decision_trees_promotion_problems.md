# 20. DECISION_TREES_PL003.md (118, 1 Dec), PROMOTION_CONTRACT.md (106, 30 Nov), GENERATED_PROBLEMS_AND_JUDGES.md (48, 5 Dec), read first-hand

## DECISION TREES: the four measured inputs (night of 1 to 2 Dec)
- Oracle (L11-14): HEAD-BOUND, 59 of 64 die at code 0 with gold in the latents; ratio 0.71x; the gain
  probe flat at k in {0.5..8x}: "no weight-space shortcut".
- Decode sweep (L15-21): first-code any-hit 25% at T 0.8 / K 16 (2.5x greedy 9.4%); "sampling+selection is
  a real multiplier to STACK on a retrained head, not a rescue"; PARALLEL-WINDOW DECODE 0.4% against
  sequential 5.6%: "this head is sequential-only; NCM-style parallel generation needs a retrained
  multi-level design (rung-2 question, measured)".
- AR control (L22-28): the trunk's own native FIM through the same codec referee 4.2% content per-code, 61
  of 64 die at position 0, zero text-exact: "The per-code exact-reproduction framing is a wall for ANY
  generator at this granularity (the first code is a VQ-fingerprint of the whole 48-token window). The
  product referee must be the F2P tests, not per-code exact."
- Net (L34-41): Branch A stands; the per-code free-decode gate was never a reachable product metric.
- Branch A recipe (L60-71): content-only mask, first 8 codes weighted 4x, conditioning corruption (random
  same-level code replacement, mean rate 0.25, linearly decreasing; sweepable 0.1 / 0.25 / 0.5); kill if
  honest content top1 < 37.4 at step 3,000.
- GPU budget (L96-108): the retrain never needs a contiguous block: time-slicing with tag-matched resume.

## PROMOTION CONTRACT (written before any rung-2 code)
- Exam frozen (L3-5): 160 locked episodes, 3 seeds, paired McNemar, referee = tests pass. "Data cannot
  buy promotion: architecture must."
- Verdicts (L15-22): PROMOTE iff paired delta > 0 (p < 0.05, consistent across 3 seeds) and the
  positional-binding failure class shrinks; INVESTIGATE iff delta > 0 but the class is flat ("the win came
  from capacity, not fusion"); STOP iff delta <= 0: "Negative result is ledgered and published. No retry
  with more data."
- Floor guarantee (L26-29): "distillation bridge: warm-start the rung-2 head from rung-1 weights
  (`src/weight_transfer.py`, skip=['task_proj']), then train ONLY the adapter to reproduce rung-1's
  outputs through the new body. Rung-2 cannot start below rung-1's level by construction."
- Rollout-track gate (L49-62): rung 2 must beat rung 1 on FREE decode, not val_top1 alone (pl001: val_top1
  47.6 to 62.47 while free decode sat at 8%).
- ONE-WRITER LAW (L64-90, owner doctrine 1 Dec 20:40): "In production, NO autoregressive head writes
  anything. The NCM head is the sole generator... keeping a second (autoregressive) head as a drafter in
  front of it is not an acceptable product shape, it is a crutch that hides the deficit." Refinement
  (21:00): the AR head has two LAB roles and zero production roles: CONTROL ARM and INTERPRETABILITY
  PROBE. "The law forbids the AR head in the PRODUCTION writing path. It does not forbid measurement."
- Consequences (L92-106): any fix for the cold-start deficit must land IN the head (decode-regime change,
  scheduled sampling, RFT on own rollouts, on-policy correction RL); dLLM papers find nonzero temperature
  and confidence-based remasking improve code quality.

## GENERATED PROBLEMS AND JUDGES
- X-Coder 2601.06953 (X-Coder-14B: 67.5 avg@8 on LiveCodeBench v5, +40 over its base, synthesised
  artifacts only); rStar-Coder 2505.21297 (418K problems, 580M verified solutions; trained Qwen 1.5B to
  14B); KodCode 2503.02951 (384K questions); TACO 2312.14852 (25,443 train, about 52 tests a problem);
  BigO(Bench) 2503.15242; Absolute Zero 2505.03335.
- For us (L28-41): "Every one of them judges the way we do: run the code, read the tests. No learned
  judge."; "Tests are the weak point everywhere"; "None of them is an NCM. The training side is public
  and solved. The concept side is ours."; KodCode-style short functions = the first writer stage.

## What the proposal must say (two owner rules meet)
- OPEN DECISION for the owner, stated on the page: the one-writer law (1 Dec: no AR head writes in
  production) against the correction loop (5 Dec: suspect positions "rewritten through the body's own
  output layer"). The page follows the later rule for SUSPECT POSITIONS ONLY, after the code pass, never as
  a drafter in front; the token head is otherwise the control arm and the probe. The owner's word settles it.
- Parallel decoding failed in v1 at one level per window (0.4% against 5.6%); the multi-level design is the
  measured answer to that, not an assumption: coarse levels constrain the fine ones.
- The product referee is the fail-to-pass tests; per-code accuracy is a diagnostic (A_writer), never the gate.
- Weight transfer, honestly: the v1 nib's tensors do not fit the new shapes and are not carried; its
  measured plan numbers (tool 84, file 83 of 100) are the bar for the new plan heads. A body swap keeps the
  bridge only as distillation (match the old writer's code distributions on the same pages), because no
  tensor of the old width fits the new one.
