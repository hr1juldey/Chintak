# DECISION TREES, pre-registered 2026-12-01 23:00

Every branch pre-planned so GPU time is never spent deciding, only
measuring. Oracle completes ~00:30; its verdict selects a branch below.
No new GPU work launches after the oracle tonight - the GPU returns to
the owner. All CPU-side prep (trainer patches, scripts, tests) builds
tonight so each GPU job below is a single launch command.

## Inputs (in measurement order)

1. ORACLE VERDICT (tonight ~00:30) - ratio = oracle survival / real
   survival (real = 0.0001, so any nonzero oracle survival dominates).
2. DECODE SWEEP (next GPU window, ~1-2 h, zero training): temperature
   {0.2, 0.4, 0.6} x best-of-K {4, 16} on the 64-episode ledger set;
   metric = first-code accuracy + free-decode per-code on content.
3. AR CONTROL ARM (next GPU window, ~1-2 h): writer's own AR head, FIM
   middle generation from the SAME 16x1536 pooled latents + episodes,
   graded by the same referee; predicted-through-codec for symmetry.
4. BENCH Dec 3-4 (pl001 vs leg3, 160 episodes, 3 seeds, McNemar) -
   honest metrics only (content-scored; free_decode gate per contract).

## BRANCH A - HEAD-FAULT (oracle fails to rescue; current trend 32/64
survival 0.000; AR control WRITES from same latents)

The conditioning is usable; the NCM head fails to read it at the start.
ACTION: pl003-retrain, config pre-registered as pl003-head-start:
- loss: content-only mask (pad/EOS-window positions excluded) + first-8
  codes weighted 4x + conditioning corruption (random same-level code
  replacement, mean rate 0.25, linearly decreasing across windows;
  NCM-paper method, rate sweepable {0.1, 0.25, 0.5})
- data: same 17,309 episodes (comparability with pl001)
- budget: 25k updates, eval every 1,250, resume-interruptible (the
  supervisor already does this; GPU can be time-sliced with the owner's
  work - stop any time, resume tag-matched)
- GATES (pre-registered): kill if honest content_top1 < 37.4 (pl001
  true baseline) at step 3,000; success = content_top1 > 45 AND median
  first-error position > 5 AND free_decode_top1 > 20 (content-scored)

## BRANCH B - BODY-FAULT (oracle rescues: survival jumps to >= 3x any
nonzero rate, or AR control also fails to write)

The latents under-inform. ACTION: rung-2 graft moves ahead of head
retraining:
- graft day: first try Plato's Key alignment (rotation + scale, closed
  form, ~5k episodes) before any head retraining; then the two-arm race
  (Qwen3B vs LFM2-2.6B) per the December ladder
- pl003-retrain is deferred; the head trains against the NEW body

## BRANCH C - MIXED (oracle partial: some episodes rescued)

Both matter. ACTION: pl003-head-start runs first (it directly trains
conditioning usage - the measured deficit), rung-2 graft scheduled
behind it unchanged.

## DECODE SWEEP cross-cutting outcomes

- If first-code accuracy under best-of-K+temperature exceeds ~25%
  (vs 10% greedy): becomes the deployment decode AND pl003's eval
  decode (fair policy-vs-policy per contract).
- If flat: confirms retrain as the only path; sweep cost was 2 h.

## GPU budget (owner-approved windows only)

| Job | Cost | When |
|---|---|---|
| oracle | running, done ~00:30 | tonight, then GPU RELEASED |
| decode sweep | 1-2 h | any window the owner grants |
| AR control arm | 1-2 h | same window, chained after sweep |
| e2e attach first number | ~1 h | Dec 2 window |
| pl003-retrain (if Branch A/C) | 1-2 GPU-days, INTERRUPTIBLE | owner's explicit go; checkpoint every ~90 min means the owner can slice the GPU freely - stop anytime, resume later, cut-resume proven twice |

The retrain never needs a contiguous exclusive block. That is the
answer to hogging: time-slicing with tag-matched resume, proven across
two real power cuts in pl001.

## Tonight's CPU-side build queue (no GPU)

1. this document (done at commit)
2. trainer: content-only mask + first-code weighting + --corrupt-rate
   flag (TDD, CPU-testable with synthetic masks)
3. decode sweep script (pure parts tested on CPU)
4. AR control arm script (pure parts tested on CPU)
5. e2e attach driver (head -> codec decode -> patch -> referee)
6. chronicle 007 (the diagnostic night, dated today)
