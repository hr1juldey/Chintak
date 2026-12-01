# PROMOTION CONTRACT — rung 1 → rung 2 (pre-registered 2026-11-30)

Written BEFORE any rung-2 code exists. The promotion exam is frozen:
160 locked episodes, 3 seeds, paired McNemar, referee (tests-pass) grading,
same corpus as rung 1. Data cannot buy promotion — architecture must.

## Pre-registered prediction

The cross-attention graft (one-mouth fusion) specifically fixes the
POSITIONAL-BINDING failure class: episodes where the instruction references
a location the two-mouth head cannot point at (task latents carry meaning
but no position; codec codes carry position but no semantics — neither
mouth carries both, so the 64M head does all the binding).

## Verdicts

- **PROMOTE** iff: paired delta > 0 (McNemar p < 0.05, consistent across
  3 seeds) AND the positional-binding failure class shrinks vs rung 1.
- **INVESTIGATE** iff: delta > 0 but binding class flat — the win came from
  capacity, not fusion. Do not promote on this alone.
- **STOP** iff: delta <= 0. Ladder ends. Negative result is ledgered
  (FAILURE_LOG + chronicle) and published. No retry with more data.

## Floors and ceilings

- Floor guarantee: distillation bridge — warm-start the rung-2 head from
  rung-1 weights (`src/weight_transfer.py`, skip=["task_proj"]), then train
  ONLY the adapter to reproduce rung-1's outputs through the new body.
  Rung-2 cannot start below rung-1's level by construction.
- Data frozen at exam time. Eval set capped per the (pending user) cadence
  ruling — cadence is a measurement-precision decision, never a promotion
  variable.

## Grading machinery this contract depends on

- `src/best_of_k.py` + `Nib.sample()` — K candidates, referee selects:
  the metric is "a working edit exists in the sample", not "the argmax
  edit works" (R2E-Gym hybrid-verifier lesson).
- `src/patch_min.py` — minimal functional gold (R2E-Gym patch
  minimization): the entropy of "which valid edit did the human write"
  collapses toward "the minimal edit that passes the tests".
- `scripts/minimize_patches.py` driver (gym episodes, referee re-runs).

## Failure taxonomy fields (bench output must carry these)

per-episode: `{episode key, rung1_pass, rung2_pass, binding_class: bool,
n_hunks_minimal (from patch_min), best_of_k_used: bool}`

## Rollout-track gate (added 2026-12-01, chronicle 006)

pl001 measured the two tracks splitting: conditional val_top1 47.6 -> 62.47
while free_decode sat at 8 percent for every eval. A model can improve
forever at predicting-with-help while never learning to write. Therefore:

- rung 2 must beat rung 1 on **free_decode_top1** (the same fixed val
  episodes, free decode, per-code accuracy), not val_top1 alone;
- the paired bench reports both tracks side by side, and a rung-2 delta
  that moves only the conditional track does NOT satisfy the promotion
  contract;
- decode-time best-of-K is the deployed mode for BOTH rungs in the bench
  (same K, same selection), so the comparison is policy-vs-policy, not
  crutch-vs-policy.

## One-writer law (user doctrine, 2026-12-01 20:40; literature check 20:56)

In production, NO autoregressive head writes anything. The NCM head is
the sole generator: it writes from scratch, or it edits whatever input
arrives. If it cannot do that, the architecture has failed its purpose -
keeping a second (autoregressive) head as a drafter in front of it is not
an acceptable product shape, it is a crutch that hides the deficit.

Status: OWNER DOCTRINE, accepted as the product thesis. Literature check
(DiffuCoder ICLR 2026, Gemini-Diffusion, SpecRef 2606.27474) says: a
sole non-AR writer is PROVEN at 7B/130B-token scale, often leaning on
semi-AR decoding; AR-draft+diffusion-refine hybrids work in print but
are REJECTED BY DESIGN here. Open question for the collaborator: sole
non-AR writer at 64M/17k-episode scale has no published precedent
(question list in docs/outreach, 2026-12-01).

Refinement (owner, 2026-12-01 21:00): the writer's AR head has TWO
legitimate LAB roles and zero production roles:
- CONTROL ARM: to know whether the NCM head is actually doing its work,
  it must be compared against the AR head consuming the same latents on
  the same episodes. AR writes in the lab, NCM writes in the product.
- INTERPRETABILITY PROBE: we cannot see inside the NCM head without
  decoding its output to text; comparing the decoded text of both heads
  on the same conditioning is how "what is it actually doing" gets
  answered.
The law forbids the AR head in the PRODUCTION writing path. It does not
forbid measurement, and measurement is mandatory.

Consequences:
- the oracle-latent diagnostic is a DIAGNOSTIC only: it locates where the
  deficit lives (input information vs generation paradigm), it never
  licenses an AR drafter in the writing path;
- rung 2 conforms to this law by construction: the graft feeds the head
  richer conditioning (bigger frozen body, latents, codec anchors) - the
  HEAD still does all the writing;
- any fix for the cold-start / self-continuation deficit must land IN the
  head (decode-regime change, scheduled sampling, RFT on own rollouts,
  on-policy correction RL), never in a pre-drafting model;
- decode-regime note (from the same literature): our free-decode is
  greedy sequential argmax; dLLM papers find nonzero temperature and
  confidence-based remasking improve code quality - a zero-training
  decode sweep is a first-class candidate lever (Q2 in the question
  list).
