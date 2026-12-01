# 007 - The Door

Date: 2026-12-01 (evening, 19:30 to 23:30)
Probes: divergence ledger, position-0, recovery, text decode, oracle

## The question

pl001 ended with 62.47 percent on the conditional exam and 8 percent
when writing alone. One number climbs for twenty evals; the other never
moves. The question the night was built to answer: where exactly does
the free-decode die?

## Probe 1 - the divergence ledger

64 held-out episodes, free decode, first-error position recorded. The
result ended a story we had been telling ourselves: the model does NOT
walk part of the road and then fall. 58 of 64 rollouts make their
first mistake on the very first code. The other six die at positions
one and two. Nobody survives past the third code. The wall is the door.

## Probe 2 - the start, measured

128 episodes, first-code prediction: 10 percent top-1, 27 percent
top-5, and half the time the correct first code is not in the top-20.
Real edits open 84 different ways across the sample; the model produces
21 habitual openings, one covering a quarter of everything. Even fed
the CORRECT first code, the second code lands at 4.7 percent. The
opening is not under-trained; it is unlearned.

## Probe 3 - recovery is free

Prefix corruption at 4, 16, 64 wrong codes costs 1.3, 2.6, and 13.6
points of subsequent accuracy. Errors do not snowball. The textbook
exposure-bias story - compounding mistakes - is dead as the
explanation. The model is a strong continuer attached to a broken
starter.

## Probe 4 - decoded text, and the exam's confession

The owner asked to see the writing decoded. Five of eight dying
rollouts are pure whitespace. The two longest survivors write generic
import blocks, plausible and wrong. And decoding the GOLD exposed the
deeper fault: short-gold episodes pad to four windows with EOS-window
codes, the loss mask marked all 800 positions as content, and the
filler region trains to 99.1 percent accuracy while real content runs
37.4 percent. Thirty-nine of 64 validation episodes are about half
filler. The 62.47 headline was approximately 37 real plus free points.
The mask fix is committed (src/train_augment.content_len); the
instrument that lied is retired. Caveat that remains: golds shorter
than 48 tokens carry intra-window EOS junk inside their one real
window (codec-level, noted for the failure log).

## Probe 5 - the oracle

Latents built from task plus the gold patch text, through the same
frozen writer and pooling: the answer placed inside the input. Result:
59 of 64 rollouts die at code zero anyway. Oracle survival 0.0001
against real 0.00014 - ratio 0.71. The head cannot read its
conditioning at the opening even when the conditioning trivially
contains the answer. Honest caveat: oracle latents are
out-of-distribution for a head trained on task-only latents; but the
production path always feeds task-only latents, so the conclusion
stands either way. VERDICT: HEAD-BOUND.

## The laws of the night

1. Audit the mask before trusting the metric. A loss mask that marks
   filler as content turns half the exam into free points and launders
   the headline. Every score before 2026-12-01 carries this inflation;
   comparisons within the same mask stay valid, absolutes do not.
2. Locate the wall before buying the ladder. Five probes cost three
   GPU-hours and replaced a planned two-day training run with a
   measured prescription. Data volume was already dead; error
   compounding died tonight; what remains is start-of-edit training.
3. Decode before you theorize. The single most consequential discovery
   of the campaign - the freebie mechanism - came from doing what the
   owner demanded: decode the text and look at it.

## What the night prescribes (pre-registered)

Branch A of the decision tree: pl003 on the same 17,309 episodes with
the honest mask (permanent, committed), first-code weighting 4x on the
first 8 codes, and conditioning corruption at rate 0.25 (the NCM
paper's own method, adapted to the flat head). Kill gate at step 3,000
if honest content accuracy is below pl001's true 37.4. Before that:
the decode sweep and the AR control arm in the next GPU windows -
cheap arms, launch-ready, owner-scheduled. The bench (Dec 3-4)
proceeds on honest metrics.

The door is where it dies. The next run teaches the door.
