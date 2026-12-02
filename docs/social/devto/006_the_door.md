Where does a code-editing model die when it writes alone? 64 rollouts, every first error located: 58 of 64 die on the very first token. Six more die at positions one and two. Nobody survives past the third. The wall is the door.

![The Door](https://raw.githubusercontent.com/hr1juldey/Chintak/main/docs/social/thumbs/006_door.jpg)

This is post 6 of 7. [30-second narrated video](https://github.com/hr1juldey/Chintak/blob/main/docs/social/videos/006_door.mp4). Five probes, one night, three GPU-hours — and a planned two-day training run got replaced by a measured prescription.

## The question

The finished run ended with 62.47 percent on the conditional exam and 8 percent when writing alone. One number climbs for twenty evals; the other never moves. The question the night was built to answer: where exactly does the free-decode die?

## The divergence ledger

64 held-out episodes, free decode, first-error position recorded. The result ended a story we had been telling ourselves: the model does NOT walk part of the road and then fall. 58 of 64 rollouts make their first mistake on the very first code. The other six die at positions one and two. Nobody survives past the third code. The wall is the door.

## The start, measured

128 episodes, first-code prediction: 10 percent top-1, 27 percent top-5, and half the time the correct first code is not in the top-20. Real edits open 84 different ways across the sample; the model produces 21 habitual openings, one covering a quarter of everything. Even fed the CORRECT first code, the second code lands at 4.7 percent. The opening is not under-trained; it is unlearned.

## Recovery is free

Prefix corruption at 4, 16, 64 wrong codes costs 1.3, 2.6, and 13.6 points of subsequent accuracy. Errors do not snowball. The textbook exposure-bias story — compounding mistakes — is dead as the explanation. The model is a strong continuer attached to a broken starter.

## The oracle

Latents built from the task plus the gold patch text — the answer placed inside the input: 59 of 64 rollouts die at code zero anyway. Oracle survival 0.0001 against real 0.00014, ratio 0.71. The head cannot read its conditioning at the opening even when the conditioning trivially contains the answer. Verdict: HEAD-BOUND.

## What the night prescribes

The same 17,309 episodes, retrained with an honest loss mask, first-code weighting 4x on the first 8 codes, and conditioning corruption at rate 0.25 (the NCM paper's own method, adapted). Kill gate at step 3,000 if honest content accuracy stays below the baseline. The result gets reported either way — the kill gate firing is also a result.

The door is where it dies. The next run teaches the door.

Receipts: [hr1juldey/Chintak](https://github.com/hr1juldey/Chintak), probe results committed as JSON with the run.

Post 7, tomorrow: the exam itself confesses. Our 62% was 37% real.
