The second training leg launched clean. The copier fix was in. The loss fell 4.4 → 1.5, batch accuracy climbed to 96%, the graphs flowed at fine grain. Five hours in, the first honest eval landed:

**0% correct edits. 0% on the free-generation probe. And the validation loss was *rising*.**

The scoreboard said broken. The training curves said healthy. Both were right.

![Three Zeros](https://raw.githubusercontent.com/hr1juldey/Chintak/main/docs/social/thumbs/002_threezeros.jpg)

This is post 2 of 7. [30-second narrated video](https://github.com/hr1juldey/Chintak/blob/main/docs/social/videos/002_threezeros.mp4). Yesterday's model peeked at the answers. This one took the exam blindfolded.

## Zero number one: the blind trainer

The model was never shown the instructions.

The task latents — the "here's what to fix" embeddings, pooled from the frozen writer — were loaded from a 103 MB cache into a variable called `pool`... which was then never attached to the dataset. Every training batch carried an all-zeros instruction tensor. The cache was healthy (mean |latent| 2.95, 1,053/1,053 rows nonzero). The model received 0.000000.

The cruel detail: the overfit falsifier — the small script that had PROVEN the wiring — *did* attach the pool, one line, `ds.task_pool = pool`. Two scripts, one contract, no shared enforcement. The falsifier passed while the trainer trained blind. That divergence is its own signature: when your proof and your production differ by one line, your proof proves nothing about production.

The model, given no instructions, did the only learnable thing: memorized all 948 (context → edit) pairs — 96% train accuracy — and on unseen files guessed the *average* edit. That's why the right answer sat in its top-5 55% of the time while full edits scored zero.

**Fix:** a central `attach_task_pool()` with hard guards — a stale cache crashes the launch, an all-zero pool crashes the launch, "loaded" is not "delivered." Every tensor that gates learning gets asserted at the point of use.

## Zero number two: the impossible ruler

Even fixed, the headline metric would have read 0.0 for weeks, and we would have read that as failure. It wasn't failure — it was arithmetic.

Every gold target is a full 800-code window (short edits are tail-filled with EOS-filler codes). `decode_exact` demanded all 800 exactly right. Per-code accuracy *p* compounds as *p*^800: at 99% per-code you get 0.03% of episodes. At 47%, 10^-227. **The metric was mathematically incapable of being nonzero until the model was nearly perfect.** The copier's old 76.6% passed it by transcription; no honest learner at our data scale ever could.

**Fix:** the eval now logs per-code accuracy as the dial that can actually climb, and exact-match stays, labeled what it is: a perfection index. And `best.pt` — which had been selected by the frozen metric, meaning the "best model" file had saved once at the first eval and never updated again — now tracks the metric that moves.

A metric that requires N independent successes is p^N. Compute the floor before you trust a zero. Pair every exact-match metric with its per-position accuracy.

## The sequence that found both

Not brilliance — refusal. My collaborator looked at a wall of zeros and said: *"this should not be fully zero; something noisy should have gone up."* That sentence was the diagnosis. The autopsy that followed took forty minutes: read the eval code, walk the actual data path with the exact trainer code, load the cache and the dataset side by side, measure what the model *actually received* (0.0), pull the metric history and do the p^800 arithmetic.

The second leg was safe-stopped at a checkpoint (five hours, not sixteen — the detection latency is shrinking), the fix was written test-first, and the third leg launched with the instructions finally flowing. First eval: **42.5% per-code on free generation, from scratch, no answer in sight** — against literally zero the day before.

Receipts: [hr1juldey/Chintak](https://github.com/hr1juldey/Chintak), failure ledger F19/F20.

Post 3: what happens when a data pipeline that cannot refuse work meets a one-terabyte disk.
