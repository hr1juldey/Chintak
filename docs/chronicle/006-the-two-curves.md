# 006 - The Two Curves

Date: 2026-12-01
Run: pl001 (g1c-nib-1130-1508), 17,309 episodes, 25,963 updates, 28.1 h

## What happened

One training run produced two metrics that lived two different lives.

The conditional metric, val_top1 - the model predicts each code of a held-out
edit while the correct answer so far is fed to it - climbed from 47.6 to
62.47 and was still rising when the run ended. The scaling question that
pl001 existed to answer got its verdict: eight times the data (2,178 to
17,309 episodes) did not nudge the old ceiling, it demolished it. leg3 spent
15,000 updates flat at 47.6 and memorized its 1,961 episodes. pl001 made
memorization structurally impossible and the curve climbed for 26,000 steps.
Every jump of the campaign so far (487 to 2k, 2k to 17k) fired the same way.

The deployment metric, free_decode_top1 - the model writes the whole edit
itself, feeding its own predictions back - sat at 7 to 9 percent for all
twenty evals. Thirteen thousand updates of real conditional progress moved
it zero. Not down, not up. Zero.

## The mechanism

Training optimizes P(next code | correct answer so far). Deployment asks the
model to continue from its OWN output. A model never trained on its own
mistakes compounds them: the ledger of this run says a rollout survives
roughly the opening of an edit and then derails. The crutch gets stronger;
the walk does not.

This is not a bug and not a mystery. It is the known cost of teacher forcing,
and it is fixable only by changing what the model practices - scheduled
sampling (feed it its own predictions during training), keep-the-winners
fine-tuning (train on its own referee-verified rollouts), or on-policy RL.
More data does not enter the list. We measured that.

## The ruler

An edit is 800 codes, measured (median, mean and max all land at the window
edge). The p^800 arithmetic: a one-shot perfect edit needs about 99 percent
per-code accuracy under self-rollout. Chunked generation with best-of-16
retries per chunk needs about 85 percent and then lands 97 percent of
episodes. At 8 percent, nothing lands. Those are the three numbers that
separate "nice conditional model" from "usable editor".

At step 17,500 the campaign's first fully exact match landed: one episode of
1,778, every code right, teacher-forced. The decode_exact curve flickered
1-0-1-0 after that - a borderline episode brushing the bar as weights moved.
It is the leading edge of the exactness distribution, not a success. It
means the tail of the conditional distribution now touches perfect
prediction on held-out data. That had never happened before.

## The ranking gap

top5 finished at 75.4 while rank-1 sat at 62.5. The right code is on the
model's five-item shortlist 75 percent of the time; it is chosen first only
62.5 percent of the time. Thirteen points of pure ranking loss. Best-of-K
at decode time harvests exactly those points and costs no training. This is
the cheapest improvement anywhere in the system.

## The laws

1. Never read the train-side curve. The lottery band (single batches of 8
   episodes swinging 34 to 81 percent) is noise; the held-out exam line is
   the only signal. Late in the run the train accuracy hit 81 percent while
   the exam climbed 0.3 per interval - the difference is memorization
   resuming, and the exam is the arbiter.
2. Never promote on the crutch metric. A model can improve forever at
   predicting-with-help while never learning to write. Promotion gates
   must include the free-decode track.
3. Data scaling has a customer. Volume feeds the conditional track. The
   rollout track is fed only by training-regime changes. Buying 8 GPU-days
   of big-data training for a metric that stays flat is the one expenditure
   this campaign cannot afford.

## Where this left us

pl001 finished at 62.47 with the best checkpoint being the final step. The
bench material (best.pt, full eval curve in results/g1c_nib_train_pl001.json,
71 patch-minimized golds, the referee suite) is on disk. The next questions
were made measurable: where exactly rollouts die (divergence ledger), how
fragile the conditional is to wrong prefixes (perturbation probe), and
whether the wall is the head or the body (oracle-latent run). Three probes,
one night, and the December plan routes by their numbers.
