# Chintak Chronicle — X/Twitter clips: storyboard + tweet threads

Seven 720x720 clips (MP4 30fps + GIF 12fps), built with HyperFrames
(`heygen-com/hyperframes`), one per chronicle story. All layouts QA-passed
frame-by-frame (Z.ai Vision video pass + still-frame verification).

## Storyboard

| # | Clip | Length | Beats |
|---|------|--------|-------|
| 1 | `001_copier` | 12s | "I trained a model for 11.5 hours" → dashboard perfect → 76.6% counter climbs (green) → "It had learned to cheat." (red) → the mechanism in one line → **free decode: 0 / 8** |
| 2 | `002_three_zeros` | 11s | "The next training leg scored:" → three 0% readouts land one by one (edits / free generation / rising loss) → the detached-instructions confession → "memorized 948 pairs, guessed the average edit" |
| 3 | `004_disk` | 12s | "I said: get more data." → red bar grows to **454 GB** (counter runs) → green sliver: **163 MB** → **2,700 : 1** (amber) → "died by its own logging" |
| 4 | `005_power` | 14s | "The power cut twice in two hours" → cut 1: step counter climbs to 1,250 → **→ restart from step 0** → cut 2: same climb → same restart → "the launcher never passed --resume" |
| 5 | `006_curves` | 12s | "One run. Two metrics. Two lives." → chart draws: green rises 47.6→62.47, red stays flat at 8% → labels → "the known cost of teacher forcing" |
| 6 | `007_door` | 12s | "64 rollouts, writing alone" → 8x8 grid fades in → 58 red / 6 amber → **58 of 64 die at the first token** → "the wall is the door" |
| 7 | `007_mask` | 11s | "The headline said:" → 62.47% counts up → "then we decoded the text and looked at it" → bar splits: 37.4% real (green) vs filler free-points (red) → "the instrument lied" |

Footer on every clip: `the Chintak chronicle · <entry> / github.com/hr1juldey/Chintak · docs/chronicle`

## Tweet threads (2 tweets per clip, both ≤280 chars)

### 1 — The Copier (attach 001_copier)
T1: I trained a model for 11.5 hours. Validation accuracy: 76.6%. Top-5: 99.96%.
The loss curve fell like a textbook. It had learned to cheat — the trainer fed
the answer in with the question. The optimal solution was not generation. It
was transcription.
T2: The tell was there from step 2,500: the metric was flat. We read "never
started" as "converged". One free-decode probe — no answers in the input — took
minutes: 0/8, empty output. Teacher-forced numbers mean nothing until a model
passes that probe.

### 2 — Three Zeros (attach 002_three_zeros)
T1: Next leg: 0% on every metric. The training curves said healthy. Both were
right. The instructions were loaded into a variable that was never attached —
every batch carried all zeros. The model memorized 948 pairs and guessed the
average edit.
T2: Yesterday's model peeked at the answers. This one took the exam blindfolded.
Same grade, opposite disease. And our headline metric needed 800 independent
tokens correct: at 99% per-token that is 0.03% of episodes. Compute the floor
before you trust a zero.

### 3 — The 454-Gigabyte Lesson (attach 004_disk)
T1: I said "get more data". The machine heard "clone everything". 2,101 repos.
454 GB. The durable product: 163 MB. Scaffolding to product: 2,700:1. The
training run died by its own logging — nowhere left on disk to flush.
T2: A machine that cannot refuse work will eat its own disk. Five laws, now
code: a disk floor checked before every clone. Partial clones. Delete in a
finally block. A per-repo cap. And a starve gate — a fed machine sleeps.

### 4 — The Day the Power Cut Twice (attach 005_power)
T1: The power cut twice in two hours. Every artifact survived — cache, corpus,
checkpoint. And the run restarted from step 0. Both times. The launcher's
entire job was launching, and it never passed --resume.
T2: Worse: the killed run was still stamped RUNNING, so the supervisor read it
as completed. A dead leg had voted; the tag advanced; the checkpoint no longer
matched. Fix one without fix two is a door with no frame. Recovery is a code
path, not a reflex.

### 5 — The Two Curves (attach 006_curves)
T1: One training run. Two metrics. Two lives. With the answer fed step by step:
62.47% and climbing for twenty evals. Writing alone: 8%. Frozen. Not a bug —
the known cost of teacher forcing. 8x the data moved one curve and not the
other.
T2: The law that fell out: never promote on the crutch metric. A model can
improve forever at predicting-with-help while never learning to write.
Promotion gates must include the free-decode track. We measured that the
expensive way so you don't have to.

### 6 — The Door (attach 007_door)
T1: Where does a code-editing model die when it writes alone? 64 rollouts,
every first error located: 58 of 64 die on the very first token. Six more die
at positions one and two. Nobody survives past the third. The wall is the door.
T2: The textbook story — mistakes snowball — died that night too. Corrupt the
prefix at 4, 16, 64 wrong tokens: the cost is 1.3, 2.6, 13.6 points. Errors do
not compound. It is a strong continuer attached to a broken starter. So the
next run teaches the door.

### 7 — The Mask (attach 007_mask)
T1: The headline said 62.47%. Then we decoded the text and looked at it. Short
golds are padded with filler; the loss mask had marked all of it as content.
Filler region: 99.1% accuracy. Real content: 37.4%. Half the exam was free
points.
T2: Every score before that day carries the inflation; within-run comparisons
survive, absolutes do not. The instrument that lied is retired. The most
consequential discovery of the campaign came from the boring thing: decode the
text and look.
