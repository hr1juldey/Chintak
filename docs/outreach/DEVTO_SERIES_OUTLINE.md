# DEV.TO / TWITTER SERIES OUTLINE - the Chintak diagnostic arc

Prepared 2026-12-01. The series works BECAUSE it is honest about the
negative results - that is the differentiator from the average "I built
an AI that codes" post. Every number must link to a dated commit.
Publish cadence: one post per day AFTER the bench formalizes numbers
(Dec 3-4); the arc is strongest told start-to-present.

## Post 1 - What I am trying to build (the explainer)
Adapt ~/Downloads/LNCM_WHAT_WE_ARE_BUILDING.md. One model, one pen: a
frozen pretrained body that reads, a 64M non-autoregressive head that
writes code as codec tokens, a deterministic test referee as the
grader. Why: the NCM paper proved small non-AR generators can work;
nobody had pointed them at real repository edits.

## Post 2 - The two curves
The finished 28-hour training run: conditional accuracy climbed
47.6 -> 62.5 on 8x data; free-decode sat at 8% for all twenty evals.
Data volume is a dead lever for the rollout track. The p^800 ruler.
(chronicle 006 is the source; the two-curve chart is Figure 1.)

## Post 3 - The night the exam confessed (THE POST)
The diagnostic night, told as a story: we asked where the rollouts
die; they die at the first symbol, every time. We asked if mistakes
snowball; they don't (corrupt 4 codes, lose 1.3 points). We decoded
what the model actually writes; whitespace and generic imports. Then
the twist: the 62% was ~37% real + freebie filler positions our own
loss mask had marked as content. The lesson for anyone building on
fixed-length targets: audit your mask before trusting your metric.
This post is the one that gets shared - measurement discipline with
receipts.

## Post 4 - What we are trying next and why (the prescription)
Conditioning corruption (the NCM paper's own method, cited honestly),
content-only loss, first-code weighting, decode-time search. Pre-
registered kill gates (abort at step 3,000 if honest score < baseline).
Report the retrain result WHATEVER IT IS - the kill gate firing is
also a result.

## Post 5 - The bench and what I learned about measuring AI systems
pl001 vs leg3, content-scored, 160 episodes, 3 seeds, McNemar. The
meta-lesson: every dashboard number is a proxy until it survives an
attempt to make it lie.

## Twitter/X version
- Thread 1: the two curves chart + 6 tweets (post 2 compressed)
- Thread 2: the freebie discovery (post 3 compressed) - this is the
  viral-shaped one; lead with "our model's 62% exam score was 37%
  real; the rest was free points baked into the padding"
- Thread 3: after the retrain - the result, either way

## Rules
- every claim has a commit hash
- no hype words; numbers and mechanisms only
- failures named as failures (the failure log is public)
- plain language, the same register as the chronicles
