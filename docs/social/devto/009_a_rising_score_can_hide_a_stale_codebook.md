The exam score rose 0.160 that night. The codebook was going stale under it.

Both numbers are true, and they are from the same run, the same hours. This post is about how a rising score hid that, what the 32 levels of a residual codebook told me when I finally asked them one by one, and three rules I would now write into any vector quantizer I train.

## The night: three arms, one rule written first

A page of code goes in, the codebook turns it into codes on 32 levels, coarse to fine, and a readout turns the codes back into text. The exam is tokens read back right on pages the model never saw.

From one checkpoint, three copies, about an hour each, the decision rule written down before any result:

| arm | exam gain | mismatch between encoder and dictionary |
|---|---|---|
| control, unchanged | +0.160 | +0.0057 |
| encoder frozen | +0.112 | -0.0009 |
| pull made 32 times stronger | +0.157 | +0.0017 (70 percent less) |

The rule said: cut at least three quarters of the drift. Only the frozen encoder passed. The stronger pull missed by five points of drift, while learning as much as the control.

A rule that picks freezing the encoder is an honest rule with no idea what is wrong. So the next question was mine: the pull is the same at all 32 levels, but the levels do not do the same work. Is the pull going to the wrong place?

## What each level carries

Measured on held-out pages, mean of Python, C and Rust:

| levels | energy carried | share of the pull |
|---|---|---|
| 1 | 27.7 % | 3.4 % |
| 2 to 8 | 0.5 % | 23.7 % |
| 9 to 24 | 4.2 % | 53.0 % |
| 25 to 31 | 20.9 % | 18.9 % |
| 32 | 23.3 % | 1.0 % |

The 23 middle levels take 76.7 percent of the pull and carry 4.7 percent of the page, worth 0.9 points of tokens right. The 8 fine levels take 19.9 percent of the pull and carry 44.2 percent, worth about 15 points.

The pull is not uniform in effect. It is close to inverse.

## How strong the pull is

At the encoder's output, the token push is 64 to 83 times stronger than the commitment term, and slightly opposed to it (cosine -0.12 to -0.15). Equal strength would need a beta near 16 to 21. We were training with 0.25.

## A faster dictionary does not help

The easy theory: the dictionary is lagging behind the encoder, so refresh it. One k-means step per level, and the level 1 miss went from 48.9 to 49.1 percent. Final unexplained energy went from 21.66 to 24.58 percent. Worse.

Only levels 2 to 4 looked stale. At the fine levels the dictionary already holds what the encoder knows, as well as 4,096 codes a level can. The mismatch there is capacity, not lag.

## Where the drift actually happened

Between step 97,088 and step 106,705, 8.8 hours: level 1's own miss rose from 39.9 to 48.9 percent. Every later level inherits it. Fresh codes do not undo it, so it is scatter inside each code's cell, which is what a token push that ignores the codes produces.

## Two measures disagreed

We tried a pull proportional to what each level is worth: level 1 38 percent, the middle 16, the fine 46.

At 24 updates it raised the drift reading at about twice the control's rate. And it improved the final reconstruction error the most: 0.30 points.

The two measures disagreed, so the stored probes settled it. Level 1's share of the page did not move. The reading had gone up because the middle codes fell further behind, and those carry 4.7 percent of the page. The reading is honest. It reports a lag that barely matters.

## Short arms lie

The next test compared a uniform pull with two ways of sharing it. At 20 updates both sharing arms failed. At 72 updates the fine-only arm passed all three lines: the reading fell, the leftover after the last level fell 0.25 points, and the exam rose in all three languages (Python +0.076, C +0.129, Rust +0.054).

The only thing that changed was the length of the arm. I lengthened it, and that was what made the result visible.

## The proof on fixed pages

The same 32 fixed pages a language, before the fix and 11 hours after: the drift reading moved -0.24, +0.27 and -0.62 percent. It had been rising about 1 percent an hour.

One more number, because it says where the ceiling is. Tokens read back right through the raw encoder rose 1.8 to 3.1 points in those hours. Through the codes, 0.1 to 1.05. The gap between what the encoder carries and what the codes can hold grew from 4.2, 6.5 and 3.3 points to 6.4, 7.8 and 5.0. The dictionary is the limit. Measured, not guessed.

## The three rules

1. A rising score can hide a codebook going stale. Watch the mismatch between encoder and dictionary, per level, next to the score.
2. Measure what each level carries before you weight the pull. A uniform commitment term was close to inverse to where the work was.
3. Do not trust a short arm. Two arms looked like failures at 20 updates. One of them passed everything at 72.

## Scope, said plainly

One codebook, one checkpoint, three languages. Energy tables on 6 pages a language, exams on 32 or 256. Each arm is one run. What is not tested: a strong pull on level 1 alone, with everything else uniform. A blend has not had a long arm.

## Where the numbers live

- Every table above: `docs/research/CODEBOOK_LEVEL_ANALYSIS.md`
- The arms of the night, with the raw reports: `docs/handoff/MORNING_REPORT_2026-12-08.md`, and `runs/codec_v2_ab/` in the repo

All of it is public in [hr1juldey/Chintak](https://github.com/hr1juldey/Chintak). Work in progress, not a product.

Next: the reading half takes its exam. 99 tokens in 100, and one page in four.
