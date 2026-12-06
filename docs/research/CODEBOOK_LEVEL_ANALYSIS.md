# Codebook v2: what each of the 32 levels carries, and where the pull goes

Written 2026-12-06, 01:10 to 01:41 IST, for the owner's question: the pull between encoder and
dictionary is the same at all 32 levels, but the levels do not do the same work. Is that wrong, and
what should the pull be? Everything below is measured on the checkpoint of step 106,705 (the one the
night's three arms started from), processor only, read-only. Scripts:
`~/.hermes/cache/scratch/ncm_study/per_level_probe.py` and `per_level_probe2.py`; raw numbers in
`per_level.json` and `per_level2.json` beside them.

## 1. How the pull works in our code (reference/ncm/models/quant.py, lines 464 to 531)

Three forces act on the encoder's output `z` (one 384-number vector per token, 1,024 a page).

1. **The push.** The token score reaches the encoder through the straight-through line (line 531:
   `z_hat = z + (z_hat - z).detach()`), as if the quantizer were the identity.
2. **The band** (commitment, line 519). At every level `i` it adds `beta * mean((z_hat_i - z)^2)`,
   where `z_hat_i` is the cumulative reconstruction after level `i`. Then the whole sum is divided
   by 32 (line 524). So the band's target at level `i` is the picture the codes have built up to
   that level, and every level carries the same coefficient `beta / 32`. With `beta = 0.25`.
3. **The dictionary's follow speed** (lines 486 to 498). Each code is the running mean of the
   encoder vectors that chose it, with memory `1 / (1 - decay) = 100` calls (decay 0.99), which is
   3.1 updates or 74 seconds. Only codes that were chosen move. This already is the encoder pulling
   the dictionary. The code accepts a different decay per level (`base_decay_per_level`); we pass one
   number for all.

In residual quantization the residual entering level `i` is `z - z_hat_(i-1)`, so "level `i`'s input
minus the code it chose" is the same thing as "z minus the cumulative reconstruction after level
i". The band is therefore the textbook per-level commitment, with uniform weights, which is what
common residual-VQ implementations do (they average the stage losses).

## 2. What the levels carry (6 held-out pages a language, mean of Python, C, Rust)

| levels | codes per page | energy carried | share of the band | own miss | codes really in use | tokens right lost if switched off |
|---|---|---|---|---|---|---|
| 1 | 1 | 27.7 % | 3.4 % | 48.9 % | 26 | not separable |
| 2 to 8 | 18 | 0.5 % | 23.7 % | 84.8 % | 44 to 80 | 0.04 points |
| 9 to 24 | 831 | 4.2 % | 53.0 % | about 87.6 % | 48 to 451 | 0.84 points |
| 25 to 31 | 3,234 | 20.9 % | 18.9 % | about 78 % | 487 to 643 | 14.45 points |
| 32 | 1,024 | 23.3 % | 1.0 % | 57.4 % | 220 | not separable |

Readings.

1. Energy carried: how much of the page's encoder energy the level removes from the unexplained part.
2. Own miss: the level's nearest-code error divided by the energy of what enters the level.
3. Tokens right: 32 exam pages a language, processor, float32; all levels give 87.01 / 81.44 / 90.89
   (mean 86.45). Without levels 2 to 24: 85.57. Without levels 2 to 8: 86.41. Without levels 25 to 31:
   72.00. With only levels 1 and 32: 70.22.
4. Every level owns 4,096 codes. "Really in use" is the inverse-Simpson count of the checkpoint's
   own EMA counters.

So the 23 middle levels take 76.7 percent of the band and carry 4.7 percent of the energy, worth
0.9 points of tokens right. The 8 fine levels take 19.9 percent of the band and carry 44.2 percent,
worth about 15 points. The band is not uniform in effect; it is close to inverse.

## 3. The two forces on the encoder, measured (gradient norms at the encoder output, one page)

| language | push | band (beta 0.25) | push / band | angle between them (cosine) |
|---|---|---|---|---|
| Python | 0.04313 | 0.00063 | 68 | -0.15 |
| C | 0.05174 | 0.00063 | 83 | -0.15 |
| Rust | 0.04011 | 0.00063 | 64 | -0.12 |

Today the band is 64 to 83 times weaker than the push, and slightly opposed to it. Equal strength
would need beta near 16 to 21. The pull arm (beta 8) is the first configuration in which the band is
even comparable: there it is still 2 to 2.6 times weaker.

## 4. Would a faster dictionary help? (one k-means step per level on 250 pages a language, measured on 6 other pages)

| level | own miss now | with fresh codes |
|---|---|---|
| 1 | 48.9 | 49.1 |
| 2 | 68.3 | 55.5 |
| 3 | 77.7 | 65.1 |
| 4 | 85.9 | 80.6 |
| 5 to 8 | 85 to 88 | 85 to 89 |
| 24 to 31 | 75 to 84 | 81 to 88 |
| 32 | 57.4 | 60.6 |

Final unexplained energy: 21.66 percent now, 24.58 with the fresh codes. The drift reading got worse
(0.8259 to 0.8336). Reading: the EMA dictionary already holds the encoder's information about as well
as 4,096 codes a level can; re-centring from 250 pages is noisier than the EMA's longer memory. Only
levels 2 to 4 look stale (13 points of own miss recoverable there). Forcing the encoder's information
into the dictionary harder has little left to win at fine levels; the mismatch there is the capacity
of the codebook, not lag.

## 5. Where the drift happened (step 97,088 against 106,705, 8.8 hours)

1. Level 1's own miss rose from 39.9 to 48.9 percent. Every later level inherits it.
2. Final unexplained energy on exam pages rose from 21.25 to 21.66 percent.
3. The drift reading on exam pages rose 0.8105 to 0.8259 (0.0018 an hour; on training-distribution
   pages the harness sees 0.0064 to 0.008 an hour).
4. Fresh codes do not undo level 1's rise (section 4), so it is scatter inside each code's cell, which
   is what a token push that ignores the codes would produce.

## 6. What the night's arms said, with this in view

| arm | exam gain | drift change | gap between what the encoder can do and what passes the codes |
|---|---|---|---|
| control | +0.160 | +0.0057 | 4.63 to 4.79 |
| freeze (encoder off) | +0.112 | -0.0009 | 4.63 to 4.62 |
| pull 8 (band 32 times stronger) | +0.157 | +0.0017 (70 percent less than control) | 4.63 to 4.62 |

The fixed rule (cut at least three quarters of the drift) chose freeze; pull 8 missed by five points
of drift cut. Pull 8 kept the encoder learning and gained as much as the control. With 76.7 percent
of a stronger band spent on levels worth 0.9 points, a band aimed at the levels that carry the page
may pass where the uniform one missed.

## 7. Literature (read, not yet cited in anything)

1. Beyond Stationarity: Rethinking Codebook Collapse in Vector Quantization, arXiv 2602.18896.
   Names encoder drift as the cause: codes that are not chosen never move. Their fix propagates the
   encoder's drift to unchosen codes. Our EMA has the same property (section 1, item 3).
2. Scalable Training for Vector-Quantized Networks with 100% Codebook Utilization, ICLR 2026,
   arXiv 2509.10140. The commitment loss aligns the model with one-step-behind representations; a
   smaller learning rate reduces that lag. Supports a smaller encoder learning rate as a lever.
3. vector-quantize-pytorch (lucidrains): the EMA decay is documented as "lower means the dictionary
   will change faster". The knob is standard; ours is on the slow side (0.99).
4. Residual VQ implementations average the stage losses with equal weights. No per-stage weighting
   scheme was found in search; the question is open, so it is settled here by measurement.

## 8. Candidate arms (each about 50 minutes on a copy; none run; owner's word)

A. Band weighted by what each level carries: coefficient proportional to energy carried.
B. Band on the final reconstruction only: the mismatch the readout actually suffers.
C. Dictionary speed per level: decay 0.9 at levels 2 to 4, 0.99 elsewhere.
D. Band at parity with the push: beta 16 to 21, uniform, to see the cost.
E. Smaller encoder learning rate (the owner's idea; FVQ's lever).
F. Structural: 23 levels carry 4.7 percent. A shorter level list could be about twice as fast for
   under a point; this matters for the scale-up budget more than for tonight.

## 9. Limits

1. Energy and own-miss tables: 6 pages a language. Tokens right: 32 pages a language (wobble about
   0.3). Forces: one page a language, float32 on a processor.
2. "Switched off" removes a level's contribution but keeps later levels' inputs unchanged; a model
   trained without those levels would reallocate the work.
3. The k-means step used held-out exam pages, a slight distribution shift against the EMA's memory.

## 10. Two short matched tests on a pull by level (02:00 to 02:55, 6 December; owner present)

Owner's question: should each level be pulled in proportion to its work, or is a stronger uniform pull (10) the
better option? Settled with measurement instead of three-hour arms.

Shares, from the value of each band (level_sensitivity.py: tokens right lost when a band reaches the readout 100
percent wrong; level 1 2.37 points, levels 2 to 24 0.16, levels 25 to 32 2.87): level 1 38 percent, levels 2 to 24
16 percent (a floor, since 0.16 points alone would starve them), levels 25 to 32 46 percent. Total pull as with
uniform 8, so the comparison is about where the force goes. Against uniform 8 that is level 1 times 12, fine levels
times 1.3, middle levels divided by 4.6. The quantizer takes the shares through `commit_weights` (reference/ncm dcc3386).

All arms from checkpoint 106,705, same pages, 256 exam pages. Drift reading = mean over languages of the mismatch
(`vq_like`) after minus before; final unexplained = the share of page energy left after the last level.

| arm (updates) | drift reading | exam | final unexplained |
|---|---|---|---|
| control (14) | +0.00078 | +0.034 | -0.073 points |
| uniform 8 (14) | +0.00051 | +0.015 | -0.060 points |
| proportional 8 (14) | +0.00144 | +0.044 | -0.200 points |
| control (24) | +0.00171 | +0.014 | +0.010 points |
| uniform 10 (24) | +0.00085 | +0.012 | -0.007 points |
| proportional 8 (24) | +0.00332 | +0.019 | -0.299 points |

Verdict: the proportional pull raises the drift reading at about twice the control's rate, and the rise grows from 14
to 24 updates, so it is not a passing disturbance. Yet it improves the final reconstruction error the most, the
encoder-to-code angle on all three languages, and the exam. Where the two measures disagree the stored probes settle
it (checked 6 December, 11:50): level 1's share of the page did not move under the proportional pull (Python 0.7262
to 0.7265, C 0.7233 to 0.7236, Rust 0.7204 to 0.7203), so nothing moved out of level 1. The shares gave the 23 middle
levels 4.6 times less pull than uniform 8 and the 8 fine levels 1.8 times more. The middle codes fell further behind
(the reading rose) and the fine codes caught up (the leftover after the last level fell 0.28, 0.44 and 0.18 points).
The reading is honest: it reports the middle levels' lag. Whether that lag matters is not shown; those levels carry
4.7 percent of the page. An earlier explanation here (detail moving from level 1 into the fine levels) was a guess
and is withdrawn. A blend, uniform plus a proportional extra, is the shape this suggests; not run. Neither form reaches the 75 percent cut at 24 updates; the cut grows
with time (uniform 8: 35 percent at 14 updates, 70 percent at 130).

Rule fixed before the result (`runs/codec_v2_ab/mini24/RULE.txt`): the larger drift cut with the exam kept. So the
live run was relaunched at 02:55:40 with `{"commit": 10.0}`. By language, uniform 10 stops the drift in Python
(+0.00024 against +0.0011) and C (+0.00015 against +0.0011); Rust still rises (+0.00215 against +0.0029) and is 84
percent of what is left.

## 11. The blend test of 6 December (owner's 45-minute order; the third arm lengthened to 30 minutes)

Order: pause at a safe point, hypothesis and tests first, on a copy, then apply. Stop at 12:23:58 at step 152,740.
Every arm from that checkpoint, the same pages and seed. Rules fixed before the numbers:
`runs/codec_v2_ab/blend45/RULE.txt` and `RULE_LONG.txt`. Pull in "uniform" units = the uniform total that would
feel the same on a level (share x 32 x total). Reading and leftover from the probe (32 fixed pages a language,
the mean over the three languages); exam = tokens right on 256 pages a language.

| arm | updates | pull on level 1 / 2-24 / 25-32 | reading | leftover fall (points) | exam |
|---|---|---|---|---|---|
| uniform 10 (live setting) | 20 | 10 / 10 / 10 | -0.013 % | +0.034 | -0.011 |
| blend 30 (owner's idea) | 20 | 43.5 / 7.7 / 12.5 | +0.040 % | +0.050 | -0.008 |
| fine 20 | 20 | 10 / 10 / 20 | +0.045 % | +0.057 | +0.022 |
| fine 20, long | 72 | 10 / 10 / 20 | -0.142 % | +0.254 | +0.086 |

1. Twenty updates cannot see the effect: both sharing arms fail the gain line (0.10) at 20 updates. At 72 the
   fine-only arm passes all three lines: the reading falls, the leftover falls 0.25 points (last night's full
   proportional pull: 0.30 in 24 updates), the exam rises in all three languages (Python +0.076, C +0.129,
   Rust +0.054). The owner's order to lengthen the arm was what made this visible.
2. At 20 updates the small rise sits in Rust (+0.13 to +0.16 percent; Python and C flat or down). At 72 it is a
   fall in Python and C, flat in Rust.
3. Without a strong pull on level 1 the short arms gain little (0.05 and 0.06 against last night's 0.30): level 1's
   pull looks like the fast ingredient and the fine levels' pull like the slow one. Counter-hypothesis C2 of
   section 10 is supported. Not tested: level 1 alone strong, everything else uniform.
4. The blend is steady but weak at 20 updates. It has not had a long arm.
5. Measured on the way, same 32 fixed pages a language, step 107,446 (before the fix) against 152,740: the reading
   is flat (-0.24, +0.27, -0.62 percent) against about +1 percent an hour before the fix. That is the fixed-page
   proof that was owed. Tokens right through the raw encoder rose 1.8 to 3.1 points in 11 hours; through the codes
   0.1 to 1.05. The gap between what the encoder carries and what the codes carry grew from 4.2 / 6.5 / 3.3 to
   6.4 / 7.8 / 5.0 points: the dictionary is the limit, measured, not guessed.
6. State at 13:26: the run is paused on the owner's word. `overrides.json` is back to `{"commit": 10.0}`. The
   trainer ran 90 seconds on a resume and completed no update, so the model stands at step 152,740. The fine-only
   file is ready: `runs/codec_v2_ab/blend45/weights_fine20.json` (commit 12.5, shares 0.025 x 24 then 0.05 x 8).
   Going live with it needs the owner's word.
7. Caveats: one checkpoint, one run each; no same-length uniform arm today (last night's uniform 8 at 130 updates:
   reading +0.21 percent, leftover -0.19).
8. Built before the pause: `scripts/pull_shares.py`, `tests/test_codec_v2_blend.py` (8 tests: unit, integration on
   the real quantizer, adversarial, the premises in the stored probes), and two guards in the harness's prop arm
   (a not-a-number share and a wrong-length list were accepted without a word). Commit ac27ea8.
