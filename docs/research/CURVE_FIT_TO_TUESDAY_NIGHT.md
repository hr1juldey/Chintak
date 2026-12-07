# Curve fit to Tuesday night: where exact page reconstruction is heading

Written 2026-12-06 23:49 IST, trainer at step 182,112, 1.491 B tokens, 48 levels live since 16:21:21.
Owner's order (verbatim): "Those are my hopes, not true. If you do some curve fitting and predictions, you will
see the exact page reconstructions slowly and steadily going up."

Tags: [measured] read from `runs/codec_v2/results.jsonl` (MLflow run `311b4169265a4a549931d33285440d09`),
[fit] computed by `scripts/codec_v2_progress.py --fit-target`, [hypothesis] stated as such.

## 0. In four lines

1. Exact pages are rising in all three languages. Of 256 held-out pages a language: Python 4 -> 11, C 15 -> 18,
   Rust 4 -> 20, between the 17:22 and the 23:24 exam. [measured]
2. Wrong tokens a page halve every 4.9 h (Python), 6.2 h (C), 4.6 h (Rust) at the pace since the resume, and that
   pace is decelerating: the hourly error ratios rise, pair by pair. [measured]
3. Where Tuesday night lands turns on one thing the exam cannot see yet: whether name errors decay like the rest.
   Two readings bracket it, far apart (section 3). [fit]
4. Saturation is not visible in the exam numbers. The rule that will recognise it is written down first (section 5).

## 1. The measurements

Held-out set, frozen: 256 pages a language, 1,024 tokens a page. "Exact" = no wrong token in the page.

| exam  | step   | tokens | Python right | C right | Rust right | exact pages Py / C / Rust (of 256) |
|-------|--------|--------|--------------|---------|------------|------------------------------------|
| 13:25 | 152,740 | 1.251 B | 87.13 | 84.92 | 89.89 |  4 / 15 /  0   (32-level era) |
| 17:22 | 156,448 | 1.282 B | 95.79 | 93.79 | 96.98 |  4 / 15 /  4 |
| 18:22 | 160,384 | 1.314 B | 96.68 | 94.74 | 97.66 |  4 / 15 /  9 |
| 19:23 | 164,256 | 1.346 B | 97.13 | 95.56 | 97.99 |  5 / 15 /  4 |
| 20:23 | 168,256 | 1.378 B | 97.46 | 96.03 | 98.22 |  6 / 15 / 11 |
| 21:23 | 172,352 | 1.412 B | 97.78 | 96.30 | 98.45 |  6 / 15 / 14 |
| 22:24 | 176,416 | 1.445 B | 98.00 | 96.70 | 98.61 | 10 / 15 / 15 |
| 23:24 | 180,480 | 1.478 B | 98.20 | 96.85 | 98.79 | 11 / 18 / 20 |

[measured] The 13:25 row belongs to the 32-level era and is excluded from every fit below.

Wrong tokens a page (1,024 x (1 - right)) and the ratio an hour between neighbours:

| language | wrong a page, 17:22 -> 23:24 | hourly ratios                     | geometric mean | last pair |
|----------|------------------------------|-----------------------------------|----------------|-----------|
| Python   | 43.1 34.0 29.4 26.0 22.8 20.5 18.5 | 0.789 0.866 0.885 0.876 0.900 0.903 | x0.869   | x0.903 |
| C        | 63.6 53.8 45.5 40.7 37.9 33.8 32.2 | 0.847 0.846 0.895 0.932 0.892 0.955 | x0.894   | x0.955 |
| Rust     | 30.9 24.0 20.6 18.3 15.8 14.3 12.4 | 0.777 0.860 0.886 0.868 0.902 0.866 | x0.859   | x0.866 |

[measured] A ratio of x0.90 means 10% of the remaining errors are removed in an hour. Every series rises
towards 1: the fall is slowing down. Training speed since the resume: 32.6 M tokens an hour, so about
3.05 B tokens by Tuesday 00:00 if nothing changes. [measured]

## 2. Method: the standing tool, not a one-off script

`uv run python scripts/codec_v2_progress.py --hours seg` prints a PROJECTION section (commit abc022b,
16 tests, 7 mutations each caught). Per language, all anchored on the last exam:

- **Pace**: the geometric mean of the hourly error ratios since the last resume (a resume changes the
  definitions, so older exams do not set the pace), and the time to halve.
- **Power law**: the least-squares slope of log(errors) against log(tokens) over every exam of the run.
  It mixes eras (the 32-level era, the 48-level jump) and the page says so.
- **Exact pages from errors**: a negative binomial with mean = wrong tokens a page and a dispersion r solved
  from the exams' own figures. [fit, one assumption carried forward]

Why the dispersion matters: 18.5 wrong tokens spread evenly over 1,024 would leave exp(-18.5), that is no exact
page at all. The exam sees 4.3% exact, so errors cluster into a minority of pages. Solved from the 23:24 exam:
r = 1.09 (Python), 0.69 (C), 0.97 (Rust); larger r means more even. The fit carries today's clustering forward
unchanged, and that is its weakest step: if errors keep concentrating, exact pages rise faster than the fit
says; if they spread out as the common ones are learned, slower. [hypothesis]

A power law fitted on the seven post-resume exams alone has exponents -5.7 / -4.7 / -6.1 over a token span of
x1.154: too narrow to tell a power law from an exponential, so it is not a third reading, it is the pace again.

## 3. The projection

Target Tuesday 2026-12-09 00:00, 48.2 h from the reading at 23:48. Exact pages, percent of 256:

| language | now | +12 h pace / power law | +24 h pace / power law | Tuesday 00:00 pace / power law |
|----------|-----|------------------------|------------------------|--------------------------------|
| Python   | 4.3 | 21.3 /  5.1 | 60.7 / 5.8 | **97.9 /  7.2** |
| C        | 7.0 | 17.1 /  7.5 | 37.6 / 8.0 | **87.8 /  8.7** |
| Rust     | 7.8 | 33.7 /  9.4 | 75.7 / 10.8 | **99.2 / 13.5** |

[fit] "Pace" = the errors keep the hourly ratio measured since the resume. "Power law" = they keep the slope
of the run's whole life in tokens. The gap between the two is the honest size of what is not known.

When a share of exact pages is reached, under four paces (2026-12-07 is Monday, 12-08 Tuesday):

| language | share | pace since resume | last pair's pace | power law, since resume | power law, whole run |
|----------|-------|-------------------|------------------|-------------------------|----------------------|
| Python   | 20% | Mon 11:19 | Mon 15:41 | Mon 14:36 | Dec 23 |
| Python   | 40% | Mon 18:00 | Tue 00:56 | Tue 01:20 | Feb 14 |
| Python   | 50% | Mon 20:48 | Tue 04:48 | Tue 06:23 | Apr 09 |
| C        | 20% | Mon 14:07 | Tue 10:32 | Mon 18:10 | not reached |
| C        | 40% | Tue 00:54 | Tue 12:44 | Tue 12:48 | not reached |
| C        | 50% | Tue 05:06 | Tue 22:56 | Tue 21:27 | not reached |
| Rust     | 20% | Mon 07:05 | Mon 07:30 | Mon 08:51 | Dec 11 |
| Rust     | 40% | Mon 13:37 | Mon 14:24 | Mon 18:29 | Dec 26 |
| Rust     | 50% | Mon 16:19 | Mon 17:15 | Mon 22:57 | Jan 08 |

[fit] C is the slow one and the one whose exact pages sat still longest (15 of 256 for six exams, 17:22 to 22:24, then 18).

## 4. What was registered before the tool existed

22:15 IST, from the same exam rows by hand (mnemosyne "CHINTAK PREDICTION", to be scored Tuesday night,
unchanged by this fit): floor 4 / 8 / 5% exact, judgment 62 / 26 / 72%, ceiling 98 / 54 / 99%
(Python / C / Rust). Falsifier: the hourly error ratio. The tool's pace reading now sits at that ceiling
and the whole-run power law at that floor; the registered judgment lies between and stays.

## 5. Saturation: the rule, written before the fact

To be applied Tuesday night, or whenever the question "is it saturated" is asked. Both must hold:

- **S1, exam**: the hourly error ratio is x0.98 or more in all three languages, four hourly exams in a row.
  That is under 2% of the remaining errors removed an hour.
- **S2, names**: on the first 64 pages a language, pages right with only names wrong rises by under 2 points
  between two reads at least 6 hours apart.

Why x0.98: one exam's errors a page move about 3% from their neighbours for noise alone (Rust: x0.902, then
x0.866), so a plateau has to be seen flat four times to count. [hypothesis, rule]
If the rule does not hold by Tuesday night, the stop still happens on the owner's word and the residual is
recorded as the start line of the next stage. As of 23:49: S1 is not met (x0.87 to x0.89 an hour); S2 not read.

## 6. What the curve cannot say yet: the names floor

Non-name errors fall faster than name errors: Python 10.31 -> 5.34 wrong non-name tokens a page between 17:22
and 21:23, while names stayed 76 to 92% of what remains. [measured, `codec_v2_error_anatomy.py`]
If name errors keep their slower pace, letter-exact pages plateau well under 100% and "pages right except
names" keeps rising after that. The plateau level is not in the data; it is what the next two days reveal.
There is no zero-compute series for "pages right except names": checkpoints roll (a/b), so only two reads
exist (17:22 and 21:23). A fresh one is a model pass and was not spent for this fit.

## 7. Order after the stop (owner's words kept)

"Then we have to train so that early short circuit checkout from the whole codebook can be executed later, but
for now exact reproduction is the first thing we have to do." Body plan of record: HYBRIDAGENT_VS_NCM.md, section 9.
Checklist for the night: `docs/handoff/TUESDAY_NIGHT_CHECKLIST.md`.

## 8. Reproduce

    cd ~/Documents/code/Chintak
    /home/riju279/.local/bin/uv run python scripts/codec_v2_progress.py --hours seg --bucket 30 --exams 8
    /home/riju279/.local/bin/uv run python scripts/codec_v2_progress.py --hours seg --fit-target "12-08 22:00" --json

The crossing times of section 3 were computed with the tool's own functions (`hourly_ratios`, `dispersion`,
`exact_share`, `log_log_slope`) on the same rows; they are not a separate script.

## 9. Monday morning reading, 2026-12-07 08:45 IST (added later, nothing above changed)

Trainer at step 218,720, 1.792 B tokens, up 16.4 h, no flags. Last exam 08:26, step 217,472:
Python 98.91, C 98.38, Rust 99.44 tokens right (23:24: 98.20 / 96.85 / 98.79). Exact pages of 256:
Python 27, C 55, Rust 68 (23:24: 11 / 18 / 20). [measured]

What moved overnight:

1. Wrong tokens a page 11.2 / 16.6 / 5.7; time to halve lengthened to 7.7 / 7.8 / 6.2 h
   (23:49: 4.9 / 6.2 / 4.6). The last hour's ratios: x0.978 / x0.902 / x0.972. [measured]
2. The two readings came towards each other and the top came down. Tuesday 00:00, 39 h away:
   pace x0.914 / x0.915 / x0.894 -> 75.7 / 72.1 / 93.7% exact; whole-run power law, now exponents
   -1.007 / -0.723 / -1.465 -> 16.1 / 25.2 / 38.9%. At 23:49 the same two read 98 / 88 / 99 and 7 / 9 / 14.
   The registered judgment (62 / 26 / 72) is still inside the bracket and stays. [fit]
3. Saturation rule S1 is not met, and Python is one exam from touching it: x0.978 against the x0.98 line,
   Rust x0.972, C x0.902. Token accuracy is nearly flat this hour for Python (+0.02) and Rust (+0.01)
   while their exact pages still rose (Python 26 -> 27, Rust 58 -> 68): the remaining errors are
   concentrating into fewer pages. [measured]
4. Training loss: ce 1.884 (23:41: 2.551), vq 11.177 (11.294); lr now 8e-05; 9,073 tokens/s; 8.33 GB;
   codes in use 97.1%. [measured]

Reading of it: the names floor of section 6 is showing itself as a flattening of token accuracy, earlier
than the pace reading of Sunday night allowed. Placed on the tool's functions: if all three ratios flatten at
x0.98 from now, Tuesday 00:00 reads 19.3 / 29.5 / 38.7% exact (5.1 / 7.5 / 2.6 wrong tokens a page), almost
exactly where the whole-run law now points. If each language keeps only its own last hour (x0.978 / x0.902 /
x0.971), it reads 20.3 / 80.2 / 44.9%. [fit; scored Tuesday night]
