# The feeding pipeline for the write side (plan v2, 8 December 2026, 19:40)

STATUS: a plan, to the owner's rulings of 19:25. Nothing of it is built. It waits for his word.
v1 (earlier today) asked five questions. Section 0 has his answers. Sections 12 to 14 are new:
how it will be built, the adversarial tests, and what is still open.

## 0. The owner's rulings (19:25, his words)

1. Language: "equal thirds, no problem. But you have to mix them efficiently. If one language has more data,
   let that data dominate later. But based on how much data is available".
2. Sources: "50 % of our pages, synthetic edits 25 %, real commits 25 %, no problem" (also by availability).
3. Curve: "rise to 0.9 by step 2000, wave over [300 steps] yes, surprise has to be 5 % not 1 %".
4. Buffer: "used after 15 minutes of dead network".
5. Holes: "has to be mixed: 64, 128, 256, 512".
6. "Plan how you will build. Don't just keep on building. Plan to the specifications and don't make
   tautological tests. Make adversarial tests so that you know where it can fail."

## 1. What went wrong last time (docs/design/FEEDER_INTERLEAVE.md, 5 December)

1. One whole parquet file was fed at a time. A file is 110 to 127 million tokens, about three hours.
2. So the language changed every three hours ("every update since 07:50 is Rust").
3. One restart re-served about 74,000 Rust blocks, 18 per cent of the tokens so far.

Two properties must hold by construction: A every window is mixed. B nothing is served twice across a restart.

## 2. The picture

```
 Hub streams (ranged reads, never whole files)     our stack on disk
 NextCoder, CommitPackFT-rated, EditPackFT         data/stack_v2/dedup/data/{python,c,rust}
        |                                                 |
        | one reader thread a (source, language)         | one reader thread a language
        v                                                 v
 +--------------------------------------------------------------+
 | RESERVOIRS: at most 256 rows ready, a (source, language)    |
 +--------------------------------------------------------------+
                         |
                         v
 +--------------------------------------------------------------+
 | MIXER: language share, source share, level bag, hole bag     |
 |       the one most behind its share serves next              |
 +--------------------------------------------------------------+
                         |
                         v
 +--------------------------------------------------------------+
 | LESSON MAKER: difficulty d(step) sets swap, instruction      |
 |   noise, vague instruction, code noise. The answer stays true |
 +--------------------------------------------------------------+
                         |
                         v
          ids, level k, codes of the levels before, true codes
```

## 3. Stock, measured today (so "availability" is a number, not a feeling)

| language | pages (estimate) | synthetic edits | real commits | real runs dry after |
|---|---|---|---|---|
| python | 6,222,656 | 15,279 | 81,691 | 984,000 lessons, 149 h |
| c | 4,263,672 | 17,153 | 12,173 | 147,000 lessons, 22 h |
| rust | 2,419,922 | 16,438 | 4,312 | 52,000 lessons, 7.9 h |

1. Pages: 54, 37 and 21 parquet files of the dedup stack (10.72, 6.73, 3.41 GB), at 118 million tokens
   a file, cut to 1,024 tokens. An estimate: the true page count is printed by the dry run (S6).
2. Real commits: CommitPackFT-rated plus EditPackFT-Multi, one pass over each row.
3. Synthetic edits: NextCoder, unique edits.
4. Hours at 0.547 seconds a lesson, the pace measured in P1 tonight.
5. Rust's real commits are the first thing to run out: about eight hours into training.
6. Synthetic edits run out after about 28 to 31 hours, all three languages.
7. So "later" is tomorrow. The share rule below must be real.

## 4. The mixer

R1 language. Every language starts at one third.
   A language's share is the smaller of one third and what its remaining stock can fill.
   The freed share goes to the other languages in proportion to their remaining stock.
   Shares are recomputed every 2,000 lessons and move by at most 2 points at a time.
   By construction, while all three can fill a third: counts within one lesson of a third at every step,
   and never more than two lessons of one language in a row.

R1b sources, inside a language. Pages 50, synthetic 25, real 25.
   A source that ran dry yields its share to the same language's other sources, by their remaining stock.
   It never gives the share to another language.

R2 level. A bag of the 48 levels, shuffled, one level a lesson, refilled when empty.
   Every level exactly once in every 48 lessons.

R3 hole. A bag of 64, 128, 256, 512, one a lesson, refilled. Each once in every four lessons.

R4 form. The most behind its share serves next (section 5).

## 5. Forms, and the rule that keeps the answers true

THE CONSISTENCY RULE. The answer of a lesson is the true result of the task it states.
Never a wrong instruction with somebody else's gold edit. That teaches "ignore the instruction".

| form | the body sees | the answer | from |
|---|---|---|---|
| F1 fill-in-the-middle | a page with a hole | the page's own tokens in the hole | our pages |
| F2 fix by force | a function broken by a known mutation; "this function is broken, find what is wrong and fix it" | the original function | our pages, the mutation list |
| F3 edit by instruction | old code and a written instruction | the new code | NextCoder, CommitPackFT-rated, EditPackFT |
| F4 write from scratch | an instruction and an empty page | the new code | the same rows, old code hidden |

1. F1 and F2 come from pages (the 50 %), half each. F3 and F4 come from the edit rows (25 + 25), half each.
2. F2 is the owner's law of 7 December: "break the function by force and then tell it that this function
   does this, figure out what is wrong and fix that". The mutation list is the published one (operator
   replacement, statement removal, variable replacement, constant shifts). Every mutation is recorded.
3. One lesson is one weight. A level with one unit in the hole counts as much as one with 512.
   This is a choice. A flag `--weight-by-units` switches it. Both are tested (A19).

## 6. Disturbances, each with its true answer

| disturbance | what changes | the answer | how much at difficulty d |
|---|---|---|---|
| D1 code swap (NCM's) | a share of the codes of the levels before k becomes random | the true codes of level k | mean rate d / 2 a level |
| D2 instruction noise | an unrelated sentence from another row is appended | unchanged | probability d |
| D3 vague instruction | the written instruction becomes "this function is broken, find what is wrong and fix it" | unchanged (F2 only) | probability d |
| D4 code noise | formatting churn, dead lines, comments stripped in the old code | the row's new code, the page's own text | 0.2 x d of the lines |

1. D1 is NCM's recipe: the levels before swapped, the answer clean. The per-level rates are copied from
   `reference/ncm` at build time (S2), never from memory.
2. D2 and D3 teach reading through noise. The answer never moves with them.
3. D4 is harmless by nature: the page's own text is its own truth.
4. Each disturbance is drawn on its own. All combinations occur.
5. At d = 0 nothing is disturbed.

## 7. Difficulty d(step), 0 to 1

1. Clean: steps 1 to 400, d = 0.
2. Ramp: smooth rise from 0 at step 400 to 0.9 at step 2,000.
3. Wave: plus 0.2 x sin(2 pi (step - 400) / 300).
4. Surprise: one lesson in twenty after step 400 is drawn at d = 1.
5. Cut to [0, 1]. So the wave tops touch 1.0 once the ramp has passed 0.8.

```
 d
 1 |                         *       *       *       *       *       *       *
   |            *       *       *       *       *       *       *       *       *
.9 |- - - - * - - - - * - - - * - - - * - - - * - - - * - - - * - - - * - - - * -   0.9
   |      *       *       *       *       *       *       *       *       *       *
 0 |____________*______________________________________________________________  clean
   0          400                              2,000                          step
```

Computed with the formula: step 400 d = 0.000; 1,200 d = 0.277; 2,000 d = 1.000; 2,050 d = 0.900;
2,075 d = 0.800.

6. Three brakes, read every 200 steps from the held-out lessons, awake only after step 1,000:
   a. "It settles": three checks in a row gain less than epsilon. The ramp holds.
   b. "Too hard": the training loss is above 1.5 times its best, two checks in a row. The ramp goes
      back by 0.2 and holds for two checks.
   c. "It gives up": five "too hard" checks in a row. d goes to 0 and stays until the loss is back
      under 1.2 times its best. The log says `gave_up`.
7. epsilon is measured, not guessed: twice the natural up and down of the held-out score in the first
   clean run (400 steps at d = 0).

## 8. Streaming and the buffer

1. Readers use ranged reads on the Hub files (HfFileSystem and pyarrow). No shuffle buffer: a shuffle
   buffer forgets its position, and that is how a restart repeats rows.
2. A reader's position is (file, row group, row). On resume it seeks there.
3. A reservoir holds at most 256 rows, a (source, language). The mixer never waits for the network,
   with one exception: the language most behind its share is waited for up to 30 seconds. If the wait
   runs out, the next language serves and `impatient` is counted. It is printed.
4. Rows that would not fit are dropped: a lesson at most 1,400 tokens, the new code at most 1,024.
5. The copies on disk are the buffer. They are read only when the Hub stream has been dead for
   15 minutes. Each lesson taken from them is counted (`from_buffer`).
6. A buffer row carries the same id as the stream's row. When the stream returns and reaches it, it is
   skipped. So the buffer can never cause a double serve.

## 9. Nothing twice, across restarts

1. Page ids are absolute: (language, parquet file, row). Never counted from a restart.
2. Every page and row is also hashed. A page that sits in two files is served once.
3. The set of served ids, the reader positions, the reservoirs, the two bags and the difficulty state
   live in ONE file together with the model weights. A crash can leave the pair old, never mixed.
4. `repeated` is printed in every update and must be 0.
5. The static part of a lesson (level, hole, form, disturbances) is a pure function of (seed, lesson number).
   An interrupted run and an uninterrupted one produce the same lessons.

## 10. The log, one line every 100 steps

served python, c, rust, shares, longest run | sources % | forms % | mean d, surprises | swap, noise, vague,
code noise | reservoirs, dry, impatient | from_buffer | repeated (0) | no-op mutations (0) | ramp state

## 11. Judges (the owner's order)

1. Held-out lessons, never taught: codes right a level (1 to 31, 32 to 48) against the most frequent code
   (55.79 in the fine levels tonight), then the whole frame, then the decoded text.
2. SWE-rebench V2: 10,596 tasks in our languages, with tests.

## 12. How it will be built (one stage a commit; nothing starts before the owner's word)

CPU only while the card is busy. A stage is committed when its adversarial tests pass and a mutation check
of at least 8 breaks is caught in full.

| stage | file | delivers | tests | about |
|---|---|---|---|---|
| S1 | `scripts/writer_exp/feed_sources.py` | readers with positions, reservoirs, the buffer rule | A3, A4, A5, A6, A7, A23 | 50 min |
| S2 | `scripts/writer_exp/feed_lessons.py` | F1 to F4, the mutation list, D1 to D4 | A14 to A18, A20 | 70 min |
| S3 | `scripts/writer_exp/feed_mixer.py` | R1 to R4, d(step), the three brakes | A8 to A13 | 50 min |
| S4 | `scripts/writer_exp/feed_state.py` | the one checkpoint file, resume | A1, A2, A24, A25 | 40 min |
| S5 | `scripts/writer_exp/feed_log.py` | the update line | A21, A22 | 20 min |
| S6 | dry run, no model | 2,000 lessons of every form, counts, leaks, speed | A17, A18, A20, A26 | 20 min |
| S7 | `scripts/writer_exp/writer_train.py` | the loop: lessons in, P1's head and adapters, checkpoints, MLflow | A1, A13, A24 on the real loop | 70 min, the card for the smoke |
| S8 | first run | d = 0 for 400 steps, to measure epsilon | | 20 min on the card |

1. S1 begins with one spike: open one NextCoder parquet on the Hub with a ranged read and read row group 0
   only. The bytes read are printed. If ranged reads do not work as believed, S1 stops and I report.
2. The trainer (S7) reuses what is proven tonight: `p1_codes.py` for the lesson, the head and the adapters.
3. The first real run is S8. The ramp is switched on only after epsilon exists.

## 13. Adversarial tests: each one injects a failure or brings its own oracle

A test that only repeats what the code does proves nothing. Each test below either attacks the pipeline
(a planted fault) or checks it against a record the test keeps itself.

REPLAY AND RESTART
A1 replay: the run is killed at lesson 5,000 and resumed. The test keeps its own list of served ids.
   The second run's ids must be disjoint from the first and equal to an uninterrupted run's.
A2 relative ids (the 5 December bug): a page is planted in two parquet files and a stream is restarted
   from file 0. No content hash may be served twice.
A7 shuffle buffer: the reader module must not import `datasets.load_dataset` (static check). A mutation
   that adds it fails the test.
A24 torn checkpoint: the weights and the data state must come from one file. A mutation that saves two
   files fails the test.
A25 held-out leak: the test's list of taught ids and held-out ids must be disjoint.
A26 quiet drift: the FIM ids and the vocabulary size are checked at start. A changed tokenizer stops the run.

STREAMS
A3 stuck reader: a reader blocked forever on a dead socket. The other languages must keep flowing within
   2 seconds. At 14 minutes of injected clock `from_buffer` is 0; at 15 minutes it may grow. When the clock
   says the network is back, `from_buffer` must stop growing.
A4 dead reader: a reader that raises must stop the run with its error in the log, within one lesson.
   A silent fallback fails the test.
A5 end of stream: a source with 3 rows reports dry after 3 and never blocks. Its share goes to the same
   language's other sources.
A6 language drift by speed: Rust delivers 1 row a second, Python 1,000. Over 3,000 lessons the shares
   must stay within one lesson of the quota and `impatient` must be 0. With Rust at 0.1 rows a second,
   `impatient` must be above 0: honest, not hidden.
A23 buffer double serve: the stream returns and reaches rows already served from the buffer. They must
   be skipped: `repeated` stays 0 and `skipped` equals the buffer count.

MIX
A8 level bag: resumed in the middle of a bag, every 48 lessons still hold each level exactly once.
A9 hole bag: each of 64, 128, 256, 512 once in four lessons. A page too short for a 512 hole with a
   prefix and a suffix on both sides is skipped by rule.
A10 the curve: d at steps 400, 1,200, 2,000, 2,050, 2,075 equals 0.000, 0.277, 1.000, 0.900, 0.800;
   d stays in [0, 1] over 100,000 steps; surprises 5.0 % (0.1) after step 400 and 0 before it.

BRAKES
A11 one loss spike (three times the best, one check) must not move the ramp. Two in a row must take it
   back by 0.2 and hold for exactly two checks.
A12 a flat held-out score before step 1,000 must not trigger "it settles".
A13 a diverging loss (five times the best, five checks in a row) must bring d to 0, print `gave_up`, and
   keep it at 0 until the loss is back under 1.2 times its best.

TRUTH OF THE ANSWERS
A14 swap leaking into the answer: a mutation that swaps the answer codes too. The test compares against
   the clean lesson's codes for the same page, level and units.
A15 instruction noise leaking: the appended sentence must not be the row's own instruction and must not
   contain the new code. The answer must equal the clean lesson's answer.
A16 a mutation that changes nothing: 2,000 F2 lessons. In at least 99.9 % the answer must differ from
   the input, and applying the recorded operator at the recorded place to the answer must give the input.
A17 answer leak in F1: with code noise on, the answer must equal the noisy page's tokens in the hole,
   token for token, and those tokens must be absent from the context at that place.
A18 answer leak in F3 and F4: the new code may stand after the middle marker only, never before it.

WEIGHTS, SPEED, MEMORY, LOG
A19 weights: a one-unit lesson and a 512-unit lesson. The loss must equal the hand-computed mean under
   `--weight-by-units` off, and the hand-computed unit-weighted mean under it on.
A20 GPU starvation: a mutation that sleeps 0.3 s in F2. 2,000 lessons of every form must build in under
   2,000 x 0.12 s on four threads, or the test fails.
A21 memory: a reader that pushes 10,000 rows fast. A reservoir must never hold more than 256. After one
   million served ids the set must take under 150 MB.
A22 a lying counter: a mutation that computes `repeated` from the wrong set. The test's own id list must
   agree with the log's served, repeated (0) and from_buffer.

## 14. Open, for the owner

1. My reading of ruling 1: equal thirds while every language can fill a third. When a language's stock
   thins (Rust's real commits, about eight hours in), its share thins with the stock, and the others take
   the rest in proportion to their own stock. Is that what you meant?
2. Weight: one lesson one weight (a coarse level with one unit counts as much as a fine level with 512),
   or weight by units? My proposal: one lesson one weight.
3. May a real-commit row be used a second time later, with a new hole and new disturbances (counted as
   an epoch), once all rows have been seen once? My proposal: yes, up to four passes, only after a full
   first pass.
4. The go for S1 to S6 (CPU, about four hours). S7 and S8 need the card and wait for P1's result.
