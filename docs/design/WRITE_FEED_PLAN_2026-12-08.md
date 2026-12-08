# The feeding pipeline for the write side (plan, 8 December 2026)

STATUS: a plan for debate. Nothing here is built. No run depends on it yet.

## 0. The owner's orders, in his words (8 December, about 18:30)

1. "you have to mix and match languages so that it doesn't overlearn Python or C or Rust".
2. "you have to plan how the data pipeline happens because last time you actually planned it, it happened properly.
   There was a disruption, and it learned the same rust again and again too much at some point of time."
3. "this data feeding pipeline also consists of those perturbations and ablations in the training".
4. "three types of things we send random instructions added or confused we send random noisy code we send normal code
   and normal instructions with fill in the middle we do all the mix and match of all".
5. "we have to figure out how we can do programmatically from static code".
6. "we will be streaming the data set we will not be downloading the data set if you have downloaded keep it as a buffer
   like 10 GB or twenty GB ... keep it as buffer but don't use it".
7. "initially make it simple to learn so that it doesn't pick up wrong signals and slowly and steadily ... make it harder
   ... until either it gives up or the training flattens ... dynamically ... hard lessons, easy lessons in an interleaved
   sinusoidal way ... sometimes you randomly throw some surprise".
8. Judge: "held out lessons first, then SWE rebange V2 with test".

## 1. What went wrong last time (docs/design/FEEDER_INTERLEAVE.md, 5 December)

1. The feeder took one whole parquet file at a time.
2. One file is 110 to 127 million tokens, about three hours of training.
3. So the language changed every three hours ("every update since 07:50 is Rust").
4. The fix then: one producer thread a language, the language most behind its quota serves next.
5. One restart re-served about 74,000 Rust blocks, 18 per cent of the tokens so far (issues.md, section M).

So two properties have to hold by construction, not by hope:

* A every window of lessons is mixed.
* B nothing is served twice across a restart.

## 2. What is different now

1. Then: uniform blocks of tokens. Now: lessons.
2. A lesson is: a source item, a language, a level k, a hole, a form, a set of disturbances.
3. The sources differ in size and kind (our own pages, synthetic edits, real commits).
4. Difficulty moves over time, by rule.

Three parts, each with one job:

```
 streams from the Hub                our static pages (on disk)
 NextCoder, CommitPackFT-rated,      python, c, rust files cut to
 EditPackFT-Multi                    1,024-token pages
        |                                      |
        | one reader thread a language        | one reader thread a language
        v                                      v
 +------------------------------------------------------------+
 | RESERVOIRS: at most 256 rows ready, a language            |
 +------------------------------------------------------------+
                         |
                         v
 +------------------------------------------------------------+
 | MIXER: language quota, level bag, form quota               |
 |       (the one most behind its quota serves next)          |
 +------------------------------------------------------------+
                         |
                         v
 +------------------------------------------------------------+
 | LESSON MAKER: difficulty d(step) sets swap, noise,        |
 |               vague instruction; the answer stays true     |
 +------------------------------------------------------------+
                         |
                         v
        ids, level k, codes of the levels before, true codes
```

## 3. Sources, with the counts measured today

| source | kind | python | c | rust | one row is |
|---|---|---|---|---|---|
| our stack (pages) | static code | many | many | many | a 1,024-token page |
| NextCoder (microsoft) | synthetic edits | 15,279 | 17,153 | 16,438 | instruction, old code, new code |
| CommitPackFT-instruct-rated | real commits, written instruction | 56,024 | 8,506 | 2,996 | instruction, old, new, rating |
| EditPackFT-Multi | real commits, commit title as instruction | 25,667 | 3,667 | 1,316 | old, new, subject, message |

1. NextCoder counts are unique edits (the card repeats each edit three times).
2. Real commits are Python-heavy. Rust runs out first there.
3. When a language runs dry in a source, that source gives less of the language.
   It never gives more of another language. (The "dry language" rule of 5 December.)

Proposed shares inside a language (flags, to be debated): static pages 50 %, synthetic edits 25 %, real edits 25 %.

Why: the first thing the body must learn is the codebook's codes of code. That is unlimited and clean.
Instruction editing comes on top of it.

## 4. The mixer: three rules

R1 language. Quota python = c = rust (one third of the lessons each, counted in lessons, not bytes).
   The language most behind its quota serves next.
   By construction: at every step the counts are within one lesson of the quota, and no more than
   two lessons of one language come in a row.

R2 level. A bag holds the 48 levels, shuffled. It is emptied one level a lesson, then refilled.
   By construction: every level comes exactly once in every 48 lessons. No level starves.
   A second bag does the same for hole sizes 64, 128, 256.

R3 form. The same rule against the form shares of section 5.

## 5. Forms, and the rule that keeps the answers true

THE CONSISTENCY RULE. The answer of a lesson is always the true result of the task it states.
Never a wrong instruction with somebody else's gold edit: that would teach "ignore the instruction".

| form | the body sees | the answer | from |
|---|---|---|---|
| F1 fill-in-the-middle | a page with a hole | the page's own tokens in the hole | our pages |
| F2 fix by force | a function broken by a known mutation; "this function is broken, find what is wrong and fix it" | the original function | our pages and the mutation list |
| F3 edit by instruction | old code and a written instruction | the new code | NextCoder, CommitPackFT-rated, EditPackFT |
| F4 write from scratch | an instruction and an empty page | the new code | the same rows, old code hidden |

F2 is the owner's law of 7 December: "break the function by force and then tell it that this function does
this, figure out what is wrong and fix that". The mutation list is the published one (absolute value,
arithmetic and relational operator replacement, logical operator replacement, statement removal, variable
replacement, constant shifts). Every mutation is known, so the true answer is always at hand.

## 6. Disturbances, each with its true answer

| disturbance | what changes | the answer | how much at difficulty d |
|---|---|---|---|
| D1 code swap (NCM's) | a share of the codes of the levels before k becomes random | the true codes of level k | rate 0.5 x d |
| D2 instruction noise | an unrelated sentence is appended to the instruction | unchanged | probability d |
| D3 vague instruction | the written instruction becomes "this function is broken, find what is wrong and fix it" | unchanged (F2 only) | probability d |
| D4 code noise | formatting churn, dead lines, comments stripped in the old code | the row's new code, the page's own text | 0.2 x d of the lines |

1. D1 is NCM's own recipe (mean rate 0.5, the levels before swapped, the answer clean).
2. D2 and D3 teach "read through noise", not "ignore the instruction": the answer never changes with them.
3. D4 is harmless by nature: noisy code is still code, and the page's text is its own truth.
4. "Mix and match": each disturbance is drawn on its own, so all combinations occur.
5. At d = 0 nothing is disturbed: the clean start the owner asked for.

## 7. Difficulty: d(step), a number from 0 to 1

1. Clean start: steps 1 to W0, d = 0. Proposed W0 = 400.
2. Ramp: d rises smoothly from 0 at W0 to d_max at step R. Proposed R = 2,000, d_max = 0.8.
3. Wave: d = ramp + 0.2 x sin(2 pi (step - W0) / 300). Hard, easy, hard: the owner's "sinusoidal way".
4. Surprise: one lesson in a hundred is drawn at d = 1.
5. The result is cut to [0, 1].

```
 d
 1 |                              surprise *
   |             *       *       *       *       *       *       *
   |         *       *       *       *       *       *       *       *
.8 |- - - * - - - * - - - * - - - * - - - * - - - * - - - * - - - * - -  d_max
   |     *       *       *       *       *       *       *       *
   |   *       *       *       *       *       *       *       *       *
 0 |____________________*______________________________________________  clean, d = 0
   0       W0 = 400                     R = 2,000                    step
```

6. The two dynamic rules, read every 200 steps from the held-out lessons:
   a. "It settles": three checks in a row gain less than epsilon. The ramp holds where it is.
   b. "Too hard": the training loss is above 1.5 times its best so far, or is not a number.
      The ramp goes back by 0.2 and holds for two checks.
7. epsilon is not guessed. The first clean run (d = 0, 400 steps) measures how much the held-out score
   moves up and down on its own. epsilon is set to twice that.

## 8. Streaming and the buffer

1. Every Hub source is read with streaming on. One reader thread a (source, language).
2. A reservoir holds at most 256 ready rows a language. The mixer never waits for the network.
3. Rows are dropped when the lesson would not fit: the lesson at most 1,400 tokens, the new code at most 1,024.
4. The copies already on disk (NextCoder 2.6 GB, EditPackFT-Multi 514 MB, CommitPackFT) are the buffer.
5. The buffer is read only when the Hub stream has been dead for 15 minutes. Every lesson taken from
   it is counted in the log. By default the count must be 0.

## 9. Nothing twice, across restarts (the 5 December bug, designed out)

1. Page ids are absolute: (language, file index, block index). Never counted from a restart.
2. The set of served page ids is saved with every checkpoint and checked before a page is served.
3. Stream positions are saved per reader: (shard, row). On resume a reader seeks to its position.
4. The reservoir contents are saved too, so no row is skipped and none repeated.
5. `repeated_rows` is printed in every update. It must be 0. A test makes it fail on purpose.
6. The static part of a lesson (level, hole, form, disturbances) is a pure function of (seed, lesson number).
   An interrupted run and an uninterrupted one produce the same lessons. A test compares them.

## 10. The log, one line every 100 steps

served python, c, rust and their shares | longest run of one language | forms in per cent | mean d |
swap, instruction noise, vague instruction, code noise counts | reservoir sizes | from_buffer | repeated_rows | dry streams

## 11. Judges (the owner's order)

1. Held-out lessons, never taught: codes right a level (1 to 31, 32 to 48) against the most frequent code.
   Then the whole frame. Then the decoded text.
2. SWE-rebench V2: 10,596 tasks in our languages, with tests.

## 12. Tests that can fail (to be written with the pipeline)

T1 every window of 30 lessons holds all three languages, each within one lesson of a third.
T2 a resume continues with exactly the unserved rows, in order; `repeated_rows` is 0.
T3 lessons 500 to 600 are identical with and without an interruption at lesson 520.
T4 no more than two lessons of one language in a row.
T5 every level once in every 48 lessons; every hole size once in every 3.
T6 d equals the formula at the steps W0, the first wave top, the first wave bottom, R; d is never below 0
   or above 1; with "it settles" the ramp does not move; with "too hard" it goes back by 0.2.
T7 consistency: a disturbed lesson's answer equals the clean lesson's answer for the same row; a swap
   changes only the codes of the levels before, never the answer; F2's answer is the original function.
T8 a dry stream stops nothing; the buffer is touched only after `--net-dead-minutes`, and counted.
T9 held-out ids never appear among the taught ids.

## 13. Dry run and first deployment

1. Dry run: 2,000 lessons built without any model. Counts and logs only.
2. First real run: d = 0 for 400 steps, to measure epsilon.
3. Only then the ramp is switched on.

## 14. What I need from the owner

1. Language share: equal thirds (my proposal), or another?
2. Source shares: pages 50, synthetic 25, real 25?
3. The curve: clean for 400 steps, ramp to 0.8 by step 2,000, wave of 0.2 over 300 steps, surprise 1 in 100?
4. The buffer: may it be used after 15 minutes of a dead network, or never?
5. Hole sizes 64, 128, 256 in a bag?
