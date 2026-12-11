# Epiplexity: what it says about our data stream

Source: "From Entropy to Epiplexity: Rethinking Information for Computationally Bounded
Intelligence" (arXiv 2601.03220v2; Finzi, Qiu, Jiang, Izmailov, Wilson, Kolter; Carnegie Mellon
and New York University; 65 pages). Code: github.com/shikaiqiu/epiplexity.
Own words; the paper stays on disk and out of git.

## 0. How it was read

1. A targeted read of about eight minutes, on the owner's instruction. No full passes.
2. Read: the abstract, the definition, all of Section 4 (how to measure), 6.3 (scaling),
   6.4 (data selection), part of Section 7.
3. Not read: the body of Section 5 (the three paradoxes), 6.1 (chess), 6.2 (natural data),
   the discussion, the appendices. Anything from those is marked "title only".

## 1. What it says

1. A model with limited compute cannot take everything out of data. The paper splits the
   information in data into two parts for such a model: the part it can learn, described by a
   short program, and the part that stays random to it.
2. The first part is called epiplexity. It grows with the observer's compute: the same data
   holds more for a bigger observer.
3. Three consequences (titles of Section 5): computation can create information; the ORDER of
   the data changes what is learned; likelihood training can produce behaviour more complex
   than the data's own process.

## 2. The estimator (the useful part)

1. Code each training item with the model as it is BEFORE training on that item. The model's
   description length is estimated as the sum over training of (loss before, minus final loss).
2. In plain words: the area under the loss curve above its final level.
   - The loss falls fast and then stays: much was learned, then nothing more.
   - The loss never falls (random data): nothing to learn.
3. It needs only a loss curve from an existing run, on items the model has not seen. That is
   the paper's own recommendation for ranking data sources.
4. Their evidence for data selection (6.4): a rule that gives more turns to the data subsets
   whose loss is falling faster beat uniform sampling on seven tasks. A 1.3B model, 125B
   tokens. The experiment is Jiang et al. 2025, read here through this paper.
5. A caution they state: subsets with a faster-falling loss often have a HIGHER loss, because
   there is more to learn in them. Low loss is not the signal. The fall is.
6. Tokenization (6.3): turning images into discrete tokens raised their learnable structure
   noticeably. Of their data, language had the most and images the least.

## 3. Applied to our run (read only, three minutes, no training)

Read: `runs/checks/control2/train.jsonl` (the plain recipe, steps 10,020 to 13,000, learning
rate 1e-4 constant) and `runs/writer_v1/train.jsonl`. The logged loss is the running training
loss on the taught codes. Lessons are served once (0 repeats served, 7,957 skipped), so the
loss is on lessons the model has not seen.

Result 1. The plain recipe. Lessons at difficulty 0.85 to 0.91 in every bucket.

```
  steps 10,125 to 11,375   mean loss 4.859
  steps 11,625 to 12,875   mean loss 5.022
  straight-line fit        +0.005 nats per 1,000 steps   (band 4.51 to 5.20)
```

The loss did not fall over 3,000 steps.

Result 2. The first run, easy lessons only (difficulty under 0.10).

```
  step 4,500   4.470
  step 5,500   4.446
  step 6,500   4.490
```

Flat since step 4,500.

Result 3. It agrees with two other readings of the same run: the judge's gain
0.745, 0.507, 0.499, 0.484; free writing 21.29, 19.78, 21.00, 20.28.

What it does and does not prove:

1. MEASURED HERE: for this model at this recipe, the lessons stopped lowering the loss.
2. NOT separated by this reading: an optimizer that is stuck; lessons with nothing new in
   them; a model too small to take more. The paper's frame treats the last two as one, because
   what is learnable depends on the observer.
3. Limits: the mix was matched by difficulty only, not by form, language, source or page size
   (their shares are balanced by design). The loss is a training loss, not a held-out loss.
4. NOT computable today: a loss per lesson kind. The log keeps the share of each kind, not its
   loss. So the paper's rule, follow the kinds that still fall, cannot be applied yet.

## 4. What it says to engineer

1. Log the loss per lesson kind (form, language, source, page size, hole given as text or as
   codes). One number per kind per row. Then the feed can follow the slope. A small trainer
   change; no extra GPU time.
2. Separate "stuck" from "spent" cheaply: 1,000 steps at a different learning rate. If the loss
   moves, it was the optimizer.
3. Judge a code system by this measure: the same pages, the same small model, once as text
   tokens and once as codebook codes; compare the two areas. This carries out the first
   paper's advice as well (judge a code system by a predictor trained on it).
4. Stop reading small recipe changes on a flat stream as evidence. A reading of plus or minus
   three points on a stream that teaches nothing is noise with a story.
5. Tries, not lesson kinds, produced the one large movement: the plain body writing text with
   25 tries reached 26.45 against 20.99 for one try (chronicle 017, Job 3). A blind pick among
   the tries came out 0.80 under the first answer. That is evidence about tries and the missing
   chooser. It is not evidence about any lesson kind.

## 5. What was not read at first

1. The body of Section 5, 6.1, 6.2, the discussion and Appendices B and C. Read later the same
   day; see Section 6.
2. Still not read: the proofs of Appendix A, the derivations of B.3 and B.4, and Appendices D
   to G (extra constructions and examples).
3. Not tried: requential coding on our data. It needs teacher sampling and is two to ten times
   slower.

## 6. Second read, later the same day: the rest of the paper, for data making

Read: Section 5 in full, 6, 6.1, 6.2, the discussion, Appendices B.1, B.2 and C.

### 6.1 Every data generator falls in one of three boxes

One setup, three generators, the same compute: predict a one-line cellular automaton 48 steps
ahead on 64 cells, from a random start (after a 1,000-step burn-in).

```
  generator          loss curve                 what the model gains
  periodic rule      falls, then flat, early    little of anything
  chaotic rule       never moves                nothing (all of it is random to the model)
  complex rule       falls slowly, keeps        structure, and it keeps growing with compute
                     falling
```

The shape of the loss curve is the test. It tells which box a generator is in.

### 6.2 Synthetic data adds something only if the recipe is not trivially reversible

1. For a model with limited compute, running a program can create information. So synthetic
   data is not empty by principle.
2. Their rule for making it: the transformations should not have simple, efficiently computable
   inverses. A reversible recipe teaches its inverse, then nothing.
3. The other failure is the chaotic box: a generator whose output the model cannot predict at
   all teaches nothing.

### 6.3 Hide part of what is given, not all of it and not nothing

1. Easy case: a random Markov chain over 8 symbols; some columns of its table are removed.
   With nothing removed the model only reads the table. With everything removed it only infers.
   With some removed it must do both, and it learns the most (measured epiplexity higher for
   every case strictly between). It learns reading first, inferring later.
2. Hard case: hidden input bits to an intractable rule. The loss ends at the number of hidden
   bits, and the compute needed grows exponentially with that number.
3. So: hide a few things, and not things that cannot be inferred.
4. This is the same lesson form as the first paper's masked code prediction (Section 4.1 of
   the LFM3 study). Two papers, one form.

### 6.4 The order of a lesson changes what is learned

1. Chess games, 5 billion tokens, models from 1M to 160M parameters. The same games written in
   two orders: moves then final board, or final board then moves.
2. The second order is harder: the model must infer the moves. It has more that stays random
   AND more learned structure.
3. After fine-tuning on 50,000 examples: equal accuracy on hard puzzles, clearly better on
   judging positions (the task further from the training one).
4. At small compute the gap disappears: the model has only picked up surface statistics.
5. Their caution: more learned structure does not promise it is the structure the task needs.

### 6.5 Intermediate steps pay only when each step is easy

1. Predicting a system through 2, 4 or 8 intermediate states was no better in their two-part
   score than predicting it in one jump. Only 16 fine steps were better.
2. Their reason: writing the intermediate states costs tokens. That cost beats the saving
   unless each step becomes genuinely simple.
3. Also: below a compute threshold the step-by-step model is worse; above it, it wins suddenly.

### 6.6 Natural data, and the compass

1. Web text, chess and small images, 5 billion tokens each: the learnable part is a tiny share
   of the total in all three. Web text has the most, then chess. The images hold the most
   information in total and the least that is learnable: over 99 percent is random to the model.
2. Two datasets can give the same held-out loss and very different transfer. Loss shows what
   stays unpredictable, not what structure was learned.
3. Their advice: judge pre-training data by the reusable structure it induces in a bounded
   model, not by held-out perplexity alone.

### 6.7 How they run the estimator, and what it assumes

1. One pass over the data, no repeats, items drawn independently. Then the sum of the final
   model's losses is estimated as the item count times its loss on unseen items.
2. A constant learning rate, with an averaged copy of the weights, instead of a decaying rate.
3. Model sizes are swept; the best points form a frontier (the lower convex hull, one median
   point per run).
4. For distillation: an averaged teacher, and a cap on the teacher-student gap; when the cap
   is passed the teacher is frozen until the student catches up.
5. Their own error list: a fixed architecture and optimizer, and finite sweeps. These do not
   change the ORDER of datasets when the gap is clear or a trend is visible along one axis.

Our stream meets the first two conditions: lessons are served once (0 repeats), and the control
run kept its learning rate at 1e-4.

### 6.8 Our four lesson kinds (scripts/writer_exp/feed_lessons.py)

```
  F1  fill the middle: the page with a hole; answer = the hole's tokens
  F2  fix by force: one function broken by ONE mutation from a list of four kinds
      (operator swap, statement removed, variable replaced, constant shifted); the record
      applied backwards restores the original
  F3  edit by instruction: old text of the changed region and the instruction, then the new
      code with that region as the hole
  F4  write from scratch: the instruction alone, then the new code with its first tokens
      as the hole
```

1. Disturbances: an unrelated sentence; a vague instruction (F2); churned lines (F1); the codes
   the body reads inside the hole (set by the trainer).
2. Sources: our pages, synthetic edits, real commits. Languages: Python, C, Rust. Holes: 64,
   128, 256, 512 tokens.
3. The mix is fixed by hand: four forms in equal quarters (the log shows 25.04, 25.04, 24.96,
   24.96). The paper's criticism of "diversity" mixtures made by hand applies to it.
4. The log keeps each form's SHARE, not its loss. So no form has been placed in a box yet.
   Only the whole mix has: flat (Section 3).

### 6.9 What this changes in the feed (no code yet)

1. Log the loss per lesson kind: form, source, language, hole size, disturbance.
2. Place each kind in its box by the shape of its curve.
3. Feed by the slope: grow the kinds still falling, shrink the rest, instead of fixed quarters.
4. Add two kinds, each with its own curve:
   - a hiding lesson: a random subset of the codes below the hole hidden, few at first;
   - an encoding lesson: the hole's true text given, its codes asked.
5. Keep the judge as the task measure. The curve says how much is learned, not whether it is
   the right thing.

### 6.10 Predictions, written before any test

1. F2 flattens first: its recipe has a short reversible form (one of four mutations).
2. F4 has the highest loss floor: the instruction leaves the code weakly determined, so much
   of the target stays random to any model of this size.
3. F1 and F3 carry most of the slope.
4. The encoding lesson is the easy direction, so it should saturate fast. If it does not, the
   text-to-codes mapping is what the writer is missing.
5. Level 32 from its own codes (50.33) says our rungs are hard steps, so the 13-level ladder
   costs more than it returns at this size (Section 6.5).

All five are HYPOTHESES until the per-kind loss exists.
