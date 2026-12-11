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
5. Richer lessons, not more steps. Our one large gain (+5.47) came from giving the hole as
   text. Whether that kind of lesson still falls is unknown, because of item 1.

## 5. Not read, not verified

1. Sections 5, 6.1, 6.2, the discussion and the appendices of the paper.
2. The chess result and the natural-data numbers (titles only).
3. Whether requential coding would rank our data differently. It needs teacher sampling and is
   two to ten times slower.
