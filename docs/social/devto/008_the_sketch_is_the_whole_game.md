A line of C came back from my model as `_MAJOR  DED = = 8863,`.

The number is right. The name was a long uppercase constant, and the model replaced it with one that looks like it belongs. In Rust it wrote `useuse;` and `::::;` where `use byteorder::{ByteOrder, LittleEndian};` should have been, and it put the comment words where comments go.

That is what next concept modeling looks like when you build the smallest version of it and put a normal open model on top. This post is not about a chatbot's mistakes. It is about what the idea does when it meets a page of code: where the gain lives, how right the coarse part has to be, and why drawing more samples will not save you. Every number comes from a file in the repo, and the scope is one machine, three languages and one hole size, said at each step.

## What the thing is

Next concept modeling (arXiv 2610.14162) stops predicting one token at a time. A tokenizer turns text into codes on levels, coarse to fine. The generator predicts all the codes of one level at once, conditioned on the reconstruction of the levels below it. Eight to thirty-two steps instead of a thousand.

The paper's benchmarks are prose and Sudoku. Code is not among them. So the first question was plain: does the idea hold on a page of source code at all?

## The reading half works

The first half is the tokenizer, the part that reads a page into codes and puts it back. On pages it had never seen, it reads back 99.30 percent of Python's tokens, 98.69 of C, 99.67 of Rust.

Then the fall. Whole pages that come back perfect: 24.61 percent in Python, 34.77 in C, 46.09 in Rust. One page in four.

I was happy about the 99 for about a day. You ship pages, not tokens. And 87 to 92 percent of what is still wrong is a name: an identifier that a person invented once, in one file.

That matters because the NCM paper lists the same weakness among its failure modes: its tokenizer swaps named entities. On code, the named entities are most of what a program means.

## The writing half: a normal model, put through codes

The second half is a writer. It is a normal open language model with a small adapter, taught to write the codes level by level, the way the NCM generator does.

Its free writing reads 21.29 percent of the hole's tokens. The true codes read 99.22. So the first honest reading: it is far from reading. Here is what the pages said about why.

### 1. The sketch is the whole game

Hand the readout the true coarse codes through level 32 and nothing else, with the writer writing nothing at all: the hole reads 85.43.

Now let the writer add its own fine levels, 33 to 40, on top: 81.72. The finishing takes 3.71 points away.

The first 32 levels alone read 85 of the 99 that all 40 read. Whatever road you take to a writing model, it is one question: where does a better sketch come from?

### 2. The sketch does not have to be perfect

A perfect sketch reads 85.43. Make 25 of every 100 sketch codes wrong: it still reads 64.93.

That is a useful number if you are building coarse to fine anything. You do not need the coarse levels to be right. You need them to be mostly right, and then a good deal of the detail can be wrong without sinking you.

### 3. Detail does not find a name

The shape is there by level 32. The fine levels do not sharpen it. They swap one wrong name for another.

The judge agrees: all the gain sits in the six coarse levels; the fine ones sit at zero. More levels are not a repair loop for identity.

### 4. Codes help a normal model, but only on long holes

The same body, writing plain text into the same 256-token hole, reads 13.13. Through codes it reads 21.29. At that size the code path is ahead.

In holes of 64 tokens or less, text is ahead (38.6). So the claim is narrow, and I will keep it narrow: for a long span, a normal model does better through a coarse sketch than by writing straight on.

### 5. A better answer exists, and the model cannot pick it

Draw 25 tries at a gentle temperature. The best of them reads 22.79 against a first answer of 20.28. In 189 of 600 tries, the try beat its page's first answer.

So the headroom is real. But no picker that lacks the answer key comes near it: the best blind pick gains 0.49. The model's own confidence, and the agreement between its drafts, pick nothing.

Best of N is not a strategy. Selection is, and selection needs information from outside the model.

### 6. What failed this morning

Three results from today, so the picture is not only the wins.

A text draft of the plain body, turned back into codes, is not a sketch: it reads 11.33 against the writer's 21.29.

A second round, where the writer's text is encoded and fed back to it, is flat: 21.47 to 21.50.

And the writer's own coarse codes match the teacher's on about 5 of 100 positions. It has not learned to sketch. That is the open problem, and it is where I am.

## What this means if you are adding NCM to a normal model

Three rules, each with its number.

1. Spend your effort on the sketch. True coarse codes alone read 85. Everything after is worth less than 4 points, and it can be negative.
2. Do not ask detail to fix identity. Names are 87 to 92 percent of what is left, and finer levels trade one wrong name for another.
3. Do not trust the model to pick its own best. The best of 25 beats the first answer. Its confidence cannot find that best.

And the clue I am following: of Python's wrong tokens, 65.4 percent have the right token elsewhere on the same page. The answer is usually not missing. It is just not where guessing looks. So the write side has to point, not guess.

## Scope, said plainly

One machine. A small body with a small adapter. Three languages. Holes of 256 tokens on 24 pages for the sketch tests. None of this is a claim about frontier models, and none of it is a product. It is a map of where the difficulty sits when the idea is put on a normal model, drawn from the first weeks of trying.

## Where the numbers live

- Reading half, 99.30 / 98.69 / 99.67 and the whole pages: `docs/handoff/MORNING_REPORT_2026-12-08.md`
- Errors are names, 87 to 92 percent, and the 65.4 percent: `docs/research/LOOP_GATE_2026-12-08.md`
- What the body wrote, and the judge per level: `docs/handoff/WRITER_NIGHT1_RESULT_2026-12-09.md`
- The sketch numbers and the draw curve: `docs/design/ONE_PAGE_FOR_THE_ROAD_2026-12-11.md`
- This morning's three results: commit `fadf386`
- The paper and its lineage: `docs/research/NCM_DEEP_DIVE.md`

All of it is public in [hr1juldey/Chintak](https://github.com/hr1juldey/Chintak). Work in progress, not a product.

Next: why a score that keeps rising can hide a codebook that is going stale, and the one reading that caught it.
