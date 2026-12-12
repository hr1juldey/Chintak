# B: the end-to-end proof, nothing handed, with the instruction

Written 12 December 2026, 12:23 IST (committed d919ebf), before any number existed. The rule and the predictions
(section 4) are not edited after a number comes; what came is added under section 7. How it was built is written
under section 3a, also before any number.

## 1. The owner's words

12 December, about 11:27, verbatim:

> What I want to prove is given the text with a hole and an instruction from one side. What is the
> probability of a right answer filling that hole from the other side? And you monitor the
> intermediate steps, you don't help it out. You may help it out in cases where actually it is
> already proven that helping out or not helping out doesn't matter, it is already proven that it
> will work. Other than that, don't help it out. Then the network will learn the wrong lesson. So
> the thing is it has to end-to-end proof is already there, then you isolate portions where you do
> local optimizations. But if you from the start and from the get-go help the model in the coarser
> codes, then there is no meaning. So what you do is you create a system that takes what a real
> coding agent eats and spits out what a real coding agent will spit out with two calls everything
> whatever is needed

And at about 12:10: "go with the instruction and then start the training properly".

| his sentence | how B meets it |
|---|---|
| text with a hole and an instruction in | the feed's own lessons: a broken function with an instruction, an old region with an instruction, an instruction alone (`feed_lessons.LessonMaker`) |
| the probability of a right answer | holes exact, divided by the holes judged, beside the blind guess's own |
| monitor, do not help | every written level's codes are counted and never fed back |
| help only where proven not to matter | levels 2 to 24 are dropped, not handed (0.88 points together, 6 Dec); the cost is measured again before any lesson |
| what a real coding agent eats | the four lesson forms of the write feed, in its shares: a quarter each |
| in two calls | CALL 1 the body writes the codes, CALL 2 the codebook's readout turns them into text |
| end to end first | training is a walk on the model's own codes. No teacher forcing, not in training |

## 2. The system

INPUT: what a coding agent is given. In the body's own fill-in-the-middle layout:
`[the instruction lines, when there is one] <|fim_prefix|> code before the hole <|fim_suffix|>
code after the hole <|fim_middle|>`.

CALL 1, the body. The context is read once and kept. Then for each written level, coarse to fine,
the body makes one short pass over the hole's tokens and names the code of every unit of that
level that touches the hole.

CALL 2, the codebook's readout. After each level it turns the codes so far into the text the body
reads at the next level. After the last level that text is the answer.

OUTPUT: the hole's text.

Inside the hole nothing is ever the codebook's. At every written level the codes are the model's
own, each level read over what its own codes below decode to. Outside the hole the codes are the
codebook's own encoding of the visible code. That is the system's front end, not a gift.

The model writes levels 1 and 25 to 40. Seventeen.
- 2 to 24: dropped. Switched off together they cost 0.88 points of tokens right (6 Dec).
- 1: written. Never measured alone, so not proven safe to drop.
- 41 to 48: dropped. The card script measures the whole cost of the dropped levels before the
  first lesson and stops above one point.

WHAT LEARNS: LoRA rank 64 on the frozen 1.5B body and the writer's own code head, its bias
starting at the code frequencies. Fresh. Not the step 11,000 writer, which learned on handed codes.

## 3. The lessons and the exam

THE LESSONS are the write feed's own forms, made by its own `LessonMaker` from rows on disk
(`data/stack_v2_write/transit_edits`, the three edit datasets; row counts read 12 Dec 12:45):
- F1, a plain hole in a page (a quarter of the lessons). No instruction.
- F2, a function broken by one recorded mutation. The body sees the broken function and the
  instruction; the answer is the original line.
- F3, the old text of the changed region and the instruction; the answer is the new region.
- F4, the instruction alone; the answer is the first 64 to 512 tokens of the new code.
Edit rows: synthetic `microsoft/NextCoderDataset` (63,520 rows a language), real
`chargoddard/commitpack-ft-instruct-rated` and `nuprl/EditPackFT-Multi` (Python 81,677, C
12,173, Rust 4,312). Languages rotate a third each. Holes of 64, 128, 256, 512 tokens in a bag.
No disturbances in B1: every instruction is the true one, no noisy code. That is the owner's
"start simple"; they are the next phase.

TRAINING, no help: one step is four lessons, one written level k. The written levels under k are
the model's own, a walk without gradient in eval mode. At k one pass a lesson keeps its gradient
and its codes are scored against the codebook's. The codebook's codes are the target, never an
input. One function, the walk, is the lesson's road and the exam's road.

EXAM A, THE ANSWER to the owner's question. 72 lessons never trained on, nothing handed:
- F2 on 24 of the judge pages: a broken function and the instruction "this function is broken,
  find what is wrong and fix it".
- F3, 24: 2 sources x 3 languages x 4, each with its written instruction.
- F4, 24: the same split, the first 64 tokens of the new code.

EXAM B, the line the ladder used. The 48 plain judge pages, the hole the middle 256 tokens.

WHAT IS REPORTED on each exam:
- THE ANSWER: holes exact and P(right answer) = holes exact / holes judged; a page's tokens right
  with its spread over lessons; the longest right start; by form and by language.
- WATCHED: a written level's own codes against the codebook's, the frequency floor under it, and
  the hole's reading after it. Counted, never fed back.
- THE LINES, each with handed codes and named so: the blind guess (the same two calls, the head
  writing the most frequent code at every level); the ceiling (the codebook's codes at the
  written levels, nothing at the dropped ones); the codebook's own reading with all 48 levels.
- The writer of record, 21.19 tokens right on exam B's pages with the codes of levels 1 to 27
  handed. It never ran on exam A.

## 3a. As built (13:30 IST, still before any number; sections 1 to 6 above are left as first written)

1. The exam is larger than first written. The edit rows come from three stores (synthetic, commitpack, EditPackFT),
   so exam A is F2 on 24 judge pages, F3 on 36 and F4 on 36: up to 96 lessons, not 72. A lesson that does not fit
   the card (a frame over 1,024 tokens, a hole over 64 tokens for F3 and F4) is counted as dropped and named.
   The prediction "0 to 6 of 72" was written for 72: the same proportion is 0 to 8 of 96.
2. The body stays in eval mode on both roads, lessons and exam: its dropout is off everywhere. The walk keeps the
   context's cache, and a pass with a cache cannot run under gradient checkpointing. So it is the same body that
   teaches and that is judged.
3. One lesson is walked at a time, four a step. The step's loss is the mean of the four.
4. The card's reading (`nvidia-smi`) is waited for three seconds and no longer: it hung for 45 s once under the
   tests. A card that does not answer reads none, and the lessons go on.
5. The first run is cut by time, not by steps: the pace is measured at the first row and the steps are cut to the
   budget. A run whose loss does not fall stops and says it is no reading.
6. The launcher is `scripts/e2e_launch.sh`. The smoke is `scripts/e2e_launch.sh --smoke <name>`.

## 3b. As built on the card (14:40 IST, changed 14:58 IST, still before the first run's number; commits `3bace2d`, `27da59f`, `b0fa409`, `bd7dc50`)

1. The pool's pages are cut by B itself: 6,240 pages, a page of each language in turn (2,080 Python, 2,080 C,
   2,080 Rust). The ladder's 6,240 pages were all Python (the shared cutter fills its budget from the first shard):
   B never reads them.
2. The pool as the card built it (`runs/e2e/cache/pool_v2_1500_4_256_s0.pt`, 12 Dec 14:13:23): 4,472 lessons.
   F1 1,125, F2 504, F3 1,403, F4 1,440. C 1,351, Python 1,444, Rust 1,677. From pages 1,629, from real edit
   rows 1,500, from synthetic rows 1,343. Section 3 says half from pages and half from edit rows: as built it is
   1,629 from pages and 2,843 from rows.
3. A synthetic row whose file is named for one language but whose own text is another's (the store's files are
   named by their first row) is passed over where it sits: never a lesson, never an exam row. In building the
   pool 76,313 such rows were read and passed over.
4. The exam as built: 54 lessons never taught (F2 16, F3 13, F4 25; C 14, Python 16, Rust 24) and 48 plain judge
   holes of 256 tokens. Section 5's prediction names 48 holes: the exam's lessons judge 54.
5. Lessons not fitted, with the reason: no function 960; too long 12,254; hole too long 38,820; no hole 981; page
   short 5,888; gave up 157; no change 17.
6. The smoke on the card (run `smoke3`: 12 steps, 24 lessons, 5.4 minutes, peak 8.06 GB). Before any lesson:
   tokens right 0.459 of 100 on the exam's lessons and 0.334 on the judge holes, 0 of 43 and 0 of 48 exact; the
   written levels' true codes read 98.44, all 48 true codes 99.16, a head that knows only the frequencies 1.97 and
   0.03. After 24 lessons: 1.91 and 0.65, still 0 exact.
7. Three faults the processor's tests could not see, each found by the card and each now with a test that walks
   the whole tiny road on the card: the walk's unit tables built on the processor while the holes sat on the card
   (14:13:28); the smoke's small pool applied only after the full one was built (14:13); the LoRA's weights left
   on the processor after injection (14:21).
8. The first run `b1` (launched 14:36:11 IST) was stopped by my hand at 14:50:40, after 170 steps at 3.35 s a step
   for four lessons: its two rows read 3.942 and 4.0283, both at level 40. A row's loss was one step's mean over
   four lessons at one level, so the end-of-run guard compared two noisy four-lesson numbers. A row's loss is now
   the mean of the steps since the row before, over every taught level (commit `bd7dc50`).
9. The first run that counts is `b2` (launched 14:54:05 IST): 52 minutes of lessons by the clock, a row every 50
   steps (the mean of 200 lessons at every level), an exam every 300 steps. If its loss does not fall the run says
   so and is no reading, but its final exam is kept.
10. Pace as measured in the smoke: 1.5 to 3.2 s a step for two lessons, rising with the taught level (a lesson at
    a higher level walks more levels). One exam costs about 100 s.

## 4. The readings, and what counts

1. A RIGHT ANSWER: more holes exact than the blind guess's, and at least one.
2. ABOVE THE BLIND GUESS: the answer's low bound of tokens right is above the blind guess's high
   bound.
3. THE SKETCH IS WRITTEN: every sketch level from 25 to 32 stands above its frequency floor.

A run is void if its training loss does not fall by 0.05 from the first row to the last, if a
judge lesson or page sits in the training pool, or if the dropped levels cost more than one point.

"Better", "above" and "behind" always name the blind guess or the writer of record.

## 5. Predictions, written before the run

- The blind guess on exam A: 1 to 4 tokens right. The ceiling: 95 to 99.3.
- After the lessons one card-hour gives (the pace is not measured; a guess of 4,000 to 8,000
  lessons): the answer 4 to 14 tokens right.
- P(right answer): 0 to 6 of 72. If a hole comes out exact it is an F2 hole first, the shortest.
- Codes right at levels 28 to 31: 5 to 25 of 100 (their floors are 0 to 1.7). At 32: 2 to 8.
- ABOVE THE BLIND GUESS fires: even chance. A RIGHT ANSWER fires: one in three.
- Confidence low. Nothing like it has been run on this project.

## 6. What is not claimed

One seed. One trunk. One budget. Seventy-two judge lessons, so the probability is read to one
part in 72. No disturbances. Nothing about a longer run.

## 7. What came

(to be written from the run's own files)
