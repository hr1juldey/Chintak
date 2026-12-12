# CHECKPOINT: 12 Dec 2026, 18:25 IST, written before the context is cleaned

## The owner's word this turn (verbatim)

"Cannot spend two or three more days to find out if the thing works or not. You said that if the
course code is handed out, it can figure out the rest. But what if we actually force the predictor
to predict course to find everything by propagating or some way and then hand it out the whole
thing? So that is what I have to figure out. I am not saying don't plan or don't give it two or
three days, but only give it two or three days on the ideas that are already known that it will
work and give it two to three hours on part of an idea that is not known to work or not and figure
those things out. I know within 2-3 hours the gradients another things are always noisy. The graphs
will be always telling something weird. So we have to design those throwaway experiments properly
on the only the parts that are not known, not the parts where things are known. Okay, so you
actually separate out what is known to work. You already did that. What is still not known to
work? The course codes prediction is not known to work or doesn't work. Why it doesn't work? Do
we need another system to force it to work? Do we need our new predictor plus old body of the quen
work together to go like this? I know it will be a more inefficient system, but do we need that
kind of architecture or what is needed? That is what we have to find in this turn. Don't take
action. Wait for taking action and you have 17% context. Make a checkpoint and dump that context
and search"

Read as three standing rules:
1. Days of card only for a road already known to work. Each unknown gets two to three hours.
2. A short test is built so that a noisy curve cannot be read as an answer: the reading is a gap
   between two things measured the same way, or needs no training at all.
3. Nothing runs until the owner says so.

## State at the checkpoint

- Card idle. Nothing running, nothing queued, no subagent.
- Repo `main` pushed. The ledger for the decision: `docs/design/LEDGER_2026-12-12.md`.
- The skill tree is installed; its record: `~/.hermes/skill-tree-2026-12-12/STATUS.md`.
- The owner rejected "two or three days to find out if it works". The scale test of section 7 of
  the ledger is NOT approved.
- Open question of this turn: why the coarse codes are not predicted, and what system could
  force them. Findings below.

## Findings of the search (18:50 IST; nothing run, nothing built)

### A. What is known to work. Never tested again.
1. Codebook v2.0: 99 of 100 tokens exact.
2. The reader: true codes in, exact text out.
3. True codes through level 32: 85.43 of 100 tokens.
4. The writer's own fine levels (33 to 40) on a true sketch cost 3.71 points. Its finishing is fine.
So the unknown is exactly one thing: the sketch, levels 1 to 32, and inside it mostly 28 to 32.

### B. Facts that bear on why the sketch is not predicted
1. OUR WALK COMMITS HARD. `scripts/writer_exp/e2e.py:162`: `own = scores.argmax(-1)`. The paper's
   released code does the opposite by default: the next level receives the probability-weighted
   codebook vector, and a hard code is taken only for output (`ncm_verified_read.md`, section 2).
   With it their README beats their paper: XSum 29.57 against 28.0, WMT14 25.27 against 22.6,
   Sudoku hard 90.05 against 86.1. Never tried here.
2. Level 32 is one code for each of the 1,024 places, 4,096 choices: the "idea" of every token.
   The writer names 51 of 100 right there; the small nets 48 to 57. Levels 28 to 31: 10 to 30.
   So half the places carry a wrong idea before any fine level is written.
3. Free writing writes each level on the model's own wrong codes. Every one-step test used the
   true ones. The difference between the two, the piling up of wrong choices, was never read alone.
4. Size of teaching: the paper's smallest recipe saw 320 times more examples than our largest.
   Our nets do not even hold their own training pages (held-out within 0.01 to 0.03 nats) and
   were still rising when they stopped.
5. The 1.5B body added nothing measurable over a 3.5M net when both got the same handed codes
   (not at equal teaching; the small nets saw Python pages only).
6. Judges tried on draws: the model's own confidence, agreement between draws. Nothing: 11 of 12
   readings under the first answer. No outside judge was ever tried. The tests were never set up.
7. Nine of ten wrong tokens are names (`docs/research/CEILING_AND_LEVERS.md`, line 17).
8. Our ruler is "tokens equal to one true text". Whether a VALID other filling also scores low
   was never measured. The papers say a hole is not fixed by its context: a code that was made
   with information the writer cannot see cannot be predicted from what it sees (AliTok,
   arXiv 2506.05289, snippet read only).

### C. The possible causes, each with its own short test
The reading of every test is a gap between two things measured the same way on the same 48 judge
holes. The spread there is known from earlier runs (about 1.3 to 1.9 points either way at level
32). Only a gap of several points counts. No curve is read.

T1. Early hard commitment. NO TRAINING, about 20 minutes. The writer of record walks the 48 holes
    twice: hard at every level (known: 21.19) against the paper's soft blend, hard only at the
    last written level. Reads: free writing of soft minus hard.
T2. Is the ruler blind? NO TRAINING, about 30 minutes. Valid other fillings of the same holes
    (the plain body's drafts that parse as code; the true text with its names changed) are scored
    two ways: tokens against the true text, and their level 32 codes against the teacher's.
    Reads: where valid fillings sit. Near the writer: the ruler cannot see a right answer, and
    the unknown must be read as "valid code" from then on. Near the truth: the writer is far.
T3. Where the loss sits. NO TRAINING, about 20 minutes. Hand the true levels 1 to 31 and let the
    model write only 32; then 1 to 27 and it writes 28 to 32; then 1 to 24. Reads: which levels
    carry the drop from 85 to 21.
T4. Does the body's knowledge help name codes? TRAINING, about 2.5 hours, one arm. The small net
    of r2, the same 2,000 steps, also fed the frozen body's hidden states of the page (no LoRA).
    Control: r2's own numbers (level 32 57.31, free writing 26.69). Reads: the gap to r2.
    Decides the architecture question: predictor plus body together, or predictor alone.
T5. Short of pages, or broken? TRAINING, about 2 hours. The same net taught on 600, 1,200 and
    2,400 pages at equal steps. Reads: held-out level 32 against pages taught, three points.
    A rising line: more pages will pay. Flat at the floor: the shape is broken.

Order: T1, T2, T3 first (one hour, no training). They choose the training test:
T1 jumps several points, the road is soft propagation, then T4 with it.
T2 says the ruler is blind, the ruler is changed first, then T4 read the new way.
Neither, then T5.

### D. What could force the coarse codes (architectures), and their standing
1. Soft propagation, plus the body's hidden states as the predictor's input: a small fresh net
   with the paper's tied head, no LoRA on the body. Halves tested by T1 and T4. UNTRIED.
2. Many sketches and an outside judge that keeps one. Every inside judge failed. The only judge
   that knows is the tests (5 to 60 seconds a sample). Not possible in a short test here: the
   task set is not on this machine.
3. A codebook made to be predictable (AliTok's encoder rule; predictive quantization). Heavy,
   and it touches the part that works. Not now.
4. Names through the body's output layer after the readout (`CEILING_AND_LEVERS.md`). Helps only
   once the sketch is right: 15 wrong tokens are left on a true sketch. Not the unknown.

### F. The owner's question at 19:05: "Why do you need a tokenizer at this point of time? You already have Quenz tokenizer?"
1. For reading code, we do not need it. Qwen's tokenizer and the body already read code.
2. The codebook has one job: speed. A whole page in about a second on the 3060, against 33
   seconds token by token (published rate for this size of model, not measured by us).
3. That speed is bought with the unknown: a model has to write the codes.
4. The speed reason is weaker than it looked on 5 Dec. A real edit is small: median 49 tokens,
   nine of ten under 171 (`END_PRODUCT_PATH.md`, section 3). Token by token at 31.1 tokens a
   second that is 1.6 s and 5.5 s. One edit in 16 is page-sized.
5. ROAD B WAS ALREADY RUN. The owner said so at 19:20 and the record agrees:
   a. 3 Dec: a plain text model on 49 real mined tasks, with the verifier. 0 of 49 passed under
      both protocols, and only 6 of 100 outputs even parsed as code (the fair LM reference,
      memory of 3 Dec, 15:20). So "does it parse" was used as a ruler that day.
   b. 4 Dec: the plain baseline for comparison (F35). Four defects at its first launch. Its
      result is not in the failure log.
   c. 8 Dec: the text path, taught. One token in five. Ruled outside the system.
   d. 9 to 11 Dec: the plain body alone on the judge's holes, 13.13 of 100; best of 25, 26.45.
   So Road B is not a new road. The agent's suggestion of it on 12 Dec at 19:10 was a repeat.
6. Soft decisions are not new here either. They were in the plan from the first week for the old
   four-level head (`NCM_HEAD_PLACEMENT.md`, `NCM_ATTRIBUTION_PROTOCOL.md`). Whether they were
   ever read on their own was not found. The current walk takes the hard code (`e2e.py:162`).

### E. Sources of this section
`scripts/writer_exp/e2e.py` line 162; `docs/research/lit/ncm_verified_read.md` section 2;
`docs/research/PREDICTOR_LADDER_RESULTS_2026-12-12.md` sections 3, 4, 9;
`docs/design/ONE_PAGE_FOR_THE_ROAD_2026-12-11.md` items 1 to 7, 28 to 35;
`docs/research/CEILING_AND_LEVERS.md` lines 17 and 55; web snippets: arXiv 2506.05289 (AliTok),
"Towards Sequence Modeling Alignment between Tokenizer and Autoregressive Model".
