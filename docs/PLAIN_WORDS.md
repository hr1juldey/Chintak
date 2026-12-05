# Chintak in plain words: read this when context is lost

One ask, "show me the plain words doc", brings this back. Last updated Saturday 5 December 2026,
09:55 IST, while codebook v2 trains.

## The goal

Teach an AI to edit code the way a developer does: read the task, change a few lines, keep
everything else. The project's own tests decide whether the edit was right. Nothing else grades it.

## The parts

Think of a page of code with 1,024 tokens on it.

| Part | In plain words | What goes in, what comes out | Do we train it? |
|---|---|---|---|
| Tokenizer | the alphabet | characters in, tokens out (Qwen's, 151,665 kinds) | no, fixed |
| Body | the reader who understands the page | tokens in, a meaning vector per position out (Qwen2.5-Coder-1.5B, frozen) | no |
| Codebook encoder | the dictionary of ideas | 1,024 tokens in, 5,109 idea numbers out | yes, training now |
| Readout | the one who reads the dictionary out loud | 5,109 idea numbers in, the 1,024 tokens out, all at once | yes, training now |
| Writer | the author who decides the ideas of the new page | context in, the 5,109 idea numbers of the new text out, a level at a time | yes, not started |
| Judge | the examiner | the edit in, pass or fail out, from the task's tests | no |

"Codebook" in everyday talk means the encoder and the readout together. They are trained together.

## Two things called a tokenizer (this caused the confusion on 5 December)

- The text tokenizer is the alphabet. Qwen's. It never changes.
- The codebook is the dictionary of ideas. It is learned.
- The body reads the alphabet. The writer writes in dictionary entries. The readout turns
  dictionary entries back into alphabet. Nobody writes the new text token by token.

## What an idea number is

The 5,109 numbers of a page form a pyramid of 32 levels. Level 1 is one number: the gist. Level 32
is 1,024 numbers: one per token, the fine detail. Each number is one of 4,096 choices. The codes
per level are 1, 1, 2, 2, 2, 3, 4, 5, 6, 7, 9, 12, 15, 18, 23, 29, 36, 45, 56, 70, 88, 109, 137,
171, 214, 268, 335, 419, 524, 655, 819, 1,024. "Next concept modeling" means the model predicts
the ideas of the next page, coarse first and fine last, instead of predicting the next token.

## How one edit goes through, in six steps

1. The file around the edit and the request are cut into pages of 1,024 tokens.
2. The body reads the pages.
3. The codebook encoder turns the context pages into their pyramids.
4. The writer writes the pyramid of the new text in 32 passes, one level per pass, every number of
   a level at the same time.
5. The readout turns the new pyramid into tokens, all at once.
6. The text is spliced into the file and the tests run.

## Old names you will meet in notes before 4 December

| Old word | What it meant | Today's word |
|---|---|---|
| the writer | the frozen Qwen writing one token at a time with its own head; we used it as the teacher | the body |
| the nib, the nib head, the edit head (64M, later 153M) | the trained part that writes the new codes, built for the small codebook | the writer |
| the codec, the stenographer (60M) | codebook version 1: 48-token pages, 9 levels, 200 numbers per page | codebook v1 |
| the gym | the referee plus the tasks | the judge, and SWE-rebench V2 for the tasks |
| window | the chunk of code the codebook compresses (48 tokens in v1) | page (1,024 tokens in v2) |
| shorthand, concept codes | the numbers the codebook makes | codes, idea numbers |
| decoder | codes back to tokens | the readout |
| leg | one training session | run |

Words that did not change: a step is one micro-batch of 8 pages. An update is 32 micro-batches,
one weight change, about 24 seconds. MLflow gets a point every 2 updates. A level is one row of
the pyramid. Held-out pages are pages the training never saw; they are the ruler.

## Numbers, dated

| What | Number | When and how |
|---|---|---|
| Codebook v1 | 90.35% of 48-token windows exact, 99.74% of tokens | 73.7M tokens seen. Its target was 95% of windows. It missed. That is why v2 exists |
| Codebook v2, Python pages | 78.5% of tokens right, 3 of 256 pages exact | 07:48 on 5 December, 304M tokens seen |
| Codebook v2, C pages | 78.1% of tokens right, 15 of 256 pages exact | 09:28 on 5 December, 364M tokens seen |
| Codebook v2, Rust pages | 88.2% of tokens right, 0 of 256 pages exact. Inflated, see the note | same time |
| Codebook v2 speed | about 11,000 tokens per second | one RTX 3060, bf16 |
| Reference budget | 61.7 billion token positions | the paper's 1,024-token tokenizer. Ours had seen 0.43 billion by 11:18 on 5 December |
| Writer v1 (on the small codebook) | 0 of 9 exam tasks solved, 20 of 100 texts exact | before any reinforcement learning |
| Survival test (history, 28 November) | round trip through v1 with a safety net 100%, without 85%, body alone 16% | on episodes with a working answer key |

The Rust reading is inflated. A fault in the resume logic, found and fixed on 5 December at 10:39,
had fed most of that Rust file to the model two and three times before the reading was taken. The
Rust pages were replaced at 11:14 with pages from a Rust file that was never repeated, so later
Rust readings are on other pages. The Python held-out set was lost in the 07:58 restart and is
being collected again (230 pages so far). The C set was rebuilt after an earlier restart, so the
two C readings are on different pages.
Since 11:00 on 5 December the three languages are fed together, every update on all three.

## Where it stands and what comes next, in order

1. Codebook v2 trains until it saturates. It started at 00:00 on 5 December. The first checkpoint
   to measure is planned for Monday 7 December, 09:00.
2. Freeze the codebook and the readout. Their half of the ruler: held-out pages come back exact.
3. Take the reference fixes of SWE-rebench tasks and the teacher's verified fixes, push each
   through the codebook, and store the correct pyramids. That is the writer's answer key.
4. Build the writer from borrowed body layers and train it on those pairs.
5. Reinforce it with the judge: the task's tests pass and the other tests stay green.
6. The model's half of the ruler: fix rate on held-out SWE-rebench tasks in Python, C and Rust.

Open design questions, to be settled by measurement after the codebook: level by level or
whole-pyramid denoising; how the body's 1,536-wide vectors meet the codebook's 384-wide codes in
the writer; how the writer finds the page to edit when a task is a whole repository and an issue.

## Decisions that are fixed (the owner's)

- The writer writes a page in parallel, never one token at a time. Its starting weights are
  borrowed from the body's top layers, not random.
- One text tokenizer everywhere: Qwen2.5-Coder. Chosen over eight others by measurement.
- The body stays frozen in this stage.
- Tests are the grade. Exact match is a training signal only.
- SWE-rebench V2 is the test and training environment (5 December): 32,079 containerised tasks,
  20 languages, one Docker image per task.
- Data scaling must never again depend on our own mining. Our mined episodes are a supplement.
- One checkpoint every hour, and one on every stop.
- Every number comes from a results file. Every run is in MLflow.

## Rules of the house

`uv` for everything. Explain a change before making it. Bad news first. No reduced precision in
training or benchmarking. Nothing is claimed that was not measured. The collaboration rule for
the other box: research and hand-off first, real tasks are split only after that, and nothing is
delegated without the owner knowing.

## Where things are

| What | Where |
|---|---|
| The repository | github.com/hr1juldey/Chintak, branches `main` and `nib-night`, always the same commit |
| The README with the dated numbers | `README.md`, and `results/codec_v2_snapshot_2026-12-05.json` |
| Codebook v2 design and pipeline | `docs/design/CODEBOOK_V2.md`, `docs/design/TRAINING_PIPELINE_V2.md` |
| The environment decision | `docs/design/EDIT_ENV_SWE_REBENCH_V2.md` |
| The study that led to v2 | `docs/research/NCM_SCALE_AND_LADDER.md` |
| The mistake diary, F1 to F35 | `docs/research/FAILURE_LOG.md`, and `docs/chronicle/` |
| The live run | `runs/codec_v2/` (`train.log`, `results.jsonl`, `status.json`), control with `scripts/codec_v2_ctl.sh status, stop, resume, log` |
| Dashboards, this machine | MLflow on port 5020, the live page on port 8768 |
| Checkpoints | huggingface.co/riju279/chintak |
| The two trackers | `progress.md` and `issues.md`, the owner's copies, mirrored to the other box |

## The lessons that changed the design

- The copier (F17). A head that copies the old text scores as well as one that writes the new
  text under teacher forcing. Exact match cannot tell them apart. So tests grade.
- The blind trainer (F19). Data that is loaded is not data that reached the model. Every model
  input is asserted before training starts.
- The impossible ruler (F20). An "N of N exact" score on 200 codes is a product of 200
  probabilities. Compute the floor before believing a zero.
- The moving ruler (5 December). The held-out set was rebuilt on every restart, so hourly numbers
  were not comparable. It is now saved after every addition and loaded on start.
- The reserved language (5 December). A language whose every file sat in the reserve could not be
  streamed, and the trainer retried for almost four hours. A fully reserved language now streams anyway.
