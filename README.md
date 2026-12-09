# Chintak, the thinker

![License](https://img.shields.io/github/license/hr1juldey/Chintak)
![Python](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.15-EE4C2C?logo=pytorch&logoColor=white)
![Codebook v2](https://img.shields.io/badge/codebook_v2-training%20since%205%20Dec%202026-d97706)
[![Weights on the Hugging Face Hub](https://img.shields.io/badge/weights-riju279%2Fchintak-FFD21E?logo=huggingface)](https://huggingface.co/riju279/chintak)
![Last commit](https://img.shields.io/github/last-commit/hr1juldey/Chintak)

Chintak means "the thinker" (from the Sanskrit *cintaka*). It is a research project that builds a
code-editing model on next concept modeling. The model reads a file and a request, writes the
changed lines, and is graded by running the project's own tests. It is trained on one RTX 3060
with 12 GB of memory. Everything here is work in progress and every number is dated.

The idea is to separate understanding, compressing and writing. A frozen off-the-shelf code
model does the understanding. A codebook we train compresses each page of code into a pyramid
of discrete codes, coarse at the top and fine at the bottom. A writer we train produces the
codes of the new text, one level at a time, instead of one token at a time. A readout turns
those codes back into exact text.

![The five parts of the model and the judge](docs/img/pipeline.svg)

## What the model is made of

| Part | What it does | Input becomes output | Trained here? |
|---|---|---|---|
| Tokenizer | cuts text into tokens | characters become tokens (Qwen2.5-Coder's, 151,665 kinds) | no, fixed |
| Body | reads and understands | tokens become meaning vectors (Qwen2.5-Coder-1.5B, frozen) | no |
| Codebook encoder | compresses a page into codes | 1,024 tokens become 21,493 codes in 48 levels | yes, v2.0 released |
| Readout | spells codes back into text | 21,493 codes become the 1,024 tokens again, all at once | yes, v2.0 released |
| Writer | decides the codes of the new text | context becomes the codes of the new page, a level at a time | yes, first night done |
| Judge | grades the edit | the task's tests fail before the fix and must pass after | no |

The 21,493 codes of a page form a pyramid. Level 1 holds one code, the gist. Level 32 holds 1,024
codes, one per token. Each level of the ladder has about a quarter more codes than the one before
it, and each code is chosen from 4,096 possibilities. The ladder's codes per level, from the
training configuration, are 1, 1, 2, 2, 2, 3, 4, 5, 6, 7, 9, 12, 15, 18, 23, 29, 36, 45, 56, 70,
88, 109, 137, 171, 214, 268, 335, 419, 524, 655, 819, 1,024. Sixteen more full-page levels of
1,024 codes each were added on 6 December at step 152,740 after a settling test passed, so a page
is 21,493 codes in 48 levels.

## How one edit goes through the model

1. The file around the place to edit, and the request, are cut into pages of 1,024 tokens.
2. The body reads the pages and returns a meaning vector for every position.
3. The codebook encoder turns the pages of context into their code pyramids.
4. The writer reads the meaning vectors and the context pyramids and writes the pyramid of the
   new text in 32 passes. Each pass fills one level, and every code of that level comes out at
   the same time.
5. The readout turns the new pyramid into the tokens of the new text in one pass.
6. The new text is spliced into the file and the tests run. The verdict is pass or fail.

## Where it stands (9 December 2026)

| Part | State |
|---|---|
| Tokenizer | fixed. The Qwen2.5-Coder tokenizer was chosen over eight others by measurement: it uses 0.554 times as many tokens as GPT-2 on the same 4,000 Python files |
| Body | fixed and frozen. Qwen2.5-Coder-1.5B. It is not trained in this stage |
| Codebook v2 | last measured 7 December 2026, 23:35 IST, step 8,604: token exact 99.30 / 98.69 / 99.67 percent (Python, C, Rust), whole page exact 35.2 percent, 2.26 billion tokens seen in 57.97 train hours, 8,754 tokens per second wall clock. Stopped on the owner's word on 7 December at 23:34 IST and released as v2.0: the state dict, config, manifest and the held-out eval pages are on Hugging Face (riju279/chintak, folder codebook-v2), with sha256 in the card |
| Writer | first night done (9 December, 8.77 hours, 40,080 lessons, step 10,000): its level-32 codes 49.4 percent right, free decode 21.3 percent of tokens right. It stopped itself under rule RL-2, training loss down 0.672 while the taught band's gain did not rise; the next run follows recipe plan 10.4. Two standing decisions hold: it writes a page in parallel and never one token at a time, and its starting weights are borrowed from the body's top layers rather than random |
| Test and training environment | SWE-rebench V2 (arXiv 2602.23866), 32,079 containerised tasks in 20 languages with pre-built Docker images, chosen on 5 December 2026 |

## Results so far

| Measurement | Result | Conditions | Source |
|---|---|---|---|
| Codebook v1, whole window exact | 90.35% (best 90.55% at update 15,000) | 48-token windows, 9 levels, 60.6M parameters, 24,001 updates, 73.7M tokens seen, own validation split | `runs/codec/summary.json` |
| Codebook v1, token exact | 99.74% | same | same |
| Codebook v1, rebuilt text still parses | 96.0% | same, conditional on the parse check in the summary | same |
| Codebook v1 against its target | FAIL. The target was 95% of windows exact | same | same |
| Codebook v2, token accuracy on held-out pages | Python 78.5%, C 78.1%, Rust 88.2% (inflated, see the note below) | Python: 256 pages, step 37,059, 304M tokens seen, 07:48 IST. C and Rust: 256 pages each, step 44,416, 364M tokens seen, 09:28 IST | `results/codec_v2_snapshot_2026-12-05.json` |
| Codebook v2, whole page exact | Python 1.2% (3 of 256), C 5.9% (15 of 256), Rust 0.0% (0 of 256) | same | same |
| Codebook v2 speed | about 11,000 tokens per second | RTX 3060 12 GB, bf16, micro-batch 8, 32 micro-batches per update | `runs/codec_v2/status.json` |
| Codebook v2, token accuracy on held-out pages | Python 99.30%, C 98.69%, Rust 99.68% | step 8,604, 2.26 billion tokens seen, 57.97 train hours, 7 December 2026 23:35 IST | MLflow, chintak.codec-v2, run 311b4169 |
| Codebook v2, whole page exact | Python 24.61%, C 34.77%, Rust 46.09% (mean 35.16%) | same | same |
| Codebook v2, wall throughput | 8,754 tokens per second (9,462 in train) | same | same |
| Writer, first night over codebook v2 | its level-32 codes 49.4% right; free decode 21.3% of tokens right | 8.77 hours, 40,080 lessons, step 10,000, 9 December 2026 11:55 IST, stopped by rule RL-2 | MLflow, chintak.writer, run 9ffd1309 |
| Writer head v1 | 0 of 9 exam tasks solved, 20 of 100 texts written exactly | head over the 48-token codebook, before any reinforcement learning | `docs/research/NCM_SCALE_AND_LADDER.md` |

The v1 codebook missed its own target, which is why v2 exists. V1 used 48-token windows. Only a
fifth of Python functions fit in one, and the median function needs three. V2 uses 1,024-token
windows and 32 levels, the shape the NCM paper uses for long text. For comparison, the paper
trained its 1,024-token tokenizer on 61.7 billion token positions. This run had seen 0.43 billion
by 11:18 IST on 5 December.

The Rust number is inflated. Before it was taken, a fault in the resume logic (found and fixed on
5 December at 10:39 IST) had fed most of that Rust file to the model a second and a third time,
while Python and C had one pass each. The Rust pages were replaced at 11:14 IST with pages from a
Rust file that was never repeated, so Rust readings from the next evaluation on use other pages.
The Python held-out set was lost in a restart at 07:58 and is being collected again (230 pages so
far, from a new file), so its last full measurement is from 07:48 and later ones are on other
pages. The C set was rebuilt after an earlier restart, so the two C numbers in the table were
measured on different pages. All evaluations of the run up to 10:54 IST are in
`results/codec_v2_snapshot_2026-12-05.json`. Live numbers are in `runs/codec_v2/results.jsonl`
and on the local MLflow server. Numbers in this README are copied by hand and dated.

Since 11:00 IST on 5 December the three languages are fed as a mixture: every update trains on
Python, C and Rust together (50, 35, 15 by blocks served), and every update's loss is logged per
language. Before that the feeder took one whole file at a time, about three hours of one language.

## What we learned

The failure log is the most useful document in the repository. Each entry was written at the
time of the fix, with the root cause, the evidence and the general lesson. Three that changed
the design:

- The copier (F17). With teacher forcing, a head that copies the old text scores as well as a
  head that writes the new text. Exact match cannot tell them apart, so edits are graded by
  running tests.
- The blind trainer (F19). Data that is loaded is not data that reached the model. Every model
  input is now asserted before training starts.
- The impossible ruler (F20). An "N of N exact" metric on 200 codes is a product of 200
  probabilities. The floor has to be computed before a zero is believed.

The log runs from F1 to F35 in `docs/research/FAILURE_LOG.md`, and the day-by-day account is in
`docs/chronicle/`.

## Repository layout

```
src/                     model code: codec, nib head, writer tools, mining
scripts/                 operational tooling, including the codebook v2 pipeline
                         (codec_v2_data.py, codec_v2_train.py, codec_v2_ctl.sh)
tests/                   47 test files; the codebook v2 pipeline tests are the live ones
docs/
  design/                CODEBOOK_V2.md, TRAINING_PIPELINE_V2.md, EDIT_ENV_SWE_REBENCH_V2.md,
                         DATA_AND_STORAGE_PLAN.md, GYM_DESIGN.md, ARCHITECTURE_SURGERY.md
  research/              NCM_SCALE_AND_LADDER.md, NCM_DEEP_DIVE.md, FAILURE_LOG.md, lit/
  gates/                 GATES.md, RETENTION_GATE.md
  chronicle/             the engineer's log, one file per day or episode
  PLAIN_WORDS.md         every term in plain words
  img/                   diagrams
results/                 committed JSON results, the numeric source of truth
models/                  checkpoints (gitignored)
data/, runs/, cache/     datasets, run output, downloads (gitignored)
```

## Running it

```bash
git clone https://github.com/hr1juldey/Chintak.git
cd Chintak
uv sync                                                    # exact locked environment
uv run pytest -q tests/test_codec_v2_pipeline.py           # codebook v2 pipeline tests
```

The codebook v2 training pipeline needs the deduplicated Stack from the Hugging Face Hub (Python,
C and Rust) and a GPU with at least 12 GB. Its full description, with every command, is in
`docs/design/TRAINING_PIPELINE_V2.md`. The older tests cover earlier stages and need data and
checkpoints that are not in git.

## Rules this repo follows

1. `uv` only. The committed `uv.lock` is the reproducibility contract.
2. `results/*.json` and `results.jsonl` files are the numeric source of truth. A number that is
   not in them was not measured.
3. MLflow records every run: the git commit, all parameters, per-step metrics and the verdict.
4. Tests are the referee. Exact match is a training signal, never the grade.
5. Nothing is trained or benchmarked in reduced precision. Runs use bf16.
6. Training checkpoints every hour and on every stop, so a power cut costs at most an hour.
7. A non-trivial change is explained before it is made.

## Limitations

- Scale. The codebook had seen 0.43 billion tokens by 5 December, 11:18 IST. The reference result used about 140 times more.
- Whole-page exactness is still low: 1.2% for Python, 5.9% for C and 0.0% for Rust in the
  evaluations above. Token accuracy is high, so single tokens are right and long pages are not yet.
- No writer exists for codebook v2. The v1 head, on the smaller codebook, solved none of its nine
  exam tasks.
- One 12 GB GPU. Runs are sequential and take days.
- There is no continuous integration. Tests are run by hand before each commit.
- The numbers in this file go stale between edits. The results files do not.

## Reproducibility index

| Item | Where |
|---|---|
| Environment | `pyproject.toml`, `uv.lock` |
| Codebook v2 design | `docs/design/CODEBOOK_V2.md` |
| Codebook v2 pipeline | `docs/design/TRAINING_PIPELINE_V2.md` |
| Codebook v2 numbers | `results/codec_v2_snapshot_2026-12-05.json` (all evaluations of 5 December), live file `runs/codec_v2/results.jsonl`, MLflow experiment `chintak.codec-v2` |
| Codebook v1 numbers | `runs/codec/summary.json`, `results/g1a_codec.json` |
| Checkpoints | [riju279/chintak](https://huggingface.co/riju279/chintak) on the Hugging Face Hub |
| Study notes and literature | `docs/research/`, `docs/research/lit/` |
| Failure log and chronicle | `docs/research/FAILURE_LOG.md`, `docs/chronicle/` |

## License

MIT. The body model, Qwen2.5-Coder-1.5B, is not redistributed here and keeps its own license.
