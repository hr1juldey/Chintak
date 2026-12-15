# Chintak, the thinker

[![License](https://img.shields.io/github/license/hr1juldey/Chintak)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Codebook v2.0](https://img.shields.io/badge/codebook-2.0%20frozen-d97706)](docs/design/CODEBOOK_V2.md)
[![Weights on the Hugging Face Hub](https://img.shields.io/badge/weights-riju279%2Fchintak-FFD21E?logo=huggingface)](https://huggingface.co/riju279/chintak)
[![Last commit](https://img.shields.io/github/last-commit/hr1juldey/Chintak)](../../commits/main)

Chintak means "the thinker" (from the Sanskrit *cintaka*). It is a research project, on one RTX 3060 with
12 GB, that asks whether a small network can write code one *concept* at a time instead of one token at a
time. The design follows Next-Concept Modeling (arXiv 2610.14162): a frozen code model reads the page; a
codebook we trained compresses each page of code into a pyramid of discrete codes, coarse at the top and fine
at the bottom; a small generator we train, *the printer*, writes the codes of the new page, every level in one
pass; a readout turns codes back into exact text. The eventual product is an edit: a file and a request in,
the changed lines out, graded by the project's own tests. Every number in this file is dated.

![The five parts of the model and the judge](docs/img/pipeline.svg)

## What works, and what does not (15 December 2026)

**Works.**

| Part | Evidence | Date |
|---|---|---|
| The codebook, v2.0, frozen and reproduced on a second machine | 1,024 tokens become 21,493 codes in 48 levels; 99.30 / 98.69 / 99.67 percent of tokens rebuilt exactly (Python, C, Rust); a whole page exactly 35.2 percent of the time; 2.26 billion tokens seen in 57.97 hours | 7 Dec |
| The printer learns when the true codes below are shown | the lesson's loss fell from 6.15 to 2.75 nats a code over the week; a size sweep at equal teaching: 64 wide 6.15, 128 wide 4.50, 256 wide 2.98, 512 wide 2.14 | 13 Dec |
| The exam is honest | 48 unseen pages, every level walked on the printer's own codes, nothing handed; a "classroom" number that read 31 of 100 was the exam read twice and was withdrawn | 14 Dec |
| The judge | the paper's two measures on the spelled hole (ROUGE-L against the truth; perplexity under GPT-2 beside the true text's own) plus a calibrated language-model grade, a cent an exam: the true holes 10 of 10, a fresh printer 0 of 10 | 15 Dec |
| The laboratory | 261 tests green; 58 deliberately wrong copies of the code, all caught; a live gym with hot-reloadable settings; one training, one tracking line; a nurse and a watchdog that need no model; 22 chronicles; 40 entries in the failure log; 15 pull requests merged with the branch kept | 15 Dec |

**Does not work yet.**

| Part | Evidence | Date |
|---|---|---|
| The printer on its own codes | shown nothing, it sits near the floor of the common codes: 1.58 of 100 coarse codes right at the end of the week; the model's grade 0 of 10, not one spelled hole parses | 14 Dec |
| The week's wall | the lesson's loss fell 27 percent in 3,200 updates while the exam fell on eight forced floors, none up. The cause is named in the paper's own appendix: training on clean conditioning, inference on own codes | 14 Dec |
| The product | an edit graded by tests. The first head solved 0 of 9 exam tasks; no writer for the v2 codebook has solved one | 9 Dec |
| Whole-page exactness | 35 percent while single tokens are 99 percent right: the long page is where the codebook still loses | 7 Dec |

## The current experiment: the paper's recipe, whole, from zero

On 14 December the owner ordered the recipe itself, "data ours, recipe theirs", built as a pull request and
launched from zero. `configs/gym.paper_recipe.toml` carries the paper's numbers and nothing of ours on top: a
fresh 85,581,360-parameter printer, all 48 levels in one pass, conditioning corruption 0.9 at level 1 falling
to 0.1, the paper's optimizer and rate curve over 250,000 updates, 256 pages an update. On this card one
update takes about 196 seconds, so an exam every 50 updates lands every 2 hours 43 minutes.

The rule of reading was fixed before the first step: stations at 500, 2,500, 5,000 and every 10,000 updates;
learning means ROUGE-L up and perplexity down, the mean of three exams against the three before; no verdict
before 5,000 updates. At this pace the stations fall on about 16 December, 20 December and 27 December.

The first trained reading, at update 50 of an earlier attempt of the same run: ROUGE-L 1.3 to 9.4, the needle
0.45 to 0.91, the model's grade still 0 of 10. Direction right, size still tiny: fifty updates are two
hundredths of one percent of the budget.

Progress is read with one tool, never a new script:

```bash
uv run python scripts/codec_v2_progress.py --printer runs/printer/paper_recipe
```

## The story in six lines

The full account is in `docs/chronicle/`, one file per episode, written at the time.

1. **The copier and the door (28 Nov to 2 Dec).** A head trained with teacher forcing learned to copy the
   old text; five probes found that every rollout died at its first written code. The head was bound, the
   lying instrument retired. Chronicles 001 to 007.
2. **The judge and the harness (2 to 5 Dec).** Edits graded by running the fail-to-pass tests; a reference
   model through the exact harness before any number is read. Chronicles 008 to 011.
3. **The codebook (5 to 7 Dec).** 1,024-token pages, 48 levels, released as v2.0 and frozen. Chronicle 013.
4. **The sketch is the whole game (9 to 12 Dec).** A true sketch through level 32 reads 85 against the
   writer's own 21; a text draft is no sketch; the levels 1 to 27 had been handed to every model. Chronicles
   014 to 020.
5. **The printer and the week (13 to 14 Dec).** A generator built from nothing on the paper's design; nine
   hours flat under a forcing of the low levels; then the lesson learned faster while the exam fell. Chronicle 021.
6. **The paper's recipe (14 to 15 Dec).** From zero, judged by the paper's measures beside ours; a judge's
   window bug cost three attempts in one night and is repaired with the lesson written down. Chronicle 022.

## What the model is made of

| Part | What it does | Input becomes output | Trained here? |
|---|---|---|---|
| Tokenizer | cuts text into tokens | characters become tokens (Qwen2.5-Coder's) | no, fixed |
| Body | reads and understands | tokens become meaning vectors (Qwen2.5-Coder-1.5B, frozen) | no |
| Codebook encoder | compresses a page into codes | 1,024 tokens become 21,493 codes in 48 levels | yes, v2.0 released |
| Readout | spells codes back into text | 21,493 codes become the 1,024 tokens again | yes, v2.0 released |
| Printer | decides the codes of the new page | the codes around a hole become the codes inside it, every level in one pass | yes, the run of record |
| Judge | grades the spelled hole | ROUGE-L, perplexity, a language model's grade; eventually the project's tests | no |

The 21,493 codes of a page form a pyramid. Level 1 holds one code, the gist. Level 32 holds 1,024 codes, one
per token. Each level has about a quarter more codes than the one before it, and each code is chosen from
4,096 possibilities. Sixteen more full-page levels were added on 6 December after a settling test passed.

## What we learned

The failure log is the most useful document in the repository. Each entry was written at the time of the
fix, with the root cause, the evidence and the general lesson. Four that changed the design:

- The copier (F17). With teacher forcing, a head that copies the old text scores as well as a head that
  writes the new text. Exact match cannot tell them apart, so edits are graded by running tests.
- The impossible ruler (F20). An "N of N exact" metric on 200 codes is a product of 200 probabilities. The
  floor has to be computed before a zero is believed.
- The wall (chronicle 021). A lesson learned faster on clean conditioning leans harder on what the exam takes
  away. The lesson must meet the model's own codes, as the paper's corruption does.
- The sticky assert (chronicle 022). A card's assert poisons every call after it. Anything that only reads,
  a judge above all, lives on the processor; every index is checked before a model is asked.

## Repository layout

```
src/                     the codebook pipeline and the older writer
scripts/
  codec_v2_progress.py   THE progress tool: --printer for the printer's run, --levels for every level
  paper_launch.sh        the run of record's guard: launch, stop, nurse, resume from the checkpoint
  writer_exp/            the printer (printer.py, printer_train.py), the judge (printer_judge.py),
                         the grader (paper_grade.py), tracking (printer_track.py), the live gym
configs/                 gym.*.toml (the recipe of each run), metrics.toml (every number's meaning)
tests/                   107 files; mutation_check.py runs deliberately wrong copies, lane by lane
docs/
  design/                the codebook, the pipeline, the paper's recipe run, the tracking standard
  research/              the paper notes, FAILURE_LOG.md, lit/ (the paper itself)
  chronicle/             22 episodes, written at the time
  REGISTER.md            every question already answered, so none is repeated
  PLAIN_WORDS.md         every term in plain words
results/                 committed JSON results, the numeric source of truth
data/, runs/, cache/     datasets, run output, downloads (gitignored)
```

## Running it

```bash
git clone https://github.com/hr1juldey/Chintak.git
cd Chintak
uv sync                                                    # exact locked environment
uv run pytest -q tests/test_printer_judge.py tests/test_paper_grade.py tests/test_paper_recipe.py
uv run python scripts/codec_v2_progress.py --printer      # the run of record, in plain words
```

The printer suite (15 files, 261 tests) runs on the processor in about 22 minutes. The trainer needs the
frozen codebook (`runs/exports/codebook/v2.0`), the page cache and a 12 GB card; `scripts/paper_launch.sh`
launches it as a user service with a checkpoint every 55 minutes, so a power cut costs at most an hour.

## Rules this repo follows

1. `uv` only. The committed `uv.lock` is the reproducibility contract.
2. `results/*.json` and the `rows.jsonl` of a run are the numeric source of truth. A number that is not in
   them was not measured; a number that cannot be read is none, never a zero.
3. Tests are written first and seen red. Every change to the trainer lands with tests, and the wrong-copy
   lanes must catch a deliberately broken copy before a lane gives a verdict.
4. One training, one tracking line. A clean stop never closes a run; a resume reopens it.
5. The trainer never talks to the network. A grader that needs a model is a separate caller reading files.
6. Training checkpoints at most once an hour, so a cut costs an hour and the drive is not worn out.
7. The owner decides. A change to a run's recipe is a pull request, merged with the branch kept, and the
   reason is written before the result is known.
8. Progress is read with one tool. A new need is a new parameter of that tool, never a new script.

## Limitations

- Scale. One 12 GB card. The paper's whole budget of 250,000 updates is about 150 days here; its ablation
  length, 10,000 updates, about three weeks.
- The printer alone is near the floor. Everything it has learned so far it learned with the true codes below
  shown; whether the paper's corruption lets it stand on its own codes on code is the open question of the
  run of record, and no verdict is due before 5,000 updates.
- The product, an edit graded by tests, has not been reached by any writer on the v2 codebook.
- The judge's language model is GPT-2 small, the only outside model in the local cache; a code reference
  model would make the perplexity number more meaningful.
- The numbers in this file go stale between edits. The results files do not.

## Reproducibility index

| Item | Where |
|---|---|
| Environment | `pyproject.toml`, `uv.lock` |
| Codebook v2 design and numbers | `docs/design/CODEBOOK_V2.md`, `results/codec_v2_snapshot_2026-12-05.json`, MLflow experiment `chintak.codec-v2` |
| The paper's recipe run | `configs/gym.paper_recipe.toml`, `docs/design/PAPER_RECIPE_RUN_2026-12-14.md`, `docs/chronicle/022-the-paper-s-recipe-whole-from-zero.md`, MLflow experiment `chintak.printer` |
| The week's run and its wall | `docs/chronicle/021-nine-hours-flat-and-the-road-called-b.md` |
| Tracking standard | `docs/design/MLFLOW_ONE_TRAINING_2026-12-14.md`, `scripts/writer_exp/printer_track.py` |
| Checkpoints | [riju279/chintak](https://huggingface.co/riju279/chintak) on the Hugging Face Hub; one live checkpoint per run, the latest version only |
| Study notes and literature | `docs/research/`, `docs/research/lit/` (the paper as `ncm_2610.14162v1.txt`) |
| Failure log, register, chronicle | `docs/research/FAILURE_LOG.md`, `docs/REGISTER.md`, `docs/chronicle/` |

## Citation

The method follows *Next-Concept Modeling* (arXiv 2610.14162). The codebook, the printer, the judge and the
chronicles are this repository's own work; a technical report on the run of record is planned for January 2027.

## License

MIT. The body model, Qwen2.5-Coder-1.5B, is not redistributed here and keeps its own license.
