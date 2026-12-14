# The paper's recipe, whole: the run of record

Night of 14 December 2026. The owner's words, verbatim:

> "Build a pull request where we follow the paper fully and see what happens. Currently, whatever is running is
> running partially or fully because if we are not following the paper's recipe, we have to follow it as PR the
> paper says, not in a different way. Data is ours, recipe is theirs, that is the thing. I know it will take huge
> amount of time, but currently we are going nowhere. At least we will go somewhere."
>
> "And this will run cleanly after the checkpoint because we have tried to train but nothing happened. So this has
> to run in a clean way, proper way from start."
>
> "to make it to make it properly you build it in a PR branch and commit it after testing and everything and launch
> ab initio properly"

The week's run (`runs/printer/week_b_then_a`, chronicle 021) was stopped by his word at 22:42 and is not resumed.
Its last reading, nothing handed: levels 1 to 8 about 3 codes in 10 right, 9 to 18 about 1 to 2 in 10, 19 to 36 at
the blind floor, 37 to 48 equal to the most-common-code guesser, the hole spelled at 4 tokens in 100.

## 1. The question

A printer of the paper's size, on our codebook and our pages, taught exactly as the paper teaches: does its own
spelling of an unseen hole become good, by the paper's own judge? The week could not answer this, because it ran
the paper's trainer with the paper's recipe set aside (levels frozen, conditioning clean, the rate doubled, an
alarm ladder on top). This run removes every one of those. Nothing else is tested in it.

## 2. The recipe, line by line

The paper: Next-Concept Modeling, arXiv 2610.14162v1 (`docs/research/lit/ncm_2610.14162v1.txt`). Its OpenWebText
column is the one matched, the paper's setting closest to ours (1,024 tokens a sequence).

| Element | The paper (table, line) | This run | Where |
|---|---|---|---|
| Levels trained | all, "on all levels in one forward pass" (3.4, line 595) | all 48, one pass | `top_level = 48` |
| Loss weights | α = 0, every code position equal (3.4 eq. 10; the main runs, line 1349) | α = 0 | `alpha = 0.0` |
| Conditioning corruption | a fraction of the conditioning codes replaced by other codes of the same level, labels clean, "a linearly decreasing corruption rate across levels", the recipe at a mean rate of 0.50 (3.4; F.3) | 0.9 at level 1 falling to 0.1 at level 48, a mean of 0.50 | `corruption.hi/lo`; `PR.corrupt_codes` |
| Parameters | 94.65M: 12 blocks, width 768, heads 12 (Table 6) | 85,581,360: 12 blocks, width 768, heads 12 (the head is tied to our codebook's tables) | `--layers 12 --width 768 --heads 12` |
| RoPE base | 1e5 (Table 6) | 1e5 | `predictor.ROPE_BASE` |
| Dropout | 0.1 (Table 6) | 0.1 | `--dropout 0.1` |
| Peak rate, floor | 3e-4, floor 3e-5 (Table 6) | 3e-4, a cosine fall to a tenth = 3e-5 | `--lr 3e-4 --steps 250000`, `t1_think.lr_at` |
| Warm-up | 500 updates (Table 6, OWT) | 500 | `--warmup 500` |
| Optimizer | AdamW β (0.9, 0.95), weight decay 0.1, clip 1 (Table 6) | the same | `printer_train.py` line 989 |
| Updates | 250,000 (Table 6) | 250,000 | `--steps 250000`; the phase's budget |
| Global batch | 256 sequences of 1,024 tokens (Table 6) | 256 pages of 1,024 tokens an update, eight on the card at a time, gradients added | `--pages 256 --micro 0` |
| Precision, compile | BF16 mixed precision, torch.compile (Appendix C, line 1380) | the same | `--compile on`, autocast on the card |
| Seed | 42 | 42 | `--seed 42` |
| Rate's hand | none | none: `lr_scale = 1.0` | `[optim]` |
| Alarms, phases, gates | none in the paper | none: one phase that ends by its budget | `[[phases]]` |

Each line was read in the paper's text the night this was written; none is from memory.

## 3. What is ours

The data: 6,000 pages of code of 1,024 tokens from `data/stack_v2` with the codebook's codes, and 48 judge pages
held out. The task: a hole cut out of a page (`hole_sizes = [64, 128, 256, 512]`, one lesson in four the judge's own
hole of 384 to 640), the codes of the hole written, every level conditioning on the true codes below it. The
codebook: release v2.0, 48 levels, frozen. The exam: the printer walks all 48 levels on the judge pages' holes with
nothing handed, its own codes feeding the next level, soft, temperature 1. The paper's tasks are unconditional
generation, summarization and translation on text corpora; ours is conditional infilling on code. This is the one
place where "data is ours" changes the shape of the lesson.

## 4. The judge

Both on the hole the reader spells from the printer's own codes, once for the whole exam, a mean over holes:

1. **ROUGE-L against the true hole, on tokens** (`hole_rouge_l_percent`): the paper's measure for its conditional
   tasks (section 4.3). A hole can be spelled rightly in more ways than one, so this moves where exact agreement
   cannot. By hand, tested equal to the `rouge_score` library on words.
2. **The perplexity of the spelled hole's text under a language model that is not ours** (`hole_text_ppl`): the
   paper's Gen. PPL (section 4.2, Appendix E.1), its measure of generation quality. The paper's reference is
   GPT-2-large; this run reads under GPT-2, small, the only model in the local cache that is not ours and fits
   the card. A code reference model (SantaCoder, 2.2 GB) would need a download: the owner's word.

The week's needle (`sketch_codes_right_percent`, codes equal to the codebook's on levels 1 to 32) stays on the row
as a side reading. It is this project's own invention and no paper claims it.

The judge can never stop the training. Its language model is loaded from the cache only; a cache without it, a card
without room or a text it cannot read is said, and after three such failures the perplexity reads None for the rest
of the run while ROUGE-L goes on. A missing number is None, never zero.

## 5. The rule of reading, fixed before the first step

An exam every 50 updates. Stations: 500 (the end of the warm-up), 2,500, 5,000, 10,000 (where the paper reads its
corruption ablation), then every 10,000.

At each station, the mean of its three exams against the mean of the three before the station:

- **learning**: ROUGE-L up, and the perplexity down.
- **the week's wall again**: the lesson's loss down and ROUGE-L flat or down, at two stations in a row.
- **nothing yet**: both flat, before 5,000 updates. No verdict before 5,000.

The floors of the levels (the tool's `--levels`) are a side reading. No alarm, no ladder, no stop by a number: the
run goes to its budget unless the trainer stops itself or the owner says stop. Nothing in the config is touched
while it runs. One lever at a time; this run is the baseline for the next experiment, the paper's own future work
("Corruption based on the model's actual errors may better match inference conditions; we leave this to future
work"), which is the own-codes lesson, as a second run against this one.

## 6. Time

From the card smoke of 22:58 to 23:08, real size, from zero, two updates of 256 pages with three exams and the
judge on the card: 410 seconds a window of two updates, 1.25 pages a second with the compile inside; 8 pages fit
on the card at once at 48 levels, so an update is 32 micro-batches; the peak 10,191 MiB of 12,288, at the exam.
The lesson's loss of a fresh model under this recipe is 4.15 nats a code (every code weighed alike, so the fine
levels, the many, dominate). Before the first step the needle 0.452, ROUGE-L 1.29 of 100, the spelled text's
perplexity 2.38 under GPT-2; after two updates ROUGE-L 1.76, perplexity 6.42.

The steady seconds an update takes are not in the smoke (the compile hides them); the run's first windows will
say. By the smoke's upper bound (205 seconds an update) and a lower one (the compile taking most of the window,
about 60 seconds an update): the station of 500 updates in 8 to 28 hours, 2,500 in 1.7 to 6 days, 5,000 in 3.5 to
12 days, 10,000 in 7 to 24 days. ESTIMATES, by arithmetic on the smoke; the one tool reads the truth from the
trainer's own lines after the first window. The paper's whole budget of 250,000 updates of 256 pages (64 million
pages) is about 150 days at even 5 pages a second: this card will not reach it. The stations are the honest
horizon, and the first is tomorrow.

## 7. What would count as "something"

Not the product. Two things can come out of this run, and both are honest only if the rule above is kept:

1. A replication, at the paper's own size and on code, of its claim that conditioning corruption is what lets a
   small printer stand on its own codes: the week's exam, run without it, fell as the lesson was learned faster.
2. A baseline with the paper's judge, against which the paper's future work (the own-codes lesson) can be measured
   in a second run on the same data, the same seed, the same budget.

## 8. The model's grade (added 15 December 2026, 00:20)

The owner, asked what the grading would cost: "Okay do it. Do it like that." The shape he ruled on:

1. The judge must be outside the pipeline: the reader that spells the hole is built on Qwen2.5-Coder-1.5B, and a
   model always finds its own words likely. So GLM-5.3-Flash, a bare call to the general API, paid per token.
2. A SEPARATE caller beside the run (`scripts/writer_exp/paper_grade.py`). The trainer never talks to the network,
   its law; the exam now keeps what it spelled (`exams/step_*.pt`: the spelled hole, the true hole, the page), and
   the grader reads those files at the exam's cadence. Never a Hermes agent: an agent's scaffold is ten to twenty
   times the tokens of the bare prompt.
3. The calls are rare because the paper's batch is big: an exam every 50 updates of 256 pages, hours apart. Measured
   from the judge pages: a hole is 256 tokens, about 980 characters; the page around it about 2,900; a question about
   1,650 tokens in and 80 out; an exam of 48 holes about 79,000 in and 4,000 out, about a cent and a half at list
   price. Ten to forty cents a day; under three dollars to the 10,000-update station.
4. The curfew: no calls from 12:00 to 18:00 IST on ordinary days, when the API is billed three to five times; the
   queue waits and is graded after. A spend cap an invocation (0.50 dollars from the cron). The key is read from
   the environment or `~/.hermes/.env` and never printed.
5. What the model sees that ROUGE-L cannot: whether the spelling parses as code, whether it fits the page's names,
   indentation and purpose, and a score from 0 to 10. The calibration grades the TRUTH as if spelled: the paper's
   Data row for this judge too. A deterministic parse floor (tree-sitter) is not built; its saving is a cent an exam.
6. The reading: `codec_v2_progress.py --printer` prints "the model's grade" from `grades.jsonl`; a hole nobody could
   read is not a zero in the mean; the step stays in the queue when the cap stops it. Wrong copies m49 to m57.
