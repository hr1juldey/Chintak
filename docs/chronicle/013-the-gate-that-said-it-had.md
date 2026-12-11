# 013 — the gate that said it had

## 2026-12-07, 10:23 – 2026-12-08, 19:04 IST

The day was spent preparing, on the owner's word, what needs neither the
dictionary nor the GPU. Monday night the codebook stopped at step 275,359,
shipped to the Hugging Face Hub and was reproduced on a second machine to
the fourth decimal. Then the ladder fell in order: the repair loop's gate
failed on the page; the writer trained 5 h 44 and did not learn to write,
while its evaluation printed gate True, because the gate compared whole
pages and could not fail. Tuesday went to measuring what should have come
first: the raw, unchanged body fills the same holes about twenty times
better, at zero cost, against about 6 h 48 of GPU spent on the writer.
The kill criterion was met and the writer of this form is retired as the
product's write path. The lesson arrived twice: build the gate able to
fail, and measure the baseline before the build.

| | at 10:23 on Monday | at 19:04 on Tuesday |
|---|---|---|
| the dictionary | training, segment begun 12-06 16:28 | v2.0 frozen at step 275,359, on the Hub, reproduced off-machine |
| the repair loop | premise "fixes 9 of 10", from v1's 48-token windows | dead on the page: fix 0.126 / 0.042 / 0.123, net negative under every doubt rule |
| the writer (stage 5) | planned at 13 hours for 10,000 steps | ran 700 steps in 5 h 44; about 85 hours at that pace |
| its gate | compares whole pages, so it cannot fail | printed True for a writer at zero; now reads the authored span |
| what fills a hole | the stock test, named 3 December, never run | first run 8 December: 15.78 percent of hole tokens on 96 pages, 19.90 on all 768 |
| the write path | the writer, by default | retired by its kill criterion; the ruling waits with the owner |

## The order of the day

- **11:41, Monday.** The proposal's unit becomes the 1,024-token page; the
  49-token median belonged to the v1 model's notes (`206b5cd`). The page
  becomes a deck, one question a screen (`f6326c9`, `73bb88d`). The 46
  sheets of the read-everything pass move into the repo from a folder
  that prunes after a day idle (`55c265a`).
- **18:23.** Prepared without the dictionary or the GPU: the writer
  trainer and its free decoder, 10 tests, 3 mutations caught (`2067137`);
  stages 8 to 10 operational and the latency sheet, 2.5 to 3.5 s an edit
  on the 3060, the 16 full levels carrying 76 percent of the loop
  (`4b1e3ee`); the plan head (`b325f08`).
- **19:06.** The plan's two span pointers shared one query, so their
  logits were the same function. Fixed on the owner's word: the end's
  query is the body's state at the start (`0054fe9`).
- **23:04.** The Hub ship and the cooldown stand ready; COOL means 600 s
  inactive and 50 C or less (`9e793b4`).
- **23:34.** The stop, on the owner's word of 23:10: step 275,359, update
  8,604, 2,255,740,928 tokens, 58.0 train hours. The last exam reads
  99.30 / 98.69 / 99.67 tokens right; the registered Tuesday-night guess
  scored 1 of 3 inside (`c51e14e`).
- **00:31, Tuesday.** Stage 2 passes to the fourth decimal; the release
  lands on the Hub at 00:53, weights.pt 1,226,052,343 bytes, read-back
  five OK, zero mismatches. Stage 3's gate fails: the body proposes the
  right token at only 12.6 / 4.2 / 12.3 percent of the wrong positions
  (`0a46ed6`).
- **00:31 to 06:14.** The writer's night, 700 steps of 8 pages under unit
  w5-body-writer. Three GPU faults first: tensors left on the processor
  inside the level pass, checkpointing that drops the past in
  transformers 5.24.1, one level's graph carried into the next backward
  (`0a46ed6`). Training loss moved 8.49 to 7.07 against a chance of 8.32:
  it learned the code frequencies and little else (`0e9557e`).
- **08:07.** The verdict: the writer did not learn to write, and the gate
  said it had. Held-out pages sat at 81.5 to 82.0 "tokens right" in all
  14 evaluations — that is the untouched 82 percent of each page outside
  the span. Spans exact: 0 of 18 at every evaluation, against the
  dictionary's 8 of 18. The card had sat idle from 06:14 to 08:02; no
  trigger was armed (`0e9557e`).
- **08:31.** The failure plan, seven rules from one night: a cheap test
  before every GPU hour; a kill criterion written before the run
  (`47de587`). The overfit test passes: one page, 27.7 percent at step
  100; on held-out pages the same checkpoint reads 0.64. It memorises;
  it does not generalise.
- **08:42.** The fault located: at the 16 full levels the night's writer
  reads 4.6 percent, twelve times under a plain network that knows
  nothing but the common code (55.6). The head's bias now begins at each
  level's log code frequency; both 30-minute curves then stayed at zero
  and the kill criterion was met (`d705c88`, `daa0395`).
- **09:44.** The stock baseline, on the owner's order of 09:10: the raw
  Qwen2.5-Coder-1.5B fills the trainer's own holes greedily, nothing of
  ours in the path. Hole tokens right 15.78 percent on 96 pages, 3.44 s
  a page, about 20 times ahead of the writer (`ef02d3e`, `daa0395`).
- **10:40.** All 768 held-out pages: 19.90 percent of hole tokens right,
  40 of 768 spans exact, teacher-forced 84.82. The words head, writer
  and codebook are confirmed with Kolkata's agent; their lead is
  withdrawn on our pages (`f358a96`).
- **10:42.** The hole-size sweep, 960 holes: tokens right fall 61 to 17
  percent as the hole grows 16 to 256, while teacher-forced stays at 83
  to 90 — the fall is compounding alone. A median real edit of 49 tokens
  lands near one hole in five exact (`93b2319`, `94a6027`).
- **11:16.** The pointer's ceiling: 81.04 percent of the stock body's
  wrong hole tokens have their truth elsewhere on the same page
  (`a4b5bfd`, `30d8b6f`).
- **11:51.** The lottery: eight sampled tries buy 8 points of exact holes
  at 16 tokens and one point at 64; two judges that never saw the answer
  keep nothing. The arithmetic that assumed independent tries is
  withdrawn (`7175131`).
- **12:22.** The wrong pieces: names 43.4 percent of 12,236 wrong tokens,
  whitespace 7.1, the rest 49.6; of the wrong name pieces, 76.9 percent
  live elsewhere on the page (`44967a6`).
- **14:40.** The 3B body on the same 576 holes: +4, +5 and +1 points of
  exact holes at 16, 32 and 64 tokens, at two thirds of the speed
  (`a8b03d0`).
- **16:28.** The decoder against wrong codes: cheap in levels 1 to 31,
  about eight times dearer per code in 32 to 48; one wrong code at level
  1 costs 0.93 points and two thirds of the exact pages (`e44c389`).
- **18:04.** Two talks read with the papers behind them, whole: S36,
  representation-space MMD for diffusion language models (arXiv
  2610.06648), and S37, Next Concept Modeling by its own makers (arXiv
  2610.14162). The notes are the papers' text, so they stayed out of the
  repository. They are for the next decision, not for a check.
- **18:09.** The owner's rule, prefer a ready dataset to a built one, was
  put to a first search for instruction-following code edits. It named
  four: InstructCoder (likaixin/InstructCoder), CanItEdit (arXiv
  2312.12450), CodeEditorBench (m-a-p/CodeEditorBench, arXiv 2404.03543)
  and EditEval (facebookresearch/EditEval). None fetched, none checked
  against our three languages. No commit.
- **18:13.** Test T1, arm THINK-FIRST, read: 32 pages taught with LoRA
  only reach 100.00 percent on the taught hole and land 3.85 points
  under the stock body on new pages. The loop can be taught; 32 pages
  teach nothing that carries (`33a8fbe`).

## What was measured, what was computed, what was not built

- **Measured:** the final exam, 99.30 / 98.69 / 99.67 tokens right and
  24.61 / 34.77 / 46.09 percent pages whole; the release reproduced on
  Kolkata's card to the fourth decimal (230,393,984 parameters); the
  loop's rates on 768 pages; the writer's night (0 of 18 spans exact,
  14 evaluations flat); the overfit test (27.7 at step 100, 0.64
  held-out); the direct-head ceiling (55.6 at the full levels); the
  stock body on 96 and on 768 pages; the sweep; the pointer's ceiling
  (81.04); the lottery; the wrong pieces (43.4 / 7.1 / 49.6, names
  elsewhere 76.9); the 3B row; the decoder's corruption table (clean
  98.51 tokens right, 74 of 192 pages exact; all of levels 32 to 48
  wrong leaves 18.93); the lookahead probe (85 / 14 / 5); T1 (100.00
  seen, 40.94 new against the stock body's 44.79); ready data measured
  on the owner's correction of 17:55: NextCoderDataset, 2.6 GB,
  381,123 rows (`33a8fbe`).
- **Computed:** the latency sheet, from the proposal's cost table at
  8 TFLOP/s (2.46 s an edit at 49 tokens, 3.52 at 171); the 85-hour
  price of 10,000 steps, from 0.26 to 0.28 pages a second measured; the
  lottery arithmetic (four tries at 25 percent would pass 68 percent of
  holes), computed, then withdrawn when measured tries failed the same
  way. Three throughputs are named and kept apart: 0.26 pages a second
  the plumbing run, 0.28 the night itself, 0.27 the report's summary.
- **Not built:** the write path — the writer is retired and the ruling
  waits with the owner; the plan head, written and tested, never
  trained; stages 6 to 10; the pointer over the page's own names, sized
  by the ceiling numbers but not measured (the tool keeps counts, not
  tokens); a custom engine, gated on a 1.5 s target and a working
  product.

## Lessons

- A gate that cannot fail is not a gate. The writer's gate compared
  whole pages, so it printed True for a writer at zero; every gate is
  now tested on a case where it must fail.
- Read the anatomy before designing the stage. The errors had been 87
  to 92 percent identifiers since 6 December; the loop was still built
  to fix 9 of 10, a premise that belonged to v1's 48-token windows.
- Measure the baseline before the build. The stock body was named as
  the first cheap test on 3 December and first ran on 8 December, after
  the writer had spent 5 h 44; it does the same work about twenty times
  better, for free.
- A trigger follows every long run. The writer ended at 06:14 and the
  card sat idle until 08:02.
- A correction can need a second one. The four questions first said the
  writer had 4.68M trained parameters, 21 times under the paper's
  generator; the run headers say 860,208 — about 116 times under.
