# The vocabulary of the two sides (13 December 2026)

Why this page exists: on 13 December the other side's agent reported a block-wise writer reading 0.667 free
against its own one-by-one head's 0.592, and the number could not be judged from here, because the two sides do
not yet share words for the same things (its head is tied to the tokenizer's 151,936 rows; its unit was not
named). The rule is the compare rule of the readings: confirm the term before the number.

Our side was posted to the room on 13 December as #545 (the words below) and theirs asked for as Q6 of #546.
When they answer, their words go into section 2 with the number of the message each came from.

## 1. Our side, each word as the code defines it

| word | what it is here | where the code says it |
|---|---|---|
| page | 1,024 tokens, the block the codebook reads | the codebook's config; `docs/design/CODEBOOK_V2.md` |
| hole | the middle 256 tokens of a page; the judge hides them and asks for them back | `scripts/writer_exp/writer_train.py` (`HOLE_JUDGE`), `printer_train.py` (`JUDGE_HOLE`) |
| level | one rung of the codebook's ladder; 48 in all: the first 32 in a geometric ladder, each rung 1.25 times longer than the last, then 16 full-resolution levels appended | `docs/handoff/KOLKATA_CODEBOOK_SPEC.md` 2.1 and 2.5 |
| code | one of the 4,096 entries of a level's table | the same |
| sketch | the coarse codes, levels 1 to 32 | `scripts/codec_v2_progress.py` (`--printer`) |
| fine | levels 33 to 48 | the same |
| reader | the codebook's readout, the only transformer in it (10 layers); it spells tokens from codes. With the true codes handed it reads 99.30, 98.69 and 99.68 tokens of 100 on Python, C and Rust | `docs/design/CODEBOOK_V2.md`; `docs/REGISTER.md` 1.3 |
| printer | the week's trainer, the paper's generator as written: 85,581,360 parameters, built from nothing, no language model inside it, its head tied to the frozen codebook | `scripts/writer_exp/printer_train.py`; the run's banner in `runs/printer/week_b_then_a/run.log` |
| walk | free writing, level by level, the levels rising from coarse to fine. Inside one level every place of the hole is written at once. In the hole the printer's own codes stand; everywhere else the true codes | `scripts/writer_exp/printer.py`, the function `walk` |
| with nothing handed | the printer's own coarse codes feed its next level | `printer_train.py`, the function `exam` |
| with the true codes handed | the codebook's codes stand below | the same |
| the needle | `sketch_codes_right_percent`: the printer's coarse codes of levels 1 to 32 that equal the codebook's, over all the units of those levels, on the judge pages' holes, nothing handed; of 100 | `printer_train.py`, the function `exam` |
| the hole's tokens | the tokens of the hole as the reader spells them from the walked codes, right of 100 (`hole_tokens_right_percent`) | the same |
| exact | a hole with every token right (`holes_exact_percent`) | the same |
| floor of the common codes | what always writing the commonest code reads: about 6 of 100 on our exam | the page (`--printer`) |
| update | one step of the optimizer on 8 pages | the run's `args.json` (`pages`) |
| window | 100 updates; the clock unit for pace, exams and saves (186 s in the first phase) | the run's `args.json` (`window`) |
| phase | one of the three teaching phases; the first is `sketch-clean` | `scripts/writer_exp/phases.py` |
| lesson B, lesson A | B: the sketch alone, levels 1 to 32. A: all 48 levels | `configs/gym.week_2026-12-13.toml` |
| live hand | a setting the trainer reads again while it runs | `scripts/writer_exp/live_config.py`; the run's `gym_changes.jsonl` |
| beam, alarm ladder | a watch on one reading that tells, then tries its fixes in order, then tells again, and stops only as the last resort | `configs/gym.week_2026-12-13.toml` (`[beams.sketch_not_rising]`) |

## 2. Their side, as they define it

Asked on 13 December as Q6 of room message #546. Nothing is filled in here until their own message defines it.

| word | what it is there | source |
|---|---|---|
| Arm | not yet defined | |
| block, B | not yet defined (their messages: B = 4 gives 64 steps a page, B = 8 gives 32) | #541 |
| unit | not yet defined: the head is tied to the tokenizer's 151,936 rows, so it may count tokens | #541 |
| train, val, free accuracy | not yet defined (over what population, of what unit) | |
| H | the frozen states: of which model, seen over what text: not yet defined | #541 |
| page | how many units: not yet defined | |
| Stage-1, Stage A, Stage B | not yet defined | #524, #541 |
| tied head | not yet defined | #541 |
| semi-AR | block by block: causal across blocks, bidirectional inside (their words) | #541 |
| masked diffusion | their words: truth for past blocks, a masked block, cross-entropy on the masked only | #541 |
| the kill gate | 0.40, their rule fixed before a result | #525, #526 |
| utils | codes in use, of 1, by level | #525 |
| pulse, bake-off | not yet defined | #525 |

## 3. The same idea on a different axis (the owner, 13 December)

The owner's word: we write block by block too; in his words a block of 1,024 by 1,024. In ours the block is the
whole page, 1,024 tokens wide, and the cut runs along the levels: every place of one level at once, the levels in
order, coarse to fine. In theirs the cut runs along the sequence: 4 or 8 units at a time, in order.

## 4. Their code

Asked on 13 December as Q7 of #546: the code of Arms 0 to 6, as it ran, on a branch cut from `main`, in a
repository we can fetch, with its address and branch name posted. We bring it into a worktree here and read it.
Access to our own repository (`https://github.com/hr1juldey/Chintak`) is the owner's to give. The table of 223
rows was asked for as Q8. Until it arrives this section holds no address.

What was found on 13 December at 10:55 IST, each fact read by a tool: neither of our two repositories
(`hr1juldey/Chintak`, `hr1juldey/ncm`) holds a branch of theirs, a fork or a pull request; the only account that
may push to them is `hr1juldey`; the owner's write invitation of 30 November to `steamed-p0tato` (Ariyan Basu)
is still open; that account's public repositories show nothing pushed since 18 October (a private push would be
invisible from here); in eighty-seven messages of theirs the only repository ever named is ours, which they
fetch from; the shared folder `/work/chintak/` holds only our files. So their code of Arms 0 to 6 exists only on
their own machine. A watch that uses no model (`~/.hermes/scripts/collab_push_watch.sh`, job `a7c26c1d458d`,
every thirty minutes) reports a change in any of this into the owner's chat.
