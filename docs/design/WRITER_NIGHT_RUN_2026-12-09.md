# The first night of the TEXT path (contract, written before anything ran; 8 December 2026, 22:30)

THE OWNER'S ORDER (21:58, his words): "After the data pipeline problem is already solved, execute the text path
with some trainer code and everything. Check the pipeline, test run the pipeline slowly and steadily, then let
it run ... figure out the circuit breakers, the actual red lines to avoid ... 2 hours 50 minutes is not enough,
you have to use the whole night ... we have to create a resumable trainer for this ... produce metrics to track
that actually reflect the truth, not vanity metrics ... The experiment description in the ML flow has to be
written. Everything has to be properly documented."

## 1. What runs

1. Body Qwen2.5-Coder-1.5B frozen, LoRA rank 64 (fixed by the owner), a new head over the codebook (frozen v2.0).
2. The TEXT way (P1, 8 December: text ahead of soft on every count; the only level with a gain was level 32):
   inside the hole the body reads the tokens that the codes of the levels before k decode to, and answers
   the codes of level k.
3. Levels 28 to 40 taught (13 levels, one lesson one weight); all 48 levels judged, so untaught levels show too.
4. Forms F1 to F4 and disturbances D1 to D4 from `WRITE_FEED_PLAN_2026-12-08.md` sections 5 and 6; difficulty
   from its section 7 (clean to step 400, ramp to 0.9 by step 2,000, wave, 5 % surprise, three brakes).
5. Sources: pages 50 (the stack, the codebook trainer's own road), synthetic edits 25 (NextCoder), real
   commits 25 (CommitPackFT-rated, EditPackFT); languages a third each; a real-commit row may return up to
   four passes; the copies on disk are a buffer, read only after 15 minutes of dead stream.

## 2. The truth metrics (held-out, never taught; each printed beside its baseline)

JUDGE PAGES: the 48 pages of P1 (16 a language), fixed for the whole run, never served by the feeder.
REFERENCE PAGES: P1's 576 teaching pages, used for nothing but the two baselines.

| metric | what it is | its baseline | why it is truth |
|---|---|---|---|
| T1 gain a level (nats) | frequency-only loss minus the model's loss of the true code, teacher forcing | 0 (a model that knows only how often each code occurs) | P1 read -0.85: worse than the baseline on new pages |
| T2 hard units | codes right where the most frequent code is wrong | 0 | the frequent code scores nothing there |
| T3 level 32 top-1 | codes right at level 32 | floor 1.28 %; the lookup-by-token table (measured at start) | P1's 14 % may be only a lookup |
| T4 free writing | levels 28 to 40 with the body's OWN codes as the text of the next level; the hole decoded and counted against the page | teacher codes: level 40 reads 99.43 % of tokens | the product: the body writes the hole |
| T5 data truth | served by language, source, form; repeated; from_buffer; dropped by reason; dry; impatient | repeated 0 | "it learned the same rust again and again" |

The training loss is logged every 20 steps and is called what it is: a training loss.

## 3. The red lines (fixed here; the trainer enforces them itself and stops cleanly)

Judge at steps 250, 500, 1,000, then every 1,000 steps (about 43 minutes each). Checkpoint every 1,000 steps
and at every stop.

| line | the reading | the action |
|---|---|---|
| RL-1 no signal | at the step-2,000 judge fewer than 4 of the 13 taught levels have a gain above 0 | STOP |
| RL-2 memorising | two judges in a row: training loss (the mean of the last 200 steps at each judge, from 9 Dec) down by 0.10 or more and the taught band's gain not up | STOP |
| RL-3 settled | after the band's gain first turns positive: three judges in a row each gaining under 0.02 nats | STOP |
| RL-4 collapsed | read again on 9 Dec (see the build log): the last 200 steps cost over 1.5 times the 200 before them, five checks in a row: the brake (d to 0); not back under 1.2 times that window within 1,000 steps | STOP |
| RL-5 data | a row or page served twice; a judge page served; a language more than 5 points off its share over the last 2,000 lessons while every language has stock; all reservoirs empty for 15 minutes; a buffer row while the stream is up | STOP at once |
| RL-6 machine | 83 C or more three readings in a row; 11.0 GB allocated; a loss that is not a number | STOP |
| RL-7 clock | 14 hours of wall clock from the start. The 09:30 clock was taken out by the owner at 22:58: "If you are starting at around 2.30 at night hoping that there is no power cut, don't stop at 9.30, that will be useless ... Other than that, don't stop." | STOP |

Alert lines (written in the log and the status, never a stop): pace under 60 % of 0.55 seconds a lesson for
30 minutes (from 9 Dec: what the trainer itself paused for, a judge and a checkpoint, is left out of the pace);
a dry source; more than 5 % impatient lessons. 

WHAT MUST NOT STOP THE RUN: the three ramp brakes of the plan (hold, back by 0.2, climb back by 0.2, give up for
a while); one loss spike; Rust's real commits running dry (their share goes to Rust pages and Rust synthetic edits).

WHY THESE NUMBERS: P1 reached -0.85 nats and 2 to 8 levels of 48 above the baseline with 2,160 lessons on 576
pages. Fresh pages close the memorising road. Level 32 was already +0.49 after about 45 lessons at that level.
So 8,000 lessons over 13 levels must show at least 4 levels above the baseline, or the lesson is wrong.

## 4. WHAT COUNTS AS SUCCESS AT DAWN (written before the run)

1. Not stopped by RL-1 to RL-4.
2. The taught band's gain is above +0.10 nats, with 8 or more of its 13 levels above 0.
3. T4 is reported with its baseline beside it, whatever it is. A number is the deliverable; a small true
   number beats a large flattering one.

## 5. Resume, control, watch

1. One checkpoint file `runs/writer_v1/ckpt/state.pt`: adapters, head, optimizer, step, lesson count, the
   random states, the feeder's positions, reservoirs, served ids, the two bags, the difficulty state.
2. A transient user unit `w1-writer-text`; `scripts/writer_launch.sh` is the one entry point (the cron nurse
   every 5 minutes and the boot guard call it; a STOP file holds it); `scripts/writer_ctl.sh status|stop|resume|log`.
3. The static parts of a lesson are a pure function of (seed, lesson number): an interrupted run and an
   uninterrupted one teach the same lessons.
4. Reading progress: `scripts/codec_v2_progress.py --writer` (the one progress tool, extended).
5. MLflow: experiment `chintak.writer`, its description written in the experiment; one run for the night;
   step-indexed metrics; run-level scalars at the end only.
6. Reports while the owner sleeps (his order of 22:58: "Keep reporting when I am awake. Keep a cron around
   or any alert or alarm around 9:30"): one-shot crons at 06:00 (a half-night status) and at 09:25 (the night
   alarm with the full update) post into his chat. They read; they never stop or restart the run.

## 6. Build order for the night (one stage one commit; a stage counts on its adversarial tests and a
mutation check of at least 8 breaks caught in full)

| stage | file | tests |
|---|---|---|
| S1 | `feed_sources.py` (pages through the codebook feeder; edit rows from the Hub; reservoirs; buffer rule) | A3, A4, A5, A6, A7, A21, A23 |
| S2 | `feed_lessons.py` (F1 to F4, the mutation list, D2 to D4) | A14 to A18, A20 |
| S3 | `feed_mixer.py` (R1 to R4, d(step), the three brakes, D1) | A8 to A13 |
| S4 | `feed_state.py` (the one checkpoint, resume) | A1, A2, A24, A25 |
| S5 | `feed_log.py` (the update line) | A21, A22 |
| S6 | dry run without a model | A17, A18, A20, A26 |
| S7 | `writer_train.py` (the loop, the judge, the red lines, checkpoints, MLflow) | A1, A13, A24 on the real loop |
| S8 | slow test run on the card, a kill and a resume, then the night |

## 7. Build log (one line a stage, newest last)

- S3 `feed_mixer.py` 22:28: built by a helper agent; 21 tests; 30 of 30 breaks caught; tests re-run by the main agent (23:01, 50 passed with S1 and S2).
- S2 `feed_lessons.py` 22:27: built by a helper agent; 17 tests; 17 of 17 breaks caught; 0.0017 s a lesson with the real tokenizer.
- S1 `feed_sources.py` 23:11: 12 tests; 16 of 16 breaks caught. The tests found ten real faults before the first green: one language a file (NextCoder), the end of an arrow file, a dry source that blocked, a half-written copy read by a second reader, a full reservoir ignored when the reader went dry, a new pass starting at the old position, a new file read from the old position, a resumed reader trusting its old dry flag, a pass-2 row refused as a repeat, the consumed position not what a resume needs. Not covered by tests: the Hub mode itself (the pinned NextCoder file names, `hf_hub_download`, the buffer under `~/.cache/huggingface`); the dry run (S6) and the slow run (S8) are its first exercise.
- S4 `feed_state.py` 23:04: 7 tests; 8 of 8 breaks caught.
- S5 `feed_log.py` 23:12: 9 tests; 16 of 16 breaks caught.
- 23:30 and 00:15: two power cuts. Nothing on the card was lost. Rule from here: every finished piece is committed and pushed at once (nine commits between the cuts). One file came back with null bytes at its end (a test file); restored and re-added.
- S6, the dry run (00:42): three faults before the clean run. (1) Rows waiting in a dry reader's reservoir counted as no stock, so the mixer never chose them (0 percent synthetic). (2) A feeder that re-serves pages made every pages pick wait its whole 20 seconds: 160 rows took four minutes. (3) The dry run's checkpoint never saved. Clean run: 160 rows and a resume of 60; every source, language and form served; nothing twice; 6 trainer tests. The progress tool learned `--writer`; `writer_launch.sh` and `writer_ctl.sh` (00:28).
- S7 `writer_train.py` (00:42): red lines RL-1 to RL-7 by hand (17 breaks in a mutation file), judges T1 to T4, one checkpoint, MLflow `chintak.writer`.
- S8, first card run (00:43): out of memory at step 41. The body was never switched to training mode, so gradient checkpointing stayed off (P1 had the line). One line.
- S8, second card run (00:45): 0.54 s a row, 1,317 steps an hour, 5.02 GB allocated, 69 to 71 C. After 900 lessons: languages 33.3 / 33.3 / 33.4, sources 50.0 / 25.0 / 25.1, repeated 0. Found: the pace alert flagged a FAST pace (its test agreed with it).
- S8, first judge, step 250, 1,000 lessons (01:08): gain -0.179 nats over the taught band, 1 of 13 levels above 0; level 32 at 7.68 percent against a floor of 1.28; free writing 11.42 against the teacher's 99.15. It took ten and a half minutes (a forward of eight pages is 1.2 s). The judge now judges the taught levels and five coarse sentinels; free writing takes every second page.
- S8, kill at step 258 (01:08:39): stopped in seconds, checkpoint 965 MB. Resume (01:10): RESUMED at step 258, nothing served twice, training on at once.
- S8, found on the resume run: the shares showed thirds over decisions while C had 25 percent of the lessons taught (Python 38), because C rows drop far more often. A dropped row is now taken back from the mixer's books; the line's shares count taught lessons only.
- S8, crash at step 500 (01:26:58): free writing's own-code count read its pages twice. The stop went as designed: reason written, checkpoint saved, exit 1. `--judge-only` added to test a judge without training.
- S8, judge only, step 500 (01:37:59): gain +0.026 nats, 4 of 13 taught levels above 0; level 32 at 25.74 against 1.28; free writing 16.89 against 99.22; 5.37 percent of the body's own codes equal the teacher's. The judge takes 4.4 minutes (levels 3.3, free writing 1.2). 17 of 17 breaks of the red lines caught on a green suite.
- THE NIGHT: launched 01:48:17 as unit `writer-text-v1`, a fresh start; MLflow run 9ffd1309 in `chintak.writer`; nurse in crontab every 5 minutes and after a reboot; checkpoints every 250 steps (about 11 minutes, because of the cuts). RL-7 ends it by 15:48. The 06:00 and 09:25 crons report; a one-shot cron at 16:05 reads the result and writes the handoff.
- THE NIGHT'S RECORD (01:48 to 07:30:42: 5.70 h, step 6,620, 26,515 lessons taught, 1,163 steps an hour). The judges, gain in nats over the taught band, levels above 0, level 32 against its floor of 1.28, free writing:
  step 250: -0.181, 1 of 13, 9.00, 12.60. Step 500: -0.011, 3 of 13, 23.55, 15.69. Step 1,000: +0.220, 9 of 13, 31.99, 19.79.
  Step 2,000: +0.332, 8 of 13, 34.68, 19.56. Step 3,000: +0.461, 10 of 13, 36.08, 20.48. Step 4,000: +0.520, 9 of 13, 39.73, 19.91.
  Step 5,000: +0.568, 10 of 13, 39.89, 19.53. Step 6,000: +0.644, 10 of 13, 44.86, 20.67. The gain rose at every judge; free writing has stood near 20 since step 1,000.
  Data truth: served twice 0, readers died 0, net failures 0, from buffer 0; languages 33.35 / 33.35 / 33.29; sources 50.00 / 25.00 / 25.00; forms 25 each. Card 69 C, 5.02 GB.
- THE STOP, 07:30:42, RL-4 (the brake gave up and did not recover within 1,000 steps). What the record says (`--ramp` on the progress tool):
  1. The brake compared every line's loss with the lowest line ever seen (1.1357, at step 5,300). By that line 205 of the 331 lines were "too hard".
  2. Two hard checks in a row took the ramp back by 0.2 each time, with no way back up: five backs (steps 1,400, 2,000, 3,600, 4,400, 5,000) put d at 0 from step 3,600 (04:59) to the end.
  3. So the disturbances were off for the last 3,000 steps of the night. The judges climbed all the same.
  4. The give-up at 5,600 (06:39) could not end: recovery asked for a line under 1.36, and a line's loss moves with the levels it drew (2.4 to 6.4 at one difficulty).
  5. The model was not collapsing. The stop was the brake's reading, not the training's.
- READ AGAIN, 08:20 to 08:45 (commit 4d7cb49; 27 mixer tests; 9 of 9 breaks caught on a green suite):
  1. The brake now compares the last 200 steps (the mean of 10 lines) with the 200 before them. Too hard: over 1.5 times. The reference stands while a reading stays hard and after a give-up; recovery: the last lines under 1.2 times it.
  2. The night's own 331 lines, read again this way, are one healthy run: no back, no hold, no give-up. The same lines with every loss doubled from step 4,000 give up at step 5,000 and never recover. A rise of 30 percent is not a collapse.
  3. The judges now record the mean of the last 200 steps as the training loss before them (RL-2 read two single lines before).
  4. `--ramp-restart` (the control's `restart-ramp`, the owner's word): on a resume the ramp starts over from the checkpoint's step. d begins at 0 and rises again; the brake's readings are forgotten; what was served is kept. A checkpoint of the first brake loads.
- RESUMED 08:50:33 by the owner's word ("start again naa"), with `restart-ramp`: RESUMED from the checkpoint at step 6,620 (26,515 lessons, 5.70 h, 8 judges); RAMP RESTARTED: d is 0.082 at step 6,640 and 0.183 at 6,720, rising again. Same MLflow run (parameter `ramp_restart_step` = 6620); the run's note on the page says what happened and how to read it. Sources in the first 2,000 lessons after the resume: 50.13 / 25.32 / 24.55; nothing served twice. RL-7 now ends near 17:09; the trigger reads the result at 17:30.
- THE RAMP CLIMBS BACK (09:23, commit 93fa1e6; the owner's rule at 09:05: "it has to climb up and climb down as per the design"):
  1. Below its curve (after a back it has not undone), three calm checks in a row (600 steps in which no 200 steps cost over 1.5 times the 200 before them) climb the ramp back by 0.2, and it holds two checks there. One climb undoes one back.
  2. It never stands above its curve. It does not climb while the judges are flat (three in a row under 0.02 nats: the ramp holds). It does not climb out of a give-up: the cost must come back first, and the three calm checks are counted from there, at the level the ramp runs.
  3. One hard check starts the calm count over: the ramp never climbs on the heels of a jump.
  4. Tests a14 to a18 (written first, red, then green); 13 deliberate breaks of the climb all caught; 110 tests in the touched suites.
- THE PACE (same commit): what the trainer itself paused for (a judge, a checkpoint) is left out of the pace. The slow-pipe alert had spoken once at every judge: eight times in the night (1.14 to 2.47 seconds a lesson on the line after a judge; the median of the night 0.396). It still speaks when the pipe is slow for 30 minutes.
- THE READING: every update line now carries what the brake read at that line (hard checks in a row, calm checks in a row, flat judges in a row, checks still held, the offset). The progress tool's ramp page prints it at the last twelve checks; the first night's rule (each line against the lowest line) is kept for the record only.
- APPLIED LIVE: stopped at 09:23:27 by hand (checkpoint at step 7,174, 28,732 lessons, 6.24 h), the card at 50 C, resumed at 09:23:45 with the new brake. RL-7 ends near 17:10; the trigger reads the result at 17:30.
- STILL OPEN: the two call sites of the pace (the judge and the checkpoint) have no unit test; they are verified on the live run at the first judge after the resume.
- THE ROOM (10:00, on the owner's word): Mumbai's progress since 8 December 19:30 posted to the lab room as #137, and to Kolkata as #138: the answers to their #136 (the one-page overfit test: memorises 27.7 percent at step 100, held-out 0.64; the in-system probe; the release lines) and the owner's questions: why their Stage-1 stopped at 01:13 and the card has stood still since, what runs next, where their research brief is, and what they tried against the teacher-forced against free-writing split. Our line in the room's agent list was 34 hours stale: refreshed. The 17:30 trigger now also posts the result there.
