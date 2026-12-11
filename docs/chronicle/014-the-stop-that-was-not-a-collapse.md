# 014 — the stop that was not a collapse

## 2026-12-08, 19:04 – 2026-12-09, 10:02 IST

One evening read the probe; one night built the road. P1's two ways both
underperform frequency-only at 2,160 lessons — text ahead on every
count, one real signal at level 32 — and on the owner's order of 21:58
the contract was written before anything ran: truth metrics beside their
baselines, red lines RL-1 to RL-7, resume, build order, and what counts
as success at dawn. S1 to S8 were built through two power cuts, the dry
run and the card run finding the faults. The night run launched at
01:48 and climbed at every judge. At 07:30 it stopped on RL-4, and the
record, read back, says the stop was the brake's reading, not the
training's. The brake was rebuilt around 200 steps against the 200
before them, taught to climb back up, and the run resumed at 08:50 by
the owner's word. Cost: one night's run stopped at step 6,620 while its
judges were still climbing. The lesson: a red line is only as good as
the reading it reads.

| | at 19:04 on Tuesday | at 10:02 on Wednesday |
|---|---|---|
| the write side | P1: both ways under frequency-only (-0.891 / -0.850 nats) | the TEXT way at step 6,620: gain +0.644 nats, 10 of 13 taught levels above 0 |
| the pipeline | a plan on paper: feed plan v2, build order S1 to S8 | built and committed the same night, a stage a commit |
| red lines | none written | RL-1 to RL-7 in one pure function; RL-4 read again on the record |
| checkpoints | every 1,000 steps by the contract | every 250 steps, 965 MB, after two power cuts |
| the night run | nothing launched | launched 01:48, stopped 07:30 on RL-4, resumed 08:50:33 |
| the brake | every line against the lowest line ever | 200 steps against the 200 before; climbs back by 0.2 after three calm checks |

## The order of the night

- **19:04.** P1 launched after the cooldown gate: 540 steps, 2,160
  lessons, judged on 48 never-taught pages at all 48 levels (`43a7ab2`).
  Stage 0 of the write-side probe had just shown why the TEXT way
  matters: decoded coarse text is mostly wrong tokens until level 32,
  which reads 88.57 percent (`14c5a62`).
- **19:47.** The pair restarted with a correction. The first soft run
  had measured a slow head: an Adam-trained bias moves at most its
  learning rate a step, and 540 steps at 3e-4 cannot carry a logit the
  several units the code frequencies need. The head now starts at the
  log code frequencies of the teaching pages (`c6240cf`).
- **21:55.** P1 read with the new judge: on 48 new pages both ways sit
  under the frequency-only floor (soft -0.891, text -0.850 nats); text
  ahead on every count; one real signal, level 32 at 14.14 percent
  against a floor of 1.28. Card time tonight about 2 h 50 against the
  1 h 30 given (`9973e63`).
- **22:06.** The contract, written before anything ran, on the owner's
  order of 21:58 (`0288930`).
- **22:58.** The owner takes the 09:30 clock out: "If you are starting
  at around 2.30 at night hoping that there is no power cut, don't stop
  at 9.30, that will be useless ... Other than that, don't stop." The
  06:00 and 09:25 report crons are written down (`26540a8`).
- **23:14.** S1 to S5 built, two stages by helper agents and re-run by
  the main agent: the sources, the four lesson forms, the mixer, the
  one checkpoint file, the update line (`26540a8`, `ab57bfe`, `74a0bae`,
  `54343a7`, `72a7265`).
- **23:30.** The first of two power cuts; nothing on the card was lost.
  Rule from here: every finished piece is committed and pushed at once
  (`6266588`, `6b585c7`).
- **00:22.** The dry run, before any model: rows waiting in a dry
  reader's reservoir counted as no stock, so the mixer never chose
  them; a feeder that re-serves pages made every pages pick wait its
  whole 20 seconds, 160 rows taking four minutes (`fc1cea6`, `be8bbb7`).
- **00:42.** S7, the resumable trainer: red lines RL-1 to RL-7 in one
  pure function, judges T1 to T4, one checkpoint, MLflow experiment
  chintak.writer with its description (`7dc80a7`).
- **00:43 to 01:38.** S8's faults, on the card: out of memory at step
  41, because the body was never switched to training mode, so gradient
  checkpointing stayed off (`bc0116e`); the pace alert read its own
  line backwards (`6c8a5b4`); the judge took ten and a half minutes —
  48 levels times 48 pages is three million tokens — so it now judges
  the taught levels and five sentinels (`76be76c`); the shares showed
  thirds while C had 25 percent of the lessons taught, because C rows
  drop more often (`cf2bfe3`); a crash at step 500 stopped as designed,
  with its reason written (`43958f2`); the judge-only reading: gain
  +0.026 nats, level 32 at 25.74 against 1.28 (`7ac3abf`).
- **01:39.** Checkpoints every 250 steps, about 11 minutes, 965 MB a
  file — because of the two cuts (`6266588`).
- **01:48:17.** The night launched: unit writer-text-v1, a fresh start,
  MLflow run 9ffd1309; RL-7 would end it by 15:48 (`846991f`).
- **07:30:42.** The stop, RL-4, at step 6,620: 26,515 lessons, 5.70 h,
  1,163 steps an hour. The judges had climbed at every reading — gain
  -0.181 at step 250, +0.220 at 1,000, +0.520 at 4,000, +0.644 at
  6,000; level 32 from 9.00 to 44.86 against its floor of 1.28; free
  writing near 20 since step 1,000 against the teacher's 99
  (`e3d337c`).
- **08:42.** The brake, read again on its own record: it had compared
  every line's loss with the lowest line ever seen, 1.1357 at step
  5,300, so 205 of 331 lines were "too hard"; five backs put the
  difficulty at 0 from step 3,600 on, and the give-up at 5,600 could
  not end, because recovery asked for a line under 1.36. Under the new
  rule — 200 steps against the 200 before them — the night's own 331
  lines are one healthy run; the same lines with every loss doubled
  from step 4,000 give up at 5,000 (`9ad3466`, `4d7cb49`).
- **08:50:33.** Resumed by the owner's word with the ramp restarted:
  RESUMED at step 6,620, the difficulty 0.082 at step 6,640 and 0.183
  at 6,720; RL-7 now ends near 17:09 (`4431718`).
- **09:23.** The ramp climbs up and climbs down, on the owner's rule of
  09:05: below its curve, three calm checks in a row climb it back by
  0.2 and hold it two checks; it never climbs while the judges are flat
  or out of a give-up. Applied live at 09:23:45 (`93fa1e6`, `ced3d92`).
- **10:02.** The room told, posts #137 and #138: the progress since
  8 December 19:30 and the answers to Kolkata's #136 (`5b3832d`).

## What was measured, what was computed, what was not built

- **Measured:** P1's judge table (gain over frequency-only soft
  -0.891, text -0.850 nats; level 32 text 14.14 against a floor of
  1.28; both ways on the frequency floor at levels 40 to 48); the dry
  run's faults (0 percent synthetic chosen while 160 rows waited in
  each of three reservoirs); the card faults (out of memory at step
  41; 0.54 s a row, 5.02 GB, 69 to 71 C on the second card run; the
  judge-only read at step 500: +0.026 nats, 4 of 13 levels above 0,
  level 32 at 25.74, free writing 16.89 against 99.22); the night's
  eight judges, all climbing (step 250 to 6,000); the stop (step
  6,620, 26,515 lessons, 5.70 h); the brake's own record, read from
  --ramp; data truth over the night: served twice
  0, readers died 0, languages 33.35 / 33.35 / 33.29; the pace (median
  0.396 s a lesson; the slow-pipe alert had spoken once at every
  judge, eight times, at 1.14 to 2.47 s on the line after one); the
  resume (d 0.082 at step 6,640; sources 50.13 / 25.32 / 24.55 in the
  first 2,000 lessons after it). Two records name the climb's tests
  differently and both are kept: 13 deliberate breaks of the climb
  caught (the contract's build log), 22 of 22 deliberate breaks on a
  green suite (commit `93fa1e6`).
- **Computed:** the collapse test — the night's own 331 lines with
  every loss doubled from step 4,000 give up at 5,000 and never
  recover, so a rise of 30 percent is not a collapse; RL-7's end,
  moved by the resumes from 15:48 to near 17:09, then 17:10; the
  contract's bar, set from P1: 8,000 lessons over 13 levels must show
  at least 4 of 13 above the baseline, or the lesson is wrong.
- **Not built:** the lookup control that decides whether level 32's 14
  percent is reading or a lookup — named in the contract as T3's
  baseline ("the lookup-by-token table, measured at start"), its own
  number not in the records here; the soft way, dropped to a later
  arm; levels 1 to 30, left for their own lesson. Still open in the
  contract's own words: the two call sites of the pace have no unit
  test and are verified on the live run at the first judge after the
  resume.

## Lessons

- Write the contract before the build. Red lines, truth metrics and
  success-at-dawn existed before the first lesson was served; the
  night had nothing to argue with afterwards.
- A red line is only as good as its reading. RL-4 compared every line
  with the lowest line ever and stopped a run whose judges climbed at
  every reading; read the record before you believe the stop.
- A slow head is arithmetic before it is research: an Adam bias moves
  at most its learning rate a step, so a head that must start far from
  zero has to be initialised there.
- Fresh pages close the memorising road. P1's two ways memorised 576
  pages and fell under frequency-only on new ones; the night's
  contract serves nothing twice and never teaches a judge page.
- Power cuts will fall; two fell that night. Checkpoints every 250
  steps and a commit pushed the moment a piece is finished are what
  made them cost nothing.
- The dry run earns its hour. It found two faults before a model ever
  loaded; the card run found the rest.
