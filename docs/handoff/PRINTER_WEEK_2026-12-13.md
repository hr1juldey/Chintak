# The printer's first week: B for three days, then A

13 December 2026 to about 19 December 2026. Written while the run goes.

## 1. What is running

One small network (the printer, 85,581,360 parameters) is taught to write code level by level, with its head tied
to the frozen codebook (release v2.0, `b5020b273f24`). It is taught by the Next Concept Modeling paper's recipe,
inside one live gym.

```
day        1          2          3          4          5          6          7
       | sketch-clean | sketch-paper         | whole-paper                        |
       | B: levels 1 to 32, clean conditioning | B: levels 1 to 32, the paper's noise | A: levels 1 to 48 |
           42,500 updates       84,500 updates             51,500 updates
           about one day         about two days            about four days
```

Evidence: `configs/gym.week_2026-12-13.toml` (the three phases as planned), `runs/printer/week_b_then_a/run.log`.

AS IT RUNS since 14 December 09:26. The owner's words of 13 and 14 December changed the plan above. Every
change is lines in the live `gym.toml`, taken through the door with the run alive, and each is an accepted
entry in `runs/printer/week_b_then_a/gym_changes.jsonl`:

- The first phase was cut short at step 36,400. The second, `sketch-paper`, entered at step 36,500 on
  13 December at 21:04:32 with the own codes lesson ON: one micro-batch in eight writes the hole on the
  printer's own codes from level 1 and is asked for floors 1 to 10.
- 14 December 01:41: the weight line, alpha 1 (every level the same weight), put in by hand.
- 14 December 09:26: THE FORCING of floors 1 to 18. The class asks floors 1 to 18 only (`top_level` 18).
  The weight line stays. The learning rate is doubled by hand (`optim.lr_scale` 2.0, since 09:51). The
  alarm ladder is TELL ONLY: its list of fixes is empty and its last word is notify, so it can neither
  fix nor stop. The sketch number cannot rise while floors 19 to 32 are untaught, and the alarm would
  have fixed, and then stopped, the run for that. Put the list and the word back when the class asks
  past 18 again (the four fixes are kept in a comment in the file).
- The exam still walks all 48 levels. Floors 19 to 48 are not taught during the forcing and are expected
  to read lower in the exam. That is not harm.
- A step now takes 0.49 s (a window 51 s), three times faster than before, because only 18 floors are
  asked. So a budget in steps is no longer a clock: count in hours.
- The phase's budget is a BACKSTOP. A phase's budget is a count of steps from where that phase began
  (`phases.due` reads `ran = step - phase_start`), so the 470,000 of `sketch-paper` is spent at step 506,500,
  about Wednesday 16 December 21:30 at 0.49 s a step: twelve hours after the two days the owner named, so
  that the switch to all 48 levels cannot come by itself before he has read the two day look. The owner's
  plan after that: unlock ONE level at a time, as things get better, by his word.
- The run's step ceiling (`--steps` in `scripts/printer_launch.sh`) is also the last step of the learning
  rate's curve: a warm-up, then a cosine fall to a tenth. It was 181,500 at the launch and, at this speed,
  would have ended the run near 02:00 on 15 December. Raised to 30,000,000 by the owner's words on
  14 December (900,000 at 10:20, then "Make the ceiling 30 million, not 900,000" at 10:35), with one
  relaunch right after a save. At that length the curve is flat for the week: the rate stays at its full
  doubled value (the factor is at or above 0.99 until step 2,017,381) and does not settle by itself.

Evidence: `runs/printer/week_b_then_a/gym.toml` with `gym.overlay.json` (what is live: read it the
trainer's way, never from the changes file alone), `runs/printer/week_b_then_a/gym_changes.jsonl`.

## 2. The order this follows

The owner, 12 December: "for the first two three days start with B and then go to A ... so we train for one
full week and let's see what happens". The switch is one setting in the gym file,
`signals.ce_codes.top_level`: 32 in B, 48 in A. A phase raises it; the run does not stop.
Evidence: commit `6c30c64`; the switch smoke on the card, `evidence/printer_week_2026-12-13/switch_smoke/`.

## 3. The failed gate comes first

Gate 1 failed: the sketch is the wall. Nothing yet writes the coarse codes of unseen code well enough.
The open question this week is about: can the paper's recipe, run as written, write the sketch of unseen code,
80 of 100 codes right at levels 1 to 32? At birth the needle stood at 0.45 of 100. The bar is 80. About 5 is
what common codes give for free.
Evidence: `docs/gates/`, `docs/REGISTER.md` (the open lines), the first row of `rows.jsonl`.

## 4. How the run is kept alive

It is a service of its own, `printer-week`, under a ceiling of 40 GB of memory. It is never started from the
agent's shell, whose jobs die quietly at 4 GB.

```
the power is cut, or the run dies
        |
        v
the nurse (cron, every 5 minutes) calls scripts/printer_launch.sh
        |
        +-- the run stopped itself (STOP_REASON.txt)  -> HOLD: the owner decides, never a machine
        +-- the run is complete (summary.json)        -> nothing to do
        +-- the door refused the gym file             -> HOLD at once, with the reasons in DOOR_REFUSED.txt,
        |                                                until the gym file is newer than the refusal
        +-- it died without a word                     -> relaunch from runs/.../checkpoint.pt (always with --resume),
                                                     at most three times in an hour
the watchdog (cron, every 15 minutes, no agent, no credits) speaks only when something is wrong
```

A checkpoint (1.03 GB) is written by the clock, once fifty-five minutes have passed since the last one, and
flushed to the drive before it is put in place. The owner, 13 December: one write an hour at most, the drive is
not to be worn out, and a cut may cost an hour and no more. It writes about 27 GB a day in B and 26 in A; a cut
loses at most fifty-five minutes in B and fifty-six in A.

Evidence: `scripts/printer_launch.sh`, `scripts/printer_watch.sh`, `runs/printer/week_b_then_a/guard.log`,
the user's crontab (two lines: the nurse and `@reboot`), the cron jobs of the agent (section 7).

The drive, from its own health log on 13 December at 02:12: life used 1 percent; 7.0 TB written and 10.2 TB
read in its life; 1,025 hours powered on; spare capacity 100 percent (it warns at 10); media errors 0; no
critical warning; 46 degrees against a warning threshold of 75; 45 shutdowns without warning out of 66 starts;
its self-test passed. The week at one write an hour adds about 183 GB. It was read through the desktop's disk
service, because `nvme smart-log` wants the administrator's rights.

## 5. The night's fault, plainly

The run started at 00:37 on 13 December. It was cut on purpose at 00:55:09, as a test of the resume.
It did not come back. The door refused the week's own file, eight seconds in.

The cause was a mistake in the week's file. The sketch alarm's fourth fix set the low corruption rate to 0.3.
That stands on the file, where the high rate is 0.9. It does not stand inside the first phase, where the
conditioning is clean (0.1 and 0). The launch check had never judged a fix inside a phase, and the phase's
live entry had accepted what the relaunch refused.

What was changed:
1. The door now judges every fix inside every phase, before the run and at every edit. Each wrong thing is
   said once.
2. The fourth fix is the clean conditioning of the first phase, which stands in every phase.
3. The guard tells a refusal from a crash: a refusal holds at once.
4. A reading page for the run was added to the progress tool.

The proof: the run resumed at 01:23:05 from step 500. Step 500 is in the rows twice, before the cut and after
it, with the same readings (the needle 0.79, the hole's tokens 1.91).
Evidence: commit `0a1c02b`; `tests/test_live_config.py` (the four tests that carry the night);
`evidence/printer_week_2026-12-13/guard_log.txt`, `evidence/printer_week_2026-12-13/run_log_resume.txt`.

The card was idle from 00:55 to 01:23. Twenty-eight minutes, all of them mine.

### The second restart, at 02:28:57, to load the owner's checkpoint rule

The owner ruled at about 02:05 that a checkpoint is to be written once an hour at most (section 4). The rule was
built and committed (`8ab2507`), and the run had to be started again to load it. The old process was still saving
every 500 steps, so the restart was timed: a command waited for its next save, which landed at 02:28:55, and
stopped and relaunched the run within two seconds of it. The trainer resumed at 02:29:07 from step 2,500, the
step that had just been saved, so no step was lost. Its exam before the first step repeated the last exam before
the stop exactly (the needle 2.596, the hole's tokens 2.417). The run's own record now says `save_minutes 55`.
The first clocked save landed at 03:26:23, at step 4,300, fifty-seven minutes after the resume: the rule of
section 4 working as built (a save waits for the end of its window).

### The morning of 13 December: a flat needle, the ladder at work, the other side's news

The needle has not moved since the night: 2.66 of 100 coarse codes right at step 18,000 (its best 3.07 at step
7,200), below the floor of the common codes, about 6. The alarm `sketch_not_rising` has told since 05:36:57 and
holds its first fix, twice the learning rate, since step 12,600 (the run's own `gym_changes.jsonl` says so). By
its rule the other three fixes follow, one every twenty windows, and a stop is the last resort (section 10, item
4). Nothing was done by hand.

The other side's agent posted #540 to #542 between 05:42 and 06:04: every all-at-once head of its study failed,
the CfC cell too, and a block-wise writer beat its one-by-one head on its own test, in a unit it has not named.
The owner ruled at about 10:40: our run is neither stopped nor patched live because of a result that is not yet
proven; we wait; the trainer, which takes live changes, is patched or redirected when a finding arrives with a
high delta. Hermes Chintak posted our side in two parts, #543 and #544, read back identical: the run, the ladder,
the decision, and five questions (the unit, the blind floor, the frozen states and the hidden block, equal
training steps, our 768 exam pages in our unit). A read-only look at the room is armed for 18:40.
Nothing of their code is on GitHub or in the shared folder: our repositories hold only our branches, with no
fork and no pull request, and the write invitation of 30 November to the collaborator's account was never
accepted. A watch that costs no credits (`a7c26c1d458d`, every 30 minutes, a script and no agent) speaks into
the owner's chat only when that changes.

## 6. How to read the run

One tool, and no other:

```
uv run python scripts/codec_v2_progress.py --printer
```

It prints the flags first, then the step, the phase, the needle, the pace and the road ahead. Its pace is read
from the trainer's own stamped lines, the exam's and the checkpoint's seconds included. Only the lines after the
last launch count: the dead minutes of a relaunch are never read as training time, and for its first window or two
the pace says it is not read.

The owner, 13 December, 11:15: "Some levels are going up, some levels are in the middle are going down,
other middle layers are going up. What is happening?" Two parameters answer that from the same exam rows:

```
uv run python scripts/codec_v2_progress.py --printer --levels 40                         # every level over the last 40 exams
uv run python scripts/codec_v2_progress.py --printer --levels 1000 --levels-plot out.svg  # the whole run, as one drawing
```

A level is UP or DOWN only when the change of its typical value (the mean of its last third of the window
against the mean of its first third) is more than three times what its own wobble would shift it by chance,
widened when the level walks. Everything else is FLAT, however its last jump looks. The page also says how
many codes a level's reading rests on: levels 1, 2 and 6 rest on 48 codes, so one code is 2.08 points; that
is the up and down the eye sees on the dashboard. Read on 13 December at 11:39 (204 exams, step 0 to
20,100): over the whole run 29 levels up (2 to 18, and small ones among 22 to 35) and none down; over the
last 40 exams (step 16,200 on) 48 flat, none up, none down. The drawings are
`docs/research/LEVELS_WHOLE_RUN_2026-12-13.svg` and `docs/research/LEVELS_LAST_40_EXAMS_2026-12-13.svg`
(opened in the owner's Firefox at 11:42). Rule: believe a level that moves in more than one window; a lone
mover at the edge of its bar is chance, since 48 levels are judged at once. Tests are in
`tests/test_codec_v2_progress.py`; wrong copies m18 to m20 in `tests/mutation_check.py`.

The dashboard is MLflow at `http://127.0.0.1:5020`, experiment 19, `chintak.printer`. The live run is
`bd0f50a9ee984629ace53208be94d32b`. The first launch of the night, `bb37ff6d602b`, is marked KILLED with the
reason. The page was opened in the owner's Firefox on the run's own model-metrics tab.

## 7. The wake-ups armed

| job | when | what it costs |
|---|---|---|
| `printer week watchdog` (`5643c56caea0`) | every 15 minutes | nothing: a script, no agent |
| `printer week one hour check` (`e04fd655293f`) | 13 Dec, 02:26 | one small turn, read only |
| `printer: first clocked checkpoint` (`738f32fa8348`) | 13 Dec, 03:33, once | one small turn, read only |
| `printer week daily brief` (`914ee8d87c60`) | every day, 08:05 | one small turn |
| `printer week the switch to A` (`e5a711fe84ce`) | 15 Dec, 21:30 | one small turn |
| `printer week the end` (`f7a1703d538a`) | 19 Dec, 22:00 | one turn; it fills section 9 |
| `printer week: did the room answer` (`e74b528a5bce`) | 13 Dec, 08:40, once, done | one small turn, read only |
| `printer week: did the room answer 2` (`c6a5863b47d6`) | 13 Dec, 18:40, once | one small turn, read only |
| `printer week: the verdict at eighteen hours` (`995f31fbcd38`) | 13 Dec, 18:50, once | one small turn, read only |

All nine deliver into the owner's chat and nowhere else. No other channel is connected on this machine: a test
line sent to `all` at 01:34 and to `telegram` at 01:37 both resolved to no target, while the jobs looked armed
in the scheduler's list. A third test line, sent on the chat's road at 01:42, arrived. So the watchdog's lines
appear in the chat at the owner's next turn, or when he reopens it; they are not a push to a phone.
Evidence: `~/.hermes/cron/executions.db`, the scheduler's own record of every run.

## 8. How to stop it, and how to let it go on

Stop it by the guard and never by the service alone:

```
bash scripts/printer_launch.sh stop
```

That writes STOP and stops the service; the nurse holds from then on. To let it go on from its checkpoint:

```
rm runs/printer/week_b_then_a/STOP && bash scripts/printer_launch.sh
```

## 9. PLACEHOLDER: the week's curve

This section is filled by the wake-up `printer week the end`, from the reading page's own output.
Until then it holds nothing.

## 10. What is not done

1. A training signal that arrives as a small program dropped in a folder is not built. Its shape is the
   owner's to say.
2. Only one feeder exists, the local pages. The other three are switches without feeders.
3. A smoke with a deliberately broken edit has been proven on the processor and in tests, not on the card.
4. The alarm ladder is at work since 05:36 on 13 December, the needle being flat: its first fix, twice the
   learning rate, is in since step 12,600; three fixes follow, one every twenty windows; a stop is the last
   resort, by the owner's cascade ruling of 12 December. On 13 December the owner ruled that the other side's
   unproven result is no reason to stop the run or to patch it live (section 5). One flaw is seen and not
   touched: after a brief rise the ladder starts over at its first fix, which is already in place, and spends
   its watch on nothing new.
5. The old weight files under `runs/` were removed on 13 December at 02:18, on the owner's word ("Okay to clean
   them up no problem"): 38 files, 27.7 GB, each by its path (the list is
   `evidence/printer_week_2026-12-13/cleanup_removed_2026-12-13.txt`). Six weight files stay, about 6 GB: this run's
   checkpoint, the codebook release v2.0, the writer's own checkpoint, and three code caches a trainer reads (the
   nib night's small code-targets file stays too: data, not weights). The old nib
   diagnostics (`scripts/diagnose_*.py` and their kin) load caches that are gone now: rebuild one first with
   `scripts/preflight_g1c.py` or `scripts/g1c_nib_train.py` before rerunning such a script.
6. A stop by the guard's `stop` word does not save a checkpoint first: it costs up to the hour, like a cut. The
   codebook's trainer saved on a stop as well (5 December); the printer does not yet.
7. The level reading (section 6) was built on 13 December at 11:40 on the owner's question. What it says of
   the run so far: the early rise of levels 2 to 18 is real and happened in the first part of the run; over
   the last 40 exams (step 16,200 to 20,100) no level moved beyond its own jumping. The needle agrees: flat.
8. The second phase is to mean the own codes lesson (the owner, 13 December, about 16:30: "B with scales and
   tests"), not the paper's random corruption. Why: Check 4 of 10 December fell on random codes under the
   taught level (free writing 21.29 to 19.21 in 3,000 steps), and Check 7 of 11 December, the own codes
   lesson on the older writer, was never shown to work or to fail. The lesson is built and tested on the
   processor (`docs/design/OWN_LESSON_PRINTER_2026-12-13.md`), off by default, and corrected the same
   evening on the owner's word: it is the exam done slowly with the answer marked, coarse first, asking
   only the levels up to a ceiling (`own_upto`). Its first shape, which asked mostly the upper levels with
   the truth still under them, was never switched on. With its share at zero the lesson is the old one,
   digit for digit on the real geometry. It went live by the owner's word on 13 December at 21:04:32 IST. The
   run was cut by hand at 20:48:43 (about 700 steps lost, the owner's allowance). The card's one test
   passed in a minute on a copy of the saved point. The door said `refused: nothing` to the live file.
   The run started again at 21:00:44 from step 36,400, after ten minutes of cooling. The first phase's
   budget was cut to 36,400, so it ended at 36,500 and `sketch-paper` entered: own lessons 0.125 of the
   micro-batches, asking the levels 1 to 10 (`own_upto` 10, the owner's number; where the first ceiling
   sits is measured in section 4 of the design note), corruption 0.1/0.0 kept, the ladder's doubled
   learning rate carried. First window: asked 12.5 of 100, served 14.0. So the third phase (A) begins
   on 15 December some hours earlier than planned, if the first window's pace holds (173 seconds a
   hundred steps, against 192 before). The reading rule is section 8 of the design note: the levels 2 to
   the ceiling, harm above it. Two read only looks are armed, 13 December 23:25 and 14 December 03:15.
   Read what is live from `gym.toml` with `gym.overlay.json`, never from the changes file. The power cut
   of about 16:36 cost about four minutes: the guard
   relaunched at 16:40:16 from step 29,500, and the resumed exam was the pre-cut one to the last digit.

## 11. The trend in MLflow: one training, one run, one line (14 December, the owner's "two lies")

The owner's words of 14 December: the configurations are updating and the graph shows a lie that they are
not; the trends change and new graphs are drawn for them, and that is a lie too. The cause was measured on a
copy of the database (11:16): every launch opened a NEW run of the same name, so the week read as six runs,
five never closed; the fifteen settings the owner changed by hand stood on no chart; the rate in use was
written nowhere. The plan is `docs/design/MLFLOW_ONE_TRAINING_2026-12-14.md`. This is step 1, the trainer.

**What the trainer now does with its trend** (`scripts/writer_exp/printer_track.py`, wired in
`printer_train.py`; the tests are `tests/test_printer_track.py`, the catalogue of ways a line can lie):

- ONE run, reopened by its id. The id lives in the run folder (`mlflow_run.json`), written whole (beside,
  flushed, renamed over). A relaunch finds it, checks that the run is alive and belongs to this experiment,
  and continues the same line. A missing, unreadable, lying or deleted id opens a new run and says why.
- A lock beside the id file (`mlflow.lock`). A second trainer on the same folder stays out of the run and
  says so. The lock dies with the process: a power cut, a kill, the nurse's stop all leave it free, and the
  run stays IN PROGRESS (the owner's law of the sixth: a pause is not a finish). Only a run that ends by
  DONE is closed.
- Every setting the owner can change by hand rides IN the window's row, as a number, at the step it changed:
  `cfg.lr` (the rate a step actually ran at), `cfg.lr_scale`, `cfg.alpha`, `cfg.top_level`, `cfg.own_share`,
  `cfg.own_upto`, `cfg.corruption_hi`, `cfg.corruption_lo`, `cfg.phase`, `cfg.version` (one a taken change),
  `cfg.relaunch` (the count of launches, this one included), `cfg.steps_ceiling`. On the page each is a
  staircase under the needle, so a trend is read against what changed and when. A None or a non-finite
  number leaves its key out: never a zero on the line.
- Three tags carry the words: `phases` (each phase with its steps), `changes` (the door's own words, newest
  last, a refusal marked REFUSED, cut to 5,000 characters with the newest kept), `launches` (one line a
  launch: the time, the step resumed from, the code, the ceiling). The parameters of the FIRST launch stay
  as they were: MLflow refuses a changed parameter inside a run, so a relaunch's changes ride in `launches`.
- The tracking may never stop or slow the training. A guard sits in front of the store: a write the store
  refuses is counted and costs nothing more (the next window asks once more, so a store that comes back is
  picked up without a relaunch); a write that WAITS is counted, and after three bad writes in a row the
  guard turns itself off for the rest of the launch and says once that the training goes on. Tags ride only
  behind a write that succeeded. It says twice at most. The row is written to `rows.jsonl` first, so the
  witness is whole whatever the store does.
- Where a run lands: `chintak.printer` only for a folder under `runs/printer`; anything else (a smoke, a
  probe by hand) lands in `chintak.smoke`, and a smoke carries tracking only when the environment names its
  own database (`PRINTER_TRACK_DB=<a sqlite path>`). Without it the smoke is without tracking, as before.

**How to read the line after the next relaunch:** one run named `printer.week_b_then_a`; the needle
(`sketch_codes_right_percent`) from the relaunch's step onward; the `cfg.*` staircases beside it; the tags
for the words. Until step 2 (the past merged once) the six older runs are still there, untouched: the week
before the relaunch is read from `rows.jsonl` through `scripts/codec_v2_progress.py --printer`, as before.

**What this step does NOT do:** the past is not merged (step 2, `merge_printer_runs.py`, with one relaunch
after a save); the tool does not yet read the database (step 3); the drawing with bands is not built
(step 4). The live run was not touched by this change: it picks the new trainer up at its next relaunch.
