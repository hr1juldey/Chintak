# One training, one line: how the printer's run is kept in MLflow

A plan for the owner's ruling. Written 14 December 2026, 11:20, while the week's run goes on. Nothing in it
changes the lesson, the ladder or any number of the training.

## 0. The owner's words

"the graph is showing a lie that it is not updating. The trends are changing, but as the trends change the
new graphs are being drawn. So, that is also a form of lie. So, we have to figure out how to work with it
without lying" (14 December, 11:05).

"ML flow itself is innocent ... whenever the experiment is stopped or cut, it will register the resume as a
new run not the continuation of the old run ... the old trend cannot be seen ... the whole trend cannot be
seen from 0 to whatever step it is ... we cannot make decisions on the learning and its trajectories ...
The best would be you get everything from ML Flow's DB" (14 December, 11:10).

"plan how to visualize the whole experiment in ML flow properly without breaking it into runs and also not
misattributing the changes because there are phases those phases have to be different in some way but it is
a continuous run with changes in between" (14 December, 11:12).

## 1. What is true today, from the database (14 December, 11:16)

Experiment 19, `chintak.printer`. The week's training lies in it as six runs of one name,
`printer.week_b_then_a`:

| the run  | began          | its state in the database | the needle's steps | points | the code |
|----------|----------------|---------------------------|--------------------|--------|----------|
| bb37ff6d | 13 Dec 00:38   | KILLED                    | 0 to 500           | 6      | 6c30c64  |
| bd0f50a9 | 13 Dec 01:23   | RUNNING (never closed)    | 500 to 2,500       | 21     | 0a1c02b  |
| 37114ec0 | 13 Dec 02:29   | RUNNING (never closed)    | 2,500 to 29,600    | 272    | 059b849  |
| f2447fc8 | 13 Dec 16:41   | RUNNING (never closed)    | 29,500 to 37,000   | 76     | e2f2738  |
| d1d32bac | 13 Dec 21:01   | RUNNING (never closed)    | 36,400 to 74,100   | 378    | fb49c57  |
| 20c12c75 | 14 Dec 11:03   | RUNNING                   | 74,100 to 75,500   | 15     | 2f4f610  |

- The cause is one line of the trainer: `run = mlflow.start_run(run_name=f"printer.{S.run}")`. Every launch
  opens a new run. The id of the newest is written to `mlflow_run.json`; the older ids stay only in the
  database.
- Five runs say RUNNING though nothing writes to them: a relaunch kills the process, and nothing ends the run.
- Each resume step is written twice (2,500; 29,500; 36,400; 74,100): once by the run that was cut, once by
  the one that resumed.
- Steps 36,500 to 37,000 were trained twice, by two different lessons: the old lesson's points (thrown away
  by the cut of 13 December, 20:48) and the new lesson's points lie side by side under the same step.
- A live change of the configuration leaves nothing in the database. `gym_changes.jsonl` holds fifteen
  accepted entries for this run: seven by hand (steps 46,200; 62,900; 63,800; 65,900; 66,500; 70,400; 75,300),
  two by the phases (0; 36,500), one by the alarm that doubled the rate (12,600), five empty marks of the
  alarm. Not one of them is on any chart.
- The learning rate in use is written nowhere: not in the database (the parameter `lr` is the launch number,
  the base of the curve), not in the rows.
- The parameters of a run are written once and cannot change inside a run. So the configuration cannot travel
  as parameters. It has to travel as numbers on the step line, and as words in tags.

## 2. The two lies, named

1. THE UNSEEN CHANGE. A line is drawn across a change of the configuration as if nothing had happened. The
   reader attributes to one setting what belonged to another.
2. THE CUT TRUTH. One training is drawn as many pieces. Each piece is honest. The whole, which is what a
   decision needs, is nowhere.

## 3. What the design must satisfy

- P1. One training is one run and one line, from step 0 to now.
- P2. Every change of the live configuration is a point on that line, at its exact step.
- P3. A phase is seen on the line, and told from another phase, without cutting the line.
- P4. Nothing is deleted. A superseded point is covered and marked, never removed.
- P5. A reading says which configuration it spans. No reading straddles a change in silence.
- P6. Decisions are read from the database. The rows file stays as a second witness. If the two disagree,
  that is a flag by itself.

## 4. The design

### 4.1 One run, reopened

The trainer reads `mlflow_run.json`. If it holds an id that exists in the experiment, it opens that run by
its id (`start_run(run_id=...)`) and goes on logging at the step it resumed from. If the file is missing or
the id is not in the database, it opens a new run and says so in its log. The name stays
`printer.<the run's folder>`. The run's state is RUNNING for as long as the training lives; it is ended only
when the trainer ends by itself (DONE).

### 4.2 What is written, and under what name

Every metric gets a prefix, so that the page's filter box works as a filing cabinet: typing `cfg.` shows only
the configuration, `exam.level12.` one floor, `class.` the lesson with the truth under it.

| prefix      | what                                                             |
|-------------|------------------------------------------------------------------|
| `loss.`     | the loss on codes, the loss on tokens                            |
| `exam.`     | the needle, the hole's tokens, whole holes exact, and each floor: `exam.level<k>.right` |
| `class.`    | each floor's reading in the lesson, the truth under it           |
| `own.`      | the own lesson: asked and served                                 |
| `beam.`     | the alarms' flags                                                |
| `pace.`     | pages a second, seconds a window, the card's memory              |
| `cfg.`      | the configuration in use, see 4.3                                |

### 4.3 The configuration as a line

At every window's end, AND at once at the step where the door accepts a change, the trainer writes:

| the metric            | its value                                                      |
|-----------------------|----------------------------------------------------------------|
| `cfg.lr`              | the learning rate actually in use in the first group, after the curve and the factor |
| `cfg.lr_scale`        | the factor of the file (2 today)                               |
| `cfg.alpha`           | the weight line (1 today)                                      |
| `cfg.top_level`       | the last floor the class asks (18 today)                       |
| `cfg.own_share`       | the own lesson's share (0.25 today)                            |
| `cfg.own_upto`        | the last floor the own lesson asks (10 today)                  |
| `cfg.corruption_hi`   | the noise at level 1                                           |
| `cfg.corruption_lo`   | the noise at the last level                                    |
| `cfg.phase`           | the phase's number (1 today)                                   |
| `cfg.version`         | the configuration's version: it rises by one at EVERY accepted change |
| `cfg.relaunch`        | it rises by one at every launch                                |
| `cfg.steps_ceiling`   | the ceiling the run was launched with                          |

On a chart these are staircases. The needle and `cfg.top_level` on one picture show the forcing of floors
1 to 18 as a drop of the staircase at step 62,900, exactly where the needle changes its mind. A line can no
longer cross a change unseen.

### 4.4 The phases, different without a cut

- On the line: `cfg.phase` is a staircase, one step per phase.
- In words on the run: a tag `phases` that names them with their steps
  ("0 sketch-clean, steps 0 to 36,400; 1 sketch-paper, from 36,500; 2 whole-paper, ..."), rewritten at each
  change of phase.
- A tag `changes` holds the changelog in words, one line a change, in the door's own order: the step, what
  changed, from what to what, by whose word. It is rebuilt from `gym_changes.jsonl` at each launch and at
  each accepted change. Tags may be rewritten; parameters may not: that is why the words go there.
- In the tool's drawing (4.6): a band a phase, its name on it, and a mark with a label at every change.

### 4.5 A relaunch, on the line

`cfg.relaunch` steps up at the step of the resume, and the tag `launches` lists them ("13 Dec 21:00:44, from
36,400, code fb49c57, ceiling 181,500; 14 Dec 11:03:39, from 74,100, code 2f4f610, ceiling 30,000,000").
Where a cut threw steps away and the line went back, the mark says so.

### 4.6 The drawing for the eye

MLflow's own page draws no bands. The tool's drawing does: `codec_v2_progress.py --printer --levels-plot`
gets the phases as bands with their names, every accepted change as an upright mark with a short label, and
the configuration's staircases in a low panel under the floors. The whole trend, from step 0, on one page.

## 5. The past: merged once

The six pieces are merged into one run, by a script with tests, on a copy first, then for real in the gap of
a relaunch (the trainer stopped, so nothing else writes).

- The order is the wall clock: the pieces in the order they began.
- For a metric and a step written by more than one piece, the LATER piece wins. That is the truth of what
  the model lived: steps 36,500 to 37,000 show the new lesson, which is the branch the training took; the
  old lesson's points remain in their own run, untouched.
- No point is lost: every point of the six pieces is either in the merged run or covered by a later piece's
  point at the same step. The test counts both sides.
- The six pieces stay. Each is tagged `merged_into <the one run's id>`; the five that say RUNNING are ended
  (FINISHED, with their last time), so that the page shows one run that runs.
- The past's configuration lines are rebuilt only as far as the records go: the phase from the rows, the
  asked top floor from the rows, the rest from `gym_changes.jsonl`. What was never recorded, such as the
  learning rate in use before today, is NOT written. A missing number stays missing, never a zero.
- Running the merge a second time changes nothing. That is a test.

## 6. The reading side

- The tool reads the database: `codec_v2_progress.py --printer --source mlflow` becomes the usual way;
  `--source rows` stays, and `--check` compares the two on one window and prints every difference. One
  tool, as the owner ruled; these are parameters of it, each with a test.
- Every reading says what it spans: "this window covers configuration versions 7 to 10; the changes fell at
  steps 36,500; 48,600; 62,900; 65,900; 75,300". And a window can be cut to a version: `--since-change 9`
  reads only what was trained under the ninth configuration and later. That is P5: no reading attributes to
  one setting what another did.
- The verdicts (a floor UP or DOWN only beyond its own wobble) do not change. They stop being computed
  across a change unless the reader says so.

## 7. What MLflow does not do, said plainly

- Its page draws no shaded bands. The bands are ours (4.6).
- Parameters cannot change inside a run. The configuration travels as metrics and tags (4.3, 4.4).
- The step axis goes back after a cut. The design keeps the step (it is the unit of every budget and of the
  checkpoint) and marks every going back (4.5). The reader who wants time can switch the page's axis to
  wall clock: the merged line is then strictly in order.

## 8. The tests, written before the code

- T1. Two launches in a temporary tracking store: one run id, the steps continue, the name is one.
- T2. A missing or unknown id: a new run, and the log says so in one line.
- T3. An accepted change writes the `cfg.` numbers at the step of the change, not a window later.
- T4. Between two changes every `cfg.` number is the same from window to window (a staircase, not a noise).
- T5. The merge: no point lost; the later piece wins; a second run changes nothing; the old pieces keep all
  their points and gain only a tag and an end.
- T6. The tool from the database and the tool from the rows agree on one window; an adversarial copy plants
  one difference and the tool must FLAG it, never smooth it.
- T7. Each of these has a wrong copy in `tests/mutation_check.py` that must fail.
- Smoke with `--mlflow` off must keep working: the tracking is never a reason for a training to stop. A
  failure to write a metric is logged and the training goes on.

## 9. The order of work, each step a pull request with its tests

1. The trainer: the run reopened by id, the `cfg.` numbers, the tags (T1 to T4, T7). It loads at one
   relaunch: a stop right after a save, a launch, about three minutes now that cooling is not a rule.
2. The merge of the six pieces (T5), done in the gap of that same relaunch, on the copy first.
3. The tool from the database, `--check`, `--since-change` (T6).
4. The drawing with bands and marks.

## 10. For the owner to decide

- A. One run, reopened by its id after every relaunch. Advice: yes.
- B. The past merged once, in the order the model lived it, the later piece winning, the old pieces tagged
  and never deleted. Advice: yes.
- C. The step kept as the axis, every going back marked. (The other way: wall clock time.) Advice: the step.
- D. The database is the source of decisions, the rows file the witness, any disagreement a flag. Advice: yes.
- E. Names with prefixes, so that `cfg.` shows the configuration alone. Advice: yes.
- F. When: after the curfew today, or tomorrow morning. Advice: the trainer step (1) tonight after 18:00,
  with its relaunch; the rest tomorrow.
