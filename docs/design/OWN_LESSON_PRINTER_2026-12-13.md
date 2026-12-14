# The own codes lesson on the printer

13 December 2026. Built on the processor while the week's run went on, off by default.
The owner's decision that day, about 16:30: "B with scales and tests". The branch is `own-lesson`.
Corrected the same evening, about seven, on the owner's word. The first shape is kept below, in section
3, because a wrong shape that is written down is not tried a third time.

## 1. The question

The lesson and the exam disagree. In the lesson the printer is shown the teacher's true codes for every
level below the one it is asked for, with a little of the paper's corruption. In the exam it is shown
nothing of the kind: it writes the hole's codes level by level, and its own codes, right or wrong, are
what the next level reads. So the printer is taught on one kind of input and examined on another. In the
exam's walk 6 to 10 of its own 10 fine codes are wrong, and the lesson never once showed it an input
like that.

## 2. What the record already said

Two earlier attempts, read before anything was built (the owner, 11 December: the literature before the
build; 13 December: "find out why that did not work and do not repeat the same mistake").

**Check 4, 10 December, random noise. FAILED.** The paper's corruption put RANDOM codes under the taught
level on a clean taught writer, switched on at step 10,000 and run 3,000 steps. Free writing went
21.29, 20.35, 19.66, 19.21. Level 32 taught with the truth fell from 49.4 to 38.7. The lesson taught the
writer to trust the codes under it less. Evidence: `docs/handoff/evidence_2026-12-11/noise.page.txt`.
The paper's own words on it (Appendix F.3): "excessive corruption weakens the conditioning signal"; its
proof is a model trained WITH the corruption from the start; and it names, as untried, "corruption based
on the model's actual errors".

**Check 7, 11 December, own codes on the older writer. NEVER SHOWN TO WORK, NOR TO FAIL.** It ran 500
steps, read free writing 21.29 to 23.19, a gain of 0.77 against a bar of 3, and was stopped by the
owner's word at 15:45. Four faults in its build:

1. its launch line carried no judge setting, so the leg ran 48 minutes blind and was read afterwards;
2. two changes went in together, own codes and a reward term, so neither could be credited;
3. two roads computed the own codes and disagreed over near ties that flip with batch shape: 19 codes
   of 100 moved because the batch held 4 pages instead of 1;
4. the reward's weight was not saved in the checkpoint.

And one in its design: `FIRST = 28`. The own codes began at level 28; the levels 1 to 27 were handed
the truth every time.

Evidence: `docs/chronicle/018-the-nineteen-were-batch-shape-and-the-leg-ran-blind.md`,
`docs/design/OWN_CODES_PLAN_2026-12-11.md`.

So the thing that failed is random noise. The thing that was tried on own codes was weak once, in a
flawed build, and never run longer. That is what this lesson does differently, rule by rule.

## 3. The first shape, and why it was wrong

The first shape (pull request 1, merged at 18:21) put the own codes at the bottom and the truth in the
middle. In a drawn micro-batch the generator wrote the levels 1 to d itself, and the lesson asked for
every level above d. Each asked level read its own codes from 1 to d, and the TRUE codes from d + 1 up
to itself. The depth d was drawn flat.

The owner read it and said, about seven:

"Are you repeating the same mistake? Are you not simulating the inference time compute or steps during
training time?"

"Its own code will be mostly wrong at the fine levels because the course levels are already wrong. You
cannot build on SA build a whole castle on sand. If the fundamentals are wrong, the fine codes will be
for obviously wrong. First, the course codes have to be right, then the fine codes will be right."

He was right, and the first shape's own numbers say it. A level was asked whenever d lay below it, so
the asked levels were mostly the upper ones. Counted for a share of 0.125, a level's own lessons against
all its lessons:

- level 32: one lesson in eight;
- level 18: one in about fourteen;
- level 2: one in about two hundred and twenty.

And no asked level stood on all its own codes: the truth sat right under it. That is not the exam. The
lesson of 11 December handed the truth to the bottom 27 levels; the first shape handed it to the middle.
Neither made the foundation stand on its own.

## 4. The lesson, corrected: the exam done slowly, with the answer marked

Two settings in the gym's file, under the signal:

```toml
[signals.ce_codes]
own_share = 0.125      # the share of micro-batches taught on the generator's OWN codes. Not written: 0.
own_upto = 10          # the ceiling: the last level an own lesson asks. Not written: 0.
```

Where the first ceiling sits is the owner's number. Two things were measured for it on 13 December.

In the exam, at step 36,500, of 100 codes right when the printer stands on its own codes: floors 1 to
10 about 32 (floor 2: 50, floor 10: 32), floors 11 to 18 about 15 (floor 12: 19, floor 16: 12, floor 18:
9), floors 19 to 26 about 3, floors 27 to 32 about 2. The reading steps down once between floor 10 and
floor 12, and falls off between floor 18 and floor 19.

In an own lesson every code weighs the same (the file's alpha is 0), so the ceiling also decides where
the new lesson's weight goes. In the exam's hole, with the ceiling at 10, all 100 of its codes fall on
floors that read about 3 in 10. With the ceiling at 18, 25 fall on floors 1 to 10, 24 on floors 11 to
14, and 51 on floors 15 to 18, which read 9 to 13 of 100. With the ceiling at 32, 72 of its 100 codes
fall on floors that read 2 of 100, and under 6 on floors 1 to 18: the plain class's own imbalance,
copied into the new lesson.

So the first ceiling is advised at 10, the firm ground only. It rises, by the owner's word, when the
floors under it stand right in the exam: then 18, then further. The ceiling at 18 at once is the
owner's to choose, knowing that half of that lesson would stand on floors at about one in ten. A
ceiling of 48 is refused in this phase: the lesson asks to level 32.

With the share at zero nothing changes anywhere: no generator is drawn, the lesson is the old one.

With a share above zero, every update draws one flag for each of its micro-batches. The draw is a pure
function of (seed, step, share, the count of micro-batches), from a generator of its own, so the same
run draws the same lessons and the corruption's draws never move. A micro-batch drawn False is taught as
before. One drawn True is an OWN lesson, in two halves:

1. First the generator writes, exactly as in the exam. By the exam's own function, `printer.walk`, call
   for call: soft or hard as the file says, in eval mode, no gradient, from level 1 up to one under the
   ceiling. Its own codes stand in the hole, the TRUE codes everywhere else. Nothing is corrupted.
2. Then the lesson asks for the levels 1 to the ceiling, and only those. Each asked level reads exactly
   what it read in the walk: its own codes below it in the hole, nothing handed. The labels are the
   teacher's true codes.

So it is the exam, done slowly, with the right code marked at every floor. And it is coarse first: the
levels above the ceiling are never asked on own codes while the ground under them is wrong. The ceiling
is one line in the file and is read at every window, so it rises without a restart, when the levels
under it come out right in the exam.

What is not in it: no reward term; no second road to the own codes; no change to the exam; no change to
the corruption of the plain lesson. One thing changed in the leg.

The door refuses, and never crashes: a share or a ceiling that is not a number, a negative ceiling, and
a share above zero with a ceiling under 2, which leaves no level with anything below it to stand on, or
above the lesson's last level.

## 5. Where each rule is a test

| Rule, from the record | The test that holds it |
|---|---|
| A share of zero draws nothing anywhere, so the old lesson stands bit for bit | `test_an_own_lesson_is_drawn_from_a_generator_of_its_own_and_a_share_of_zero_draws_nothing` (a stand in for the generator raises if it is called at share zero) |
| The same step draws the same flags; the share is served, one in eight over many steps | the same test |
| The share and the ceiling are readings of the file; the door refuses a word, a share out of range, a negative or broken ceiling, and a ceiling that leaves nothing to stand on or points past the lesson, without crashing | `test_the_own_share_and_its_ceiling_are_readings_and_the_door_can_refuse_them`, and the door's own `validate` |
| Only the levels under the ceiling are asked | `test_an_own_lesson_asks_the_levels_under_its_ceiling_and_the_plain_lesson_asks_every_level` |
| ONE walk, the exam's own, from level 1, in eval mode, over the true codes; every level under the ceiling asked over exactly what it read there; the model back in its mode, whatever happens; a plain micro-batch walks not at all | `test_a_micro_batch_on_its_own_codes_is_the_exam_with_the_answer_marked` |
| The walk hands back what each level read, in the walk's order, and last what the level after would read | `test_the_walk_hands_back_what_each_level_read` |
| The share is in every row, asked and served | `test_a_row_holds_the_own_lesson_s_asked_and_served_shares` |

The first judge rule of Check 7 needs no test here: the exam runs every 100 steps in the trainer's own
loop, and the own lesson does not touch that loop's exam.

Each rule is also a wrong copy in `tests/mutation_check.py`: m21 (drawn at a share of zero), m22 (the
ceiling forgotten), m23 (the model left in the walk's mode), m24 (the asked levels reading the teacher's
codes below), m27 (a walk that hands each level the teacher's input).

## 6. What was measured, on the processor, on 13 December

- Tests of the corrected shape: the printer's four files and the reading page, 114 passed. The door's
  own tests and the phases: 26 passed.
- Three slips found by running the new tests against themselves, before any run: a shape compared
  against a level the small model does not have; one message written with a colon the door does not
  print; one forward the test itself caused. All three were in the tests. None in the code.
- The wrong copies, first run: 26 of 27 caught. The one that got away was a copy that could not load:
  its line was replaced by one that left the next line indented under nothing. The same slip as in the
  afternoon (m23), and the same rule: a copy that cannot load proves nothing. Mended, and the harness
  itself now refuses to start on any wrong copy that cannot load. Second run: the unbroken copy 114
  passed, then 27 of 27 caught. Third run, with that guard in place: the same.
- The printer's adversarial tests, which drive the door and the loop with edited files: 29 passed.
  Three of them launch the trainer as a program and look for the codebook in the folder's own
  `runs/`; the branch folder has it by a link, read only, with the three cache files linked the
  same way (the trainer only writes a cache file that is missing, and by rename).
- Three smokes, run one after another (a small printer of 50,928 parameters on the real geometry: the
  codebook v2.0, 6,000 training pages, 48 judge pages; 12 steps each):
  - OFF, the new code: the needle 0.602 at step 0 and at step 12, the hole's tokens 1.383, the loss
    13.942191527021018 at step 12, and one batch before any step 14.203188641866047;
  - OFF, the old code on main (`20d6f24`), the same evening: the same four numbers. Of every key in
    the rows only the three that hold seconds differ.
  - OFF, the old code before pull request 1 (`e2f2738`), the afternoon: the same four numbers.
  - ON, a share of 0.5 and a ceiling of 3, the lesson asking to level 4: the run said "own lessons 0.5
    of the micro-batches, asking the levels 1 to 3"; its row held asked 50.0 and served 66.67, which
    is 8 of the 12 micro-batches; the loss 16.18047081600423 at step 12 against 13.94 with the
    lesson off, an own lesson being a harder lesson; the exam the same as off, 0.602 and 1.383; the
    pace 7.43 against 8.26 pages a second.
- A wrong test, caught by its first number: the first smoke of the evening ran the full size printer
  (85,581,360 parameters, width 768, twelve layers) because its launch line lacked the afternoon's
  switches for the small model, and its first batch read 15.148567008972169. Stopped; the launch
  record compared with the afternoon's, field by field; run again right. It had also run beside the
  wrong copies check, which filled the machine's memory: 935,401 page faults in one smoke. The two
  now run one after another.

## 7. How it goes live

Not from here. Only by the runbook in `~/.hermes/plans/2026-12-13_164717-printer-own-lesson-and-scale.md`,
Part E, by the owner's word. The order in that runbook matters: the running trainer holds the old code,
so it is stopped first, then the gym file is edited, then it is launched. The other way round the old
code meets a setting it does not know and stops the run. The phase's set carries both lines,
`"signals.ce_codes.own_share"` and `"signals.ce_codes.own_upto"`.

## 8. The reading rule of the leg, written before any number

- THE FORCING, from 14 December 09:26 (the owner: "hold to the weight line of first 18 levels and force
  it to learn there only", "one or two more days", "only the double learning rate has to be loaded", then
  "slowly unlock one level at a time"): the class asks floors 1 to 18 only, the weight line stays, the
  learning rate is doubled by hand, the alarm ladder is tell only. The forced band is floors 2 to 18.
  The direction is read on that band by the tool's verdicts over the rows of the forcing (those whose
  `asked_top_level` is 18) and over the last 175 exams (about two and a half hours at a window of 51 s).
  Floors 19 to 48 are not taught and are expected to read lower: that is not harm.
- The unlock rule, PROPOSED and not yet the owner's: ready to unlock ONE level when at least half of
  floors 2 to 18 are UP since the forcing began, none is DOWN, and the band has settled (no floor of the
  band UP or DOWN over the last 175 exams). The owner's word unlocks.
- During the forcing, HARM means the forced band itself falling: at least two of floors 2 to 18 DOWN by
  the tool's own verdict in two of three windows. Then the own lesson goes off (its share to 0.0 in the
  entered phase's table) and the class forcing stays.
- The yardstick is the owner's (13 December, about 21:55): "the scale of learning can be less the direction
  has to satisfy"; "not learning in 1 hour is okk not learning in 2.5 or more is a signal". A small rise
  counts. The direction is read on floors 2 to the ceiling, by the tool's verdicts over the exams since the
  switch: LEARNING when no floor is DOWN, or more are UP than DOWN. NOT LEARNING when two or more are DOWN,
  or none is UP and at least one is DOWN.
- He also ruled: "let it run till the switch point and if it does not change significantly anyways we need
  to trigger the second fix". So the alarm ladder's second fix (alpha 1, every level the same weight in
  class) is NOT held back to keep the leg single-change. If the alarm stays quiet by a lucky wobble of the
  needle and the direction is not learning, the look applies that fix by hand, through the door.
- After a cut the row file keeps the rows of the thrown away steps. The rows of a phase are those after the
  first row that carries the phase's mark; never draw a window by step number alone.
- The start: the levels 2 to the ceiling as the tool reads them at the switch. On 13 December at step
  36,500, in the exam: floor 2 at 50 of 100 and floor 10 at 32, with floors 3 to 8 near 30.
- Read with the one tool only: `uv run python scripts/codec_v2_progress.py --printer --levels 60`, and
  the windows of 40 beside it.
- ALIVE: at least three of the levels 2 to the ceiling UP by the tool's own rule in two of three
  windows, within six hours of the switch (about 5,600 steps). Then the leg runs on.
- HARM: at least two of the levels ABOVE the ceiling DOWN by the tool's own rule in two of three
  windows. That is the lesson of 10 December arriving: the printer learning to trust the codes under it
  less. Roll back at once (the share to 0.0, in the entered phase's table), and tell the owner.
- The needle is expected to move LITTLE while the ceiling is low: three quarters of it is levels 27 to
  32, which this leg does not ask on own codes. A flat needle alone is not a failure.
- WEAK: one or two coarse levels up, or a move in one window only. The owner decides: keep it, or raise
  the share to 0.25, one change, by the file.
- FLAT for six hours: this share of own lessons does not move the coarse levels. Tell the owner. Touch
  nothing.
- The ceiling rises, by the owner's word, when the levels under it stand right in the exam.
- Expected, and not a fault: the lesson's loss rises a little at the switch, because an own lesson is a
  harder lesson; and the served share wobbles round 12.5 in a window, a window being about a hundred
  micro-batches.

## 9. What is not claimed

That it works. Nothing here has been run for more than twelve steps. Check 7 read 1.9 in 500 steps on a
smaller model and was never run longer. The leg's reading, by the rule above, is the only thing that can
say it.
