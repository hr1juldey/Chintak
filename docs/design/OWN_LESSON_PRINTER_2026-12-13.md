# The own codes lesson on the printer

13 December 2026. Built on the processor while the week's run went on, off by default.
The owner's decision that day, about 16:30: "B with scales and tests". The branch is `own-lesson`.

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

Evidence: `docs/chronicle/018-the-nineteen-were-batch-shape-and-the-leg-ran-blind.md`,
`docs/design/OWN_CODES_PLAN_2026-12-11.md`.

So the thing that failed is random noise. The thing that was tried on own codes was weak once, in a
flawed build, and never run longer. That is what this lesson does differently, rule by rule.

## 3. The lesson

One setting in the gym's file, under the signal:

```toml
[signals.ce_codes]
own_share = 0.125      # the share of micro-batches taught on the generator's OWN codes. Not written: 0.
```

With the share at zero nothing changes anywhere: no generator is drawn, the lesson is the old one.

With a share above zero, every update draws one depth for each of its micro-batches. The draw is a pure
function of (seed, step, share, the count of micro-batches, the last level asked), from a generator of
its own, so the same run draws the same lessons and the corruption's draws never move. A micro-batch
drawn at depth 0 is taught as before. One drawn at depth d is an OWN lesson, in two halves:

1. First the generator writes. By the exam's own function, `printer.walk`, call for call: soft or hard
   as the file says, in eval mode, no gradient, over the levels 1 to d of the hole. Its own codes stand
   in the hole, the conditioning codes everywhere else.
2. Then the lesson asks for the levels above d, and only those. What each asked level reads is built
   from the walk's own latent, which holds the generator's codes in the hole, by the same call the
   lesson always used to build a level's input (`printer.carry_inputs`). The labels stay the teacher's
   true codes.

What is not in it: no reward term; no second road to the own codes; no change to the exam; no change to
the corruption. One thing changed in the leg.

The depth is drawn flat between 1 and one below the last level asked. So level 1 is never asked in an
own lesson, and the fine levels mostly stand on many own levels below them. A different draw would be
another change, for another day.

## 4. Where each rule is a test

| Rule, from the record | The test that holds it |
|---|---|
| A share of zero draws nothing anywhere, so the old lesson stands bit for bit | `test_an_own_lesson_is_drawn_from_a_generator_of_its_own_and_a_share_of_zero_draws_nothing` (a stand in for the generator raises if it is called at share zero) |
| The same step draws the same depths; the share is served, one in eight over many steps | the same test |
| The share is a reading of the file, and the door refuses a word, a share out of range, and a share that leaves an own lesson nothing to ask, without crashing | `test_the_own_share_is_a_reading_and_the_door_can_refuse_it`, and the door's own `validate` |
| Only the levels above the walked ones are asked | `test_in_an_own_lesson_the_loss_is_asked_for_the_levels_above_the_walked_ones_only` |
| ONE walk, the exam's own, in eval mode; the model back in the mode it was in, whatever happens; at depth zero no walk at all | `test_a_micro_batch_on_its_own_codes_uses_the_exam_s_own_walk_in_eval_mode_and_asks_what_is_above` |
| The first asked level reads the walk's last input, and the levels after it read the conditioning over the walk's latent | `test_a_lesson_carried_on_from_the_walk_reads_what_the_walk_wrote` |
| The share is in every row, asked and served | `test_a_row_holds_the_own_lesson_s_asked_and_served_shares` |

The first judge rule of Check 7 needs no test here: the exam runs every 100 steps in the trainer's own
loop, and the own lesson does not touch that loop's exam.

Each rule is also a wrong copy in `tests/mutation_check.py`, m21 to m26, and each copy turns a named test
red.

## 5. What was measured, on the processor, on 13 December

- Tests: the printer's four files went from 47 passed to 56. The door's own tests and the phases: 26
  passed. The wrong copies check: its unbroken copy 114 passed, then 26 of 26 caught.
- A fault a test found before any run could: a file whose share was a word crashed the new check,
  because the older level check reads the same file first. Mended: the door says it and never crashes.
  A crash at a window of a run nobody watches is the one thing a door must never do.
- Three smokes on the real geometry (the codebook v2.0, 6,000 training pages, 48 judge pages), with a
  very small printer, 12 steps each, on the processor:
  - the lesson ON at a share of 0.5: the run said "own lessons 0.5 of the micro-batches"; its row held
    asked 50.0 and served 66.67, which is 8 of the 12 micro-batches;
  - the lesson OFF, the new code: one batch before any step read 14.203188641866047 nats a code; the
    rows read 0.602 at step 0 and 13.942191527021018 at step 12;
  - the lesson OFF, the old code on main (`e2f2738`): the same three numbers, digit for digit.

That last line is the whole of "off by default": a relaunch after a power cut loads the new code and
teaches the old lesson.

## 6. How it goes live

Not from here. Only by the runbook in `~/.hermes/plans/2026-12-13_164717-printer-own-lesson-and-scale.md`,
Part E, by the owner's word, at the boundary of the first phase. The order in that runbook matters: the
running trainer holds the old code, so it is stopped first, then the gym file is edited, then it is
launched. The other way round the old code meets a setting it does not know and stops the run.

## 7. The reading rule of the leg, written before any number

- The start: the needle at the last exam of the first phase. Near 3 of 100 on 13 December.
- Read with the one tool only: `uv run python scripts/codec_v2_progress.py --printer --levels 60`, and
  the windows of 40 beside it.
- ALIVE: at least three of levels 19 to 32 UP by the tool's own rule in two of three windows, within six
  hours of the phase's start (about 5,600 steps), and the hole's tokens rising with them. Then the leg
  runs its two days.
- WEAK: a rise of 1 to 3 points on the needle, or one level only. The owner decides: keep it, or raise
  the share to 0.25, one change, by the file.
- FLAT for six hours: this share of own lessons does not move the printer. Tell the owner. Touch nothing.
- Expected, and not a fault: the lesson's loss rises by a few tenths at the switch, because an own
  lesson is a harder lesson; and the served share wobbles round 12.5 in a window, a window being about
  a hundred micro-batches.

## 8. What is not claimed

That it works. Nothing here has been run for more than twelve steps. Check 7 read 1.9 in 500 steps on a
smaller model and was never run longer. The leg's reading, by the rule above, is the only thing that can
say it.
