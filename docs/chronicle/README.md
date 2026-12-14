# The Chintak Chronicle

An engineer's log from a small-compute ML research campaign: teaching a
64M-parameter edit-head to make real code edits, verified by real tests,
on a single RTX 3060.

**What this log is.** Every entry records what actually happened, with the
numbers that measured it and the commit that fixed it. Failures get the
most words, because failures are where the pipeline matured. Nothing here
is retconned — the ledger it cross-references
([`docs/research/FAILURE_LOG.md`](../research/FAILURE_LOG.md), F1–F31) was
written at fix time, not in hindsight.

**How to read it.** Plain words first: `PLAIN_WORDS.md` defines every term.
Each entry stands alone — written to be read in five minutes, carrying the
one lesson that cost a night or a week.

## Index

- **001 — The Copier** (2026-11-28/29): 11.5 GPU-hours training a model
  that learned to peek at the answers. How a free-decode probe caught it.
- **002 — Three Zeros** (2026-11-29): one day, two more silent failures —
  a trainer that dropped its instructions, and a metric that could never
  move. How both were found by refusing to accept a zero.
- **003 — The Machine That Never Stops** (2026-11-29, evening): the
  continuous prepare→consume→evaluate pipeline, the 3,945-repo discovery
  pool, and the campaign toward 200k episodes.
- **004 — The 454-Gigabyte Lesson** (2026-11-30, morning): the machine
  that never stopped, stopped the machine. 2,101 clones, 2,700:1
  scaffolding-to-product, a trainer killed by its own logging — and the
  five laws that make the disk disaster structurally impossible.
- **005 — The Day the Power Cut Twice** (2026-11-30, afternoon): two
  cuts, two restarts from step zero — a supervisor that never passed
  `--resume`, and a dead MLflow run impersonating a finished leg.
  Recovery is a code path, not a reflex.
- **006 — The Two Curves** (2026-12-01): one run, two metrics, two lives.
  Conditional accuracy climbed 47.6 to 62.47 on 8x data; free-decode sat
  at 8 percent for all twenty evals. The p^800 ruler, the 13-point
  ranking gap, and the law: never promote on the crutch metric.
- **007 — The Door** (2026-12-01 night): five probes, three GPU-hours,
  one verdict. Rollouts die at the first code (58/64), mistakes do not
  snowball, the opening is unlearned, the 62.47 was ~37 real plus
  freebie filler the loss mask had marked as content, and the oracle
  run put the answer inside the latents and the head still wrote blank
  space. VERDICT: HEAD-BOUND. The night prescribed pl003 and retired
  the lying instrument.
- **008 — The Gate That Fired** (2026-12-02, 14:54): pl003 killed
  itself at eval 3 exactly as registered; the first time a kill gate
  ended a run instead of a human.
- **009 — Self-Conditioning, Judged at the End** (2026-12-02/03):
  the functional judge (apply the edit, run the fail-to-pass tests),
  the load-bearing calibration that hollowed out 23 of 72 passes, the
  clone-free environment factory over 17,309 episodes, and the day
  the 0/49 was traced to three things that were not Dory.
- **010 — The Number Was About the Harness** (2026-12-03, evening):
  the real Pi Durable harness replaces the look-alike; bonsai 0/5 to
  1/5 on identical episodes; Inkling's 0/5 was a loader; three glue
  defects that each looked like a model failure. The law: a reference
  model runs through the exact harness before any number is read.
- **011 — The End Marker Was Never Alone** (2026-12-03/04, night): the
  nib chain runs end to end; six training runs discarded, the seventh
  learns the behaviour and not the content. The cause of all six was a
  token: in the base vocabulary `<|im_end|>` shares its embedding with
  thousands of untrained rows. Paired exam 0 vs 0 with median turns 11
  vs 1; a free-running metric that says 0.04 on the long level; the
  teacher dead four ways; the verifier SIGKILLed for eight and a half
  hours; and the night an agent's `git stash` reached the main repo.
- **012 — One Width, and One Matrix Read from Both Sides** (2026-12-06/07,
  night and morning): the read-everything pass before the next design (46
  sheets; ten of twelve delegated readers died on a rate limit within a
  minute), the owner's rule that dimensions and weight transfers must
  agree, and the proposal it produced: the body as its own writer at one
  width, 3.2M new weights, two looping pictures on one page. Nothing in
  it has been trained.
- **013 — The Gate That Said It Had** (2026-12-07/08): the codebook
  stopped on the owner's word and shipped (v2.0, step 275,359, reproduced
  on a second machine). The writer trained 5 h 44 and did not learn to
  write while its gate printed True: it compared whole pages and could
  not fail. The raw body fills the same holes about twenty times better,
  for free. The writer of that form is retired.
- **014 — The Stop That Was Not a Collapse** (2026-12-08/09, night): P1
  under frequency-only both ways; the TEXT path built in one night behind
  a contract written first (red lines RL-1 to RL-7); two power cuts. The
  run stopped at step 6,620 by a brake that compared every line with the
  lowest ever seen, while its judges climbed at every reading. Resumed by
  the owner's word.
- **015 — Its Own First Level** (2026-12-09): the codes made readable
  (`--show`), the recipe plan with the owner's decisions D1 to D7, and
  two checks read by rules written before their numbers. The map: the
  writer dies at its own first written level, 28; a true sketch through
  level 32 reads 85.43 against its own 21.29. Memorise: FAIL at 15
  passes, the proof lands at pass 40.
- **016 — Thirty Repeats, One Refill, and the Rules Written First**
  (2026-12-10): two runs killed by rows served twice; a resume bug in
  the reader, fixed tests-first. Checks 3, 4 and 5 built, rules first.
  The lottery through the code path: the plain body hides better drafts
  it cannot find (+18.3, a blind pick +0.2 at most); the trained writer
  draws none (0 of 600).
- **017 — The Sketch Is the Whole Game** (2026-12-10/11, night and
  morning): Checks 3, 4 and 5 all fail; the control stays flat. Six
  measuring jobs and the curve of the draw: at most +3.68 over the first
  answer, no blind pick above +0.49. The sketch test, its ladder and the
  loop built tests-first (20 tests, 45 breaks caught) and read: the true
  sketch 85.43, about 0.8 lost a wrong code; a text draft is no sketch
  (11.33 against 21.29); the loop fed its own last text is flat.
- **018 — The Nineteen Were Batch Shape, and the Leg Ran Blind**
  (2026-12-11, afternoon): Check 7 built tests-first; its first smoke
  crashed and was fixed; the trust rule failed at 81.09 and held training.
  The 19 split: batch shape, not disagreement. The leg to step 10,500 ran
  clean with no judge in its launch line; read afterwards on a copy of the
  saved weights: free 23.19 against 21.29 (weak), gain 0.772. The owner:
  the literature says what to engineer next.
- **019 — The Loss of Every Lesson, by Kind: Built, and Read the Same Night**
  (2026-12-11, evening): the owner answered the plan's two questions
  (always on, a row every 100 steps). The log was built tests-first: the
  module, the trainer's hook, one flag of the progress tool. 87 tests;
  breaks all caught (67, then 15 for the tool after its second view).
  Read at 21:25 on `runs/checks/kinds1100`, 1,100 steps of the plain
  recipe: every kind flat, none rising, one fall in 21 readings, which
  is chance. The judge at 11,000 read 0.774 where the control read
  0.507 from the same weights: one judge row cannot tell them apart.
- **020 — The Ladder That Answered a Narrower Question**
  (2026-12-12, morning): four small code-only networks, built
  tests-first the night before, trained in 115 minutes of card beside
  the writer on its own 48 pages. The best names level 32 codes better
  than the writer (57.31 against 50.89) and loses on probability
  quality only where the writer itself is a blind guess. No reading of
  the plan's rule fires; all four predictions on record missed; a
  report line that bent the result into a reading was corrected before
  anything was built on it. The owner's question exposed the blind
  spot: levels 1 to 27 were handed to every model.
- **021 — Nine Hours Flat, and the Road Called B** (2026-12-14): the
  forcing of floors 1 to 18 and four knobs, read by the one tool: the
  floors fell, then held; nothing climbed in nine hours; the ladder of
  prepared fixes was spent. A "classroom holds" number was the exam
  read twice and was withdrawn. The owner chose to measure the one
  thing not yet measured, the food per step, and asked that the choice
  and its reason be chronicled before the test ran. Written before the
  result, with the rule of reading fixed in advance. The result, that
  night: the lesson's loss fell 27 percent in 3,200 updates and the exam
  fell on eight forced floors; the owner ended Road B at 22:20.

- **022 — The Paper's Recipe, Whole, From Zero** (2026-12-14): after the
  week ran the paper's trainer with the paper's recipe set aside, the
  owner ordered the recipe itself, data ours and recipe theirs, built as
  a pull request and launched from zero. Every line beside the paper's
  table; the paper's judge on the spelled hole; the rule of reading fixed
  before the first step. Written before the launch.

## Maintenance law

A new entry lands at every milestone: each ledgered failure (F-number),
each gate that catches something, each verdict that changes the plan.
Entries are written the day the event is measured — the chronicle is a
log, not a memoir.

Entries 013 to 017 broke that law: four and a half days went unwritten.
They were written on 11 December 2026, on the owner's word, from the
commits, the plan documents and the runs' own records. Nothing was added
from memory alone: every number in 013 to 016 was checked against the
line it cites, and every number in 017 against the runs' own rows.
Where the records disagree or are silent, the entry says so.
