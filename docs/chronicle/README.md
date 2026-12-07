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

## Maintenance law

A new entry lands at every milestone: each ledgered failure (F-number),
each gate that catches something, each verdict that changes the plan.
Entries are written the day the event is measured — the chronicle is a
log, not a memoir.
