# The Chintak Chronicle

An engineer's log from a small-compute ML research campaign: teaching a
64M-parameter edit-head to make real code edits, verified by real tests,
on a single RTX 3060.

**What this log is.** Every entry records what actually happened, with the
numbers that measured it and the commit that fixed it. Failures get the
most words, because failures are where the pipeline matured. Nothing here
is retconned — the ledger it cross-references
([`docs/research/FAILURE_LOG.md`](../research/FAILURE_LOG.md), F1–F20) was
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

## Maintenance law

A new entry lands at every milestone: each ledgered failure (F-number),
each gate that catches something, each verdict that changes the plan.
Entries are written the day the event is measured — the chronicle is a
log, not a memoir.
