# 005 — The Day the Power Cut Twice

*2026-11-30, afternoon · the run: pl001, relaunched three times*

The same day the storage law was written, the grid did its own
experiment: two power cuts in two hours. The machine survived both. The
*work* did not — and the reason it didn't is the entry.

## The pattern

- **Cut 1, ~12:35.** Everything dead. Reboot. Cache intact, corpus
  intact, MLflow database intact — every artifact read back clean. But
  the relaunch started training from **step 0**.
- **Cut 2, ~14:05.** Same story. From step 0 again.

The checkpoint was right there: `state.pt`, saved at 12:33, step 1,250,
its first eval measured (45.5% per-code). The trainer has had a
`--resume` flag for days. The supervisor — the thing whose entire job is
launching the trainer — **never passed it.** Every relaunch was a fresh
start wearing the costume of a recovery.

## Fix one: resume by law, not by memory

`resume_args()`: if `runs/nib/state.pt` exists and belongs to the tag
being launched, append `--resume`. "Belongs to" is now explicit — the
trainer stamps its tag into every checkpoint, so pl001's weights can
never leak into pl002's fresh leg. A completed leg rotates its checkpoint
away; a crashed leg keeps it for the retry.

Proven before the real launch, per the day's discipline (test small,
then commit the day): a smoke run — real checkpoint, isolated output
directory, 50 steps past the resume point, then the full eval path —
exited 0 with all three production artifacts **byte-identical** to their
pre-smoke hashes.

## Fix two: the phantom completion

Then the supervisor refused to launch at all: *"waiting for data: 17309
episodes (need 21636)."* It was demanding 25% more data than the entire
bank before it would train.

The state file told the story. When the cut-2 trainer was killed, its
MLflow run was still stamped **RUNNING** — a run never gets a final
status when the process holding it dies. The supervisor's verdict reader
took that RUNNING stamp at face value and recorded the leg as
*completed*: legs 1, tag advanced, data gate recalculated against 17,309
"already trained" episodes. A leg that never finished had voted.

That bug is worse than it looks: **it defeats the resume law at every
future power cut.** Cut → phantom completion → tag advances → the
checkpoint no longer matches the tag → fresh start, forever. Fix one
without fix two is a door with no frame.

`read_verdict` now refuses any non-FINISHED run: a dead leg is not a
verdict, the tag stays, the checkpoint stays resumable.

## Where it stands

By 15:09 the run was live again: `RESUMED from runs/nib/state.pt at step
1251`, metrics flowing every 100 steps, evals every ~80 minutes. A power
cut now costs at most one checkpoint interval — never the run.

The ledger of this entry: three commits (`e0b7381`, `dff932c`), 22
contract tests, one smoke run. The lesson: **recovery is a code path,
not a reflex.** "We have checkpoints" means nothing until the launcher
is forced by test to use them — and until a dead run can't impersonate a
finished one.

*(cross-reference: `resume_args`/`archive_state` in
`scripts/continuous_pipeline.py`; the state-tag stamp in
`scripts/g1c_nib_train.py`; the F21 entry for the morning's disk law)*
