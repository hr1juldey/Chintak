The power cut twice in two hours. Every artifact survived — cache, corpus, checkpoint. And the run restarted from step 0. Both times. The launcher's entire job was launching, and it never passed `--resume`.

![The Day the Power Cut Twice](https://raw.githubusercontent.com/hr1juldey/Chintak/main/docs/social/thumbs/004_power.jpg)

This is post 4 of 7. [30-second narrated video](https://github.com/hr1juldey/Chintak/blob/main/docs/social/videos/004_power.mp4). My grid is unstable; my recovery was supposed to not be.

## The pattern

- **Cut 1, ~12:35.** Everything dead. Reboot. Cache intact, corpus intact, database intact — every artifact read back clean. But the relaunch started training from **step 0**.
- **Cut 2, ~14:05.** Same story. From step 0 again.

The checkpoint was right there: `state.pt`, saved at 12:33, step 1,250, its first eval measured (45.5% per-code). The trainer has had a `--resume` flag for days. The supervisor — the thing whose entire job is launching the trainer — **never passed it.** Every relaunch was a fresh start wearing the costume of a recovery.

## Fix one: resume by law, not by memory

`resume_args()`: if a checkpoint exists and belongs to the tag being launched, append `--resume`. "Belongs to" is now explicit — the trainer stamps its tag into every checkpoint, so one leg's weights can never leak into another leg's fresh start. A completed leg rotates its checkpoint away; a crashed leg keeps it for the retry.

Proven before the real launch: a smoke run — real checkpoint, isolated output directory, 50 steps past the resume point, then the full eval path — exited 0 with all three production artifacts **byte-identical** to their pre-smoke hashes.

## Fix two: the phantom completion

Then the supervisor refused to launch at all: *"waiting for data: 17,309 episodes (need 21,636)."* It was demanding 25% more data than the entire bank before it would train.

The state file told the story. When the cut-2 trainer was killed, its MLflow run was still stamped **RUNNING** — a run never gets a final status when the process holding it dies. The supervisor's verdict reader took that RUNNING stamp at face value and recorded the leg as *completed*: legs 1, tag advanced, data gate recalculated against 17,309 "already trained" episodes. A leg that never finished had voted.

That bug is worse than it looks: **it defeats the resume law at every future power cut.** Cut → phantom completion → tag advances → the checkpoint no longer matches the tag → fresh start, forever. Fix one without fix two is a door with no frame.

The verdict reader now refuses any non-FINISHED run: a dead leg is not a verdict, the tag stays, the checkpoint stays resumable.

## Where it stands

By 15:09 the run was live again: resumed at step 1,251, metrics flowing every 100 steps, evals every ~80 minutes. A power cut now costs at most one checkpoint interval — never the run.

The ledger of this entry: three commits, 22 contract tests, one smoke run. The lesson: **recovery is a code path, not a reflex.** "We have checkpoints" means nothing until the launcher is forced by test to use them — and until a dead run can't impersonate a finished one.

Receipts: [hr1juldey/Chintak](https://github.com/hr1juldey/Chintak).

Post 5: the finished 28-hour run, and the two metrics that lived two different lives.
