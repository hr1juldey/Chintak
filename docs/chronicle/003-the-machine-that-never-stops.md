# 003 — The Machine That Never Stops

*2026-11-29, evening · the commits: 954877e and after*

The third leg is training as I write this. The eval at 19:08 read
**47.4% per-code accuracy on unseen problems, 42.5% writing edits from
scratch.** By 21:41, validation had gone flat while training accuracy
soared to 85% — the textbook small-data ceiling. The model had eaten
everything 2,178 episodes could teach about generalizing.

The diagnosis was clean, and the response was not a model change. It was
an industrial one: **stop treating data acquisition as a chore between
training runs, and make it a machine.**

## What got built in one evening

**Repo discovery.** A star-band search over GitHub ("language:python,
not archived, sorted by stars") found **3,945 candidate repositories** in
four queries — versus the 65 famous ones I had typed by hand. The pool
doubles as the campaign's runway: a few hundred kept episodes per repo
puts the user's target — 200,000 episodes — inside the pool's capacity.
It will take weeks of CPU grinding. The CPU was idle anyway. Power and
data are protected (a one-command post-crash audit battery, a
resume path tested end-to-end the same evening: 12 steps trained, killed,
resumed at step 13, loss continuity verified). Grinding costs nothing.

**Continuous mining shards.** Two supervisor loops walk the pool forever:
clone, mine each year of the 2019–2023 window separately (one search
query per year — the fix that took a repo from 47 episodes to 578 in a
day), structural filter, append to the corpus. Every repo that fails or
yields nothing is recorded in a done-set and never retried. Fully
resumable; the corpus file only grows.

**The pipeline supervisor.** A state machine that never stops:
watch the corpus grow → when the GPU is free *and* there's ≥25% more
data than the last leg consumed, run the gates — fast tests, then the
preflight walker that asserts every tensor the model eats (the F19
vaccine) — then launch a fresh training leg whose length is **sized by
the data** (12 epochs — the number today's overfit curve paid for), evals
every ~80 minutes, per-code dials on MLflow the whole way. When the leg
ends, read the verdict, write the state, and go around again. The goal
number is written in the state file: **0.90 per-code.** It never launches
blind (gates red = back off), and it never touches a live run.

**Everything tests-first.** Seven new tests were written red before the
supervisor's helpers existed — repo resolution, discovery dedupe, leg
sizing, state persistence, the goal check — then implemented to green.
The pipeline that guards the machine is itself guarded.

## Why this reads like maturity

Three days ago this project had: a trainer that trained a copier, a
trainer that trained blind, and a metric that couldn't move. Tonight it
has a falsifier law (free decode or the numbers mean nothing), a preflight
law (assert every input at the point of use), a sizing law (epochs follow
data), a resume law (tested, not assumed), a ledger (F1–F20, written at
fix time), and a machine that prepares data on one side and consumes it
on the other, continuously, without anyone watching.

None of that is model architecture. All of it is why the next model will
be measured honestly.

*(cross-reference: the never-stop directive and the pipeline law live in
the campaign notes; supervisor `scripts/continuous_pipeline.py`;
discovery `scripts/discover_repos.py`; shards `scripts/continuous_miner.sh`)*
