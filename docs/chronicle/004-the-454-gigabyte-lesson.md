# 004 — The 454-Gigabyte Lesson

*2026-11-30, morning · F21 in the ledger · the run: pl001, first attempt*

Entry 003 ended with a machine that never stops: prepare episodes on one
side, consume them on the other, nobody watching. It worked. That was the
problem.

## One terabyte, gone

At 04:14 the user typed: *"Immediately stop mining and stop doing
everything because we ran out of one terabyte of storage."*

The numbers, measured after the kill:

- **2,101 full git clones** sitting in `data/repos/` — **454 GB**
- The durable product of all that cloning: **163 MB** of episodes
- **2,700:1.** Scaffolding to product.
- Disk at 95%. The training run (pl001, 500 steps in) was already dead —
  killed by its own logging: the MLflow sqlite write failed with a flush
  error because there was nowhere for the disk to go.

And the training itself — the thing the whole machine exists for — needed
about 10 GB. The corpus that would carry the entire campaign to its
200k-episode ceiling is about **2 GB**. The other 452 GB was never data.
It was debt.

## What "get more data" became

The user had said *get more data*. The miner heard *clone everything*.
Nothing in the loop knew how to refuse: no free-space check before a
clone, no size cap on what it would clone, no deletion after it had
extracted the episodes, and no definition of "enough" that could ever
make it stop. A machine that cannot refuse work will eat its own disk.

The user's correction, verbatim, is now law: *"The main error was you kept
mining and mining and mining without checking how much disk space there
is."* And: *"I told you to get more data, but that doesn't mean this
amount of data."*

## The five laws

The fix is not a cleanup script — cleanups are what you do after the
failure you already had. The fix is `src/storage_guard.py`, the F21 law
as code, ten contract tests:

1. **Disk floor, 100 GB, checked before every clone** — refusal, not hope.
2. **Partial clones** (`--filter=blob:none`) — history without blobs, the
   files fetched lazily only for the commits actually mined.
3. **Transient by construction** — clone → extract → **delete in a
   `finally` block**, success or failure. The only survivors are the six
   gym referee repos. A leftover hoard found on disk is consumed once,
   then deleted by the same law.
4. **Per-repo cap, 1.5 GB** — an oversized clone aborts and deletes.
   No monsters.
5. **Starve gate** — mining only while the bank is below 2× what's been
   trained. A fed machine sleeps.

Proven live, not argued: a real partial clone of `Textualize/rich` ran
through the guard, was mined, and was gone afterward; and the starve gate
refuses to start against today's real bank (17,309 episodes, 0 trained by
the pipeline): *not starved — a fed machine sleeps*.

The morning's second lesson cost nothing but a supervisor restart: the
disk crunch had zeroed the pipeline's 870-byte state file, and the
supervisor died at startup trying to parse it — the load sat outside its
own retry loop. Now a corrupt state degrades to defaults with a warning.
State is derived; truth lives in MLflow and the results JSONs.

*(cross-reference: `src/storage_guard.py`; the ledger entry F21 in
`docs/research/FAILURE_LOG.md`; the deletion rulings are in the campaign
notes — AIRA's cache was re-derivable and went, Drishyam's 85 GB is its
own agent's business)*
