# 07d. DATA_AND_STORAGE_PLAN.md (146 ln, 2026-12-04) and GYM_SKILL_SYSTEM.md (116 ln, 2026-12-03), first-hand

## Data and storage plan (line refs = the file)
- The fact everything follows (L7-19): the trainer is the slow part, not the network. Trainer D in 16-bit eats
  100M tokens an hour = 2.40 billion a day = 61 MB of parquet an hour, 1.4 GB a day (1.68 billion tokens per
  GB of parquet). The slowest link measured (0.3 MB/s) still delivers 18x what the trainer can eat.
  "Never download everything, never tokenize to disk, never let the trainer talk to the network."
- Budgets (L21-30): one week of training 16.8 billion tokens = 10 GB; the paper's whole budget 61.7 billion =
  37 GB = 49 minutes of download at 12.9 MB/s. All three languages: 183 billion tokens non-dedup, 92 billion
  dedup (109 GB / 55 GB). The whole deduplicated Stack is 38 days of training.
- Stores (L32-45): Hugging Face (source, never the trainer's direct source); NAS `/work/chintak/data/stack/`
  (one permanent copy of every parquet used); this machine `data/stack_v2/` rolling cache, cap 40 GB; RAM ring
  buffer of tokenized blocks for 10 to 30 minutes (0.1 to 0.3 GB); NO tokenized copy of the corpus anywhere
  (it would be 880 GB: one core tokenizes 5.5M tokens/s, the trainer needs 28 thousand); best checkpoints
  300 MB each on NAS, Hugging Face and locally (two slots and the best, under 1 GB).
- Flow (L47-54): one feeder process lists the source, downloads (Hugging Face first, NAS second), checks size
  and sha256 against a manifest, hands files to two tokenizer processes that cut 1,024-token blocks inside
  single files into the RAM ring buffer; the trainer pulls blocks from the buffer only. If the buffer holds
  less than two minutes of work the trainer saves a checkpoint and waits.
- Evaluation set (L64-68): 2,000 files chosen by hash and held out before training; their blocks tokenized once
  (about 8 MB) and stored; every hourly evaluation uses exactly these blocks.
- Reliability (L70-78): fallbacks for Hugging Face and NAS; power cut: download resumes from partial files,
  the trainer from the newest checkpoint slot; a manifest with size and sha256 per file; cache cap 40 GB, stop
  under 80 GB free.
- Who does what (L80-93): this machine trains and uploads only bests, documents and receipts; the
  collaborator's 7900 XTX branch reads the same parquet from the NAS: "the data path is plain parquet plus the
  tokenizer, with nothing CUDA-only in it". Memory cage: every background job the agent starts runs in a
  systemd scope with a hard 4 GB limit; the trainer, feeder and tokenizer workers run outside it
  (`systemd-run --user -p MemoryMax=40G`).
- Owner decisions (L107-115): the deduplicated Stack (55 GB); the NAS box seeds itself from Hugging Face (run
  by the collaborator or his agent); local buffer 10 GB (a week of training data), everything else on the NAS.
- The link (L117-130): Mumbai to Kolkata through public relays: round trip 125 ms, 0.16 to 0.3 MB/s: "fine for
  documents, checkpoints and the trainer's 61 MB an hour, and useless for moving 100 GB" (4 to 7 days for
  100 GB). A 228 MB parquet file holds 101,228 files, 0.82 billion characters, about 0.38 billion tokens.

## The gym as a system of skills (line refs = the file)
- A gym is where a policy proposes code edits and a referee that cannot lie says whether the edit worked.
  Five machines with receipts (L10-21): episode store, era factory, referee, policy interface (two
  protocols), ledger. Rule: every machine must be able to say "ERROR about myself". "A machine that can
  only say yes is not a machine."
- Laws from measured lessons (L23-44): nothing failed + nothing collected = ERROR, never pass; positive
  control (gold) >= 95% or every number is void; parallel across repos, SERIAL within a repo; one unrelated
  flaky test must not veto the PR's own tests; gold round-trip through the decoder is the gate before trusting
  any candidate text; "the objective is not the behavior: train on sequence-level mechanical reward, judge
  functionally"; "a metric the majority class or a lookup can pass is not a metric: prior-check every metric";
  "read the model's output as TEXT before any number".
- Policy interface (L70-75): a policy is anything that maps (canvas condition) -> (candidate text). Two
  protocols: FRAGMENT (canvas-holdout: apply full gold, revert the canvas region to base, the model fills the
  middle; native for a codec/latent head; needs a load-bearing canvas check) and WHOLE-FILE (whole base file +
  issue -> whole corrected file; fair for any LM). Reward = fail-to-pass pass (mechanical); pass-to-pass =
  filter.
- Ledger (L77-78): results.json is the only numeric truth; rulings pre-registered; verdicts never amended.
- Operating loop (L100-110): mine -> build environments at full-corpus scope -> calibrate the referee on gold
  -> reference LM under whole-file -> decode gate -> rollouts (k samples, seeded; pass@1 / pass@k on judgeable
  episodes only) -> train only with the mechanical reward -> judge at 100% of budget once.
- Forbidden (L112-113): synthetic episode generators; LLM judges; exact-match door metrics; silently dropped
  episodes; test-file canvases; a referee that has not been shown to fail.
- Measured costs (L115-116): warm episode 6-15 s; new-repo build 30 s to a few minutes; full corpus 12-20 h on
  6 CPU workers; GPU: one model at a time; Dory 4B about 7.4 GiB.
