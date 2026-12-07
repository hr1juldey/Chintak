# 07h. docs/design/FEEDER_INTERLEAVE.md (290 ln, 5 Dec 2026), first-hand (data plumbing; short pin)

- Defect (L6-11): the feeder took one whole parquet file at a time (110 to 127 million tokens, about three
  hours of training), so the language changed every three hours (measured 10:05: every update since 07:50 was
  Rust).
- Design (L13-42): one producer thread a language (fetch, tokenize, own buffer); the mixer serves the next block
  from the language furthest below its target share (largest-deficit scheduling), so the served share stays
  within one block of 50 / 35 / 15 (Python / C / Rust) at every moment; lookahead 8,192 blocks (23 minutes of
  Python); a warm-up of up to 600 s so the first update is already mixed; a dry language never stops the
  others. Memory worst case about 1.4 GB of blocks (4 KB a block: 1,024 int32 ids).
- Found while testing (L117-123): a replayed file's block numbering restarted at zero while the checkpoint used
  the count as an index into the whole file: a second restart re-served about 74,000 Rust blocks (18% of the
  tokens so far).
- Dry run (L180-195): one file 50 to 125 s to tokenize at 2 cores; first block Rust 106 s, C 231 s, Python
  336 s, all inside the 600 s warm-up; shares 0.500 / 0.350 / 0.150 with a largest deviation of 0.75 blocks.
- Deploys (L203-290): stop at a checkpoint, resume (fc5d6da, c46f980, 8e42bf3); GPU idle 6.3 min, then about
  5 min, then 85 s; 10,701 tokens a second after resume; the reserve never serves a file training has
  finished (owner: "Get a new file so that it doesn't get overtrained on one file"; "Stop on the point where
  there is a checkpoint and then resume after the fix").
- One slip recorded: a bare `python3` in a wait loop (the owner's rule is `uv run`).

## For the architecture page
Only numbers: the trainer's data appetite (about 11,000 tokens a second, 100 million tokens in 2.5 hours) and
the language mix 50 / 35 / 15; every stage of the proposal must quote its data need against this feeder.
