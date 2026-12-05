# Codebook v2 training pipeline

Order (owner, 2026-12-04 23:25): design the whole training pipeline, make it visible in MLflow, make it
continue until a power cut or a manual stop, make it easy to resume after a power cut; the 20 GB buffer
is never used except on a network issue, and whatever is used is replenished and replaced.
Go (owner, 23:45): fix everything, test everything, smoke test the whole thing, then fire it with
MLflow running and let the codebook train until stopped.

## Files

| File | Role |
|---|---|
| `scripts/codec_v2_data.py` | the data road: three producers, per-language buffers, the mixture, the reserve rule, replacement, resume |
| `scripts/codec_v2_train.py` | the trainer: loop, checkpoints, hourly ruler, MLflow, loss guard, stop |
| `scripts/codec_v2_launch.sh` | the ONE entry point: start, nurse, boot guard, restores both web pages |
| `scripts/codec_v2_ctl.sh` | `status`, `stop`, `resume`, `log` |
| `scripts/codec_v2_monitor.py` | live page, http://127.0.0.1:8768 |
| `tests/test_codec_v2_pipeline.py` | 5 tests, CPU, 43 seconds |

## How the data flows

1. **Stream first, three languages at once.** One producer thread per language (Python, C, Rust) brings
   its next parquet file from Hugging Face (`bigcode/the-stack-dedup`, revision `17cad72c886a`) into
   `data/stack_v2/transit` (at most one file per language), tokenizes it with the Qwen2.5-Coder
   tokenizer, cuts it into 1,024-token blocks that never cross a file, appends them to that
   language's buffer and deletes the file.
2. **Buffers.** One buffer per language in memory. A producer fetches its language's next file when
   that buffer has 8,192 blocks or fewer left (23 minutes of Python). Worst case about 1.4 GB of
   blocks in memory, at three file boundaries at once.
3. **Mixture.** Python 50, C 35, Rust 15, decided block by block: the next block comes from the
   language furthest below its share of the blocks served so far, so every update is within about
   two blocks of target. A language whose download fails does not stop the others; it is served
   first when its file arrives. For up to 600 seconds after a start nothing is served until every
   language holds one block.
4. **The reserve is the 20 GB in `data/stack_v2/dedup`.** It is never read while the buffers are fed. It is
   read only when fewer than 8,192 blocks are buffered in total AND no download has succeeded for 20 minutes.
   A shorter outage never touches it. Even then it never serves a file that training has finished or is
   still serving (owner's rule of 5 December 2026); those are skipped, and if that leaves none, training
   waits for the network.
5. **Replenish and replace.** When the network is back, every reserve file that was read is replaced by
   the next file of the same language that training has never seen (never the file already trained on).
   The old file is deleted only after the new one is on disk and its size matches the catalog, so the
   reserve on disk never drops below its size except while a replacement downloads.
   Every take and every replacement is a line in `data/stack_v2/reserve_ledger.jsonl`.
6. **Held-out ruler.** One file in 256, chosen by its content hash, never trains. Its whole windows fill
   the measurement set, 256 per language, saved once to `data/stack_v2/eval_v2.npy` and then frozen.
7. **Nothing skipped, nothing repeated on resume.** A checkpoint records files fetched but not yet
   consumed and the block to continue from; they are produced again first.

## What one block is

In-file windows: every complete 1,024-token stretch of a file of 1,024 tokens or more (all of them).
Packed blocks: short files and tails joined with the end-of-text token, at most one per three in-file
blocks. Files under 40 characters, over 400,000, or with control characters are dropped.
The block order inside a file is a fixed shuffle by path, so "the first N blocks" is the same after every resume.

## Training (decided earlier, in `CODEBOOK_V2.md`)

205,228,160 parameters; 32 levels, 4,096 codes each; 1,024-token window; Qwen2.5-Coder vocabulary;
readout 10 layers, width 384, random init. Micro-batch 8 blocks, 32 micro-batches per update
(262,144 tokens per update, 24 seconds). bf16 math over fp32 weights. AdamW, learning rate 3e-4 after
500 updates of linear warm-up, then decaying as one over the square root of the update number, so there
is no end to decay toward; weight decay 0.1 on matrices only; gradient clip 1.0.

Measured in the smoke (2026-12-04 23:52): 10,615 tokens/s, 7.9 GB on the card, first loss 12.13.
At that rate: 0.92 billion tokens a day, about 2.1 billion by Monday 09:00.

## What keeps it alive

| Need | How |
|---|---|
| Runs until stopped | the loop has no end; `--steps 0` |
| A crash | the trainer restarts itself from its last checkpoint (6 quick failures, then it exits) |
| The process is killed | the nurse (cron, every 5 minutes) relaunches; the trainer resumes |
| Power cut | boot guard (cron `@reboot`) calls the same launcher; lost work is at most one checkpoint interval |
| Checkpoint | once an hour (owner's rule 2026-12-05, 3,600 s; it was every 10 minutes, 326 GB of writes a day), also at every measurement, on stop and on SIGTERM; two alternating slots; a half-written slot never replaces a good one. A power cut costs up to one hour |
| Manual stop | `scripts/codec_v2_ctl.sh stop`: saves, exits in seconds, nurse holds |
| Resume | `scripts/codec_v2_ctl.sh resume`: one command, continues at the saved step |
| Memory | runs as a user service with a 40 GB limit, outside the 4 GB cage |
| Disk | streaming only; the feeder waits if free space is under 20 GB |
| A bad step | loss guard: a non-finite loss skips its update; a loss that stays above 3x its best for 3 updates halves the learning rate |

The launcher refuses to start while another program holds more than 2.5 GB of the card.

## What you see

* MLflow, http://127.0.0.1:5020, experiment `chintak.codec-v2`, one run for the whole training; charts
  continue across restarts. Smokes live in `chintak.smoke`.
  Every 2 updates (about 48 seconds): loss and its two parts, gradient norm, learning rate, tokens/s,
  GPU memory, share of the codebook in use, reserve GB, network up, buffered blocks per language, language shares, passes per language.
  Every hour: whole-window reconstruction, overall and per language (the ruler: keep a window or leave
  it; never corrupt it), plus token accuracy and the number of windows measured.
* Live page, http://127.0.0.1:8768: the same numbers, the trainer log, the reserve ledger.
* `scripts/codec_v2_ctl.sh status` in a terminal.

## Proven before launch

| Check | Result |
|---|---|
| 5 tests on CPU (block cutting, mixture and reserve cycle, reserve only when the network is down then replaced, loss guard, resume after kill -9) | 5 passed, 42.6 s |
| GPU smoke, real stream, real model, 400 steps, MLflow on | see `runs/codec_v2_smoke/results.jsonl` |
| Kill -9 during the smoke, relaunch | resumed at the last checkpoint, same MLflow run, lost 60 s |
