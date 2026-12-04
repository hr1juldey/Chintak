# Codebook v2: design gate (one page)

Written 2026-12-04 20:45 IST from the owner's orders of this evening. Nothing in the trainer may
contradict this page without a line here saying who changed it and when.

## Ruler (owner, 20:25)

Accuracy is judged on the end state of a fix. Take a 1,024-token window where most of the code was
right and something was corrupted. After the system has worked on it, either the window is 100%
right or it is not. A window that was right and got changed is a corruption and counts as a
failure. Target from the owner: 80 to 90% of windows minimum, 92 to 95% target, 99% ideal.

The codebook alone cannot fix. Its half of the ruler is "keep without corrupting": encode a correct
window into codes, decode, and the window must come back identical. That is what the trainer
reports every hour, as the share of held-out windows that are 100% identical. The "fix" half is
measured later, with the writer, on broken-to-fixed pairs judged by tests.

## Shape

- Block: 1,024 GPT-2 tokens (50,304 word list). Covers 93.9% of non-test Python functions.
- Schedule D, chosen by the owner: 32 levels growing about 1.25x:
  1, 1, 2, 2, 2, 3, 4, 5, 6, 7, 9, 12, 15, 18, 23, 29, 36, 45, 56, 70, 88, 109, 137, 171, 214,
  268, 335, 419, 524, 655, 819, 1,024 codes. 5,109 codes per block.
- 4,096 codes per level. Model: the reference VQ-VAE, 384 wide, 1 decoder block, 111M parameters.

## Data

- The Stack, permissive subsets, Python, Rust and C. Downloaded once to local disk, streamed from
  there. Python first so training can start while Rust and C arrive.
- Windows are cut inside one file, never across files. Held-out files make the evaluation set.
- Tokenized on 4 processes into a RAM buffer, so the GPU never waits (measured: one tokenizer
  process gives 5.5 million tokens/s, the GPU takes 28 thousand).

## Training

- 16-bit math with 32-bit master weights and 32-bit codebooks (measured 2.2x, parity over 150 steps).
- Micro-batch 32 blocks with a chunked loss, accumulated to an effective 256 blocks per update.
  v1 used 64 windows per update and flattened early (finding D6 says batch statistics matter).
- Learning rate: chosen by a 10-minute test of three rates before the launch.
- Measured speed to plan with: 27,786 tokens/s (10 hours per billion tokens).

## Measurement and stopping

- Every hour, on a fixed set of held-out windows: windows 100% identical, tokens identical, and
  the number of tokens changed that should have stayed. Logged to MLflow, heartbeat every 100 steps.
- Stops by itself at the ideal target, or after 12 hours with no improvement at the lowest rate.

## Power cuts

- Checkpoint every 10 minutes, two alternating slots, written to a temporary name and renamed.
- On start, resumes from the newest slot that loads.
- One launcher script runs the trainer inside a detached tmux session. A reboot guard calls that
  script and nothing else (owner: this job only). One command stops it.

## Backups

- Every new best checkpoint is uploaded to Hugging Face at once.
- A copy of each best goes to the NAS `/work/chintak/codebook-v2/` (link measured slow).

## Tests before any long run

Tiny arm on CPU: the window builder gives the same windows twice; a resume round trip continues
step count, optimizer and random state; the entry point runs end to end on synthetic windows into
a temporary folder. Then a 10-minute live run of the exact entry point on the GPU.

## Still open

- GPU exclusivity until Monday: waiting on the owner's collaborator (a 7900 XTX branch; that card
  has no CUDA, so nothing in this pipeline may depend on CUDA-only kernels).
- Inference speed of the body and writer: not measured.
