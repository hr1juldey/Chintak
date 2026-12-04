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

## Architecture, exact (built with the reference code, 2026-12-04 22:05)

| Part | What it is | Parameters |
|---|---|---|
| Token embedding | 50,304 tokens by 384 | 19,316,736 |
| Position embedding | 1,024 by 384 | 393,216 |
| Encoder transformer layers | none: lookup, dropout 0.1, GroupNorm(8, no scale), dropout 0.25 | 0 |
| Code vectors | 32 levels x 4,096 codes x 384, updated by EMA (decay 0.99), not by gradients | 50,331,648 |
| Phi convs | one Conv1d(384, 384, kernel 3) per level, blended half and half with its input | 14,168,064 |
| Level-0 down and up | a cascade of 5 strided convs each, stride 4 (1,024 positions down to 1) | 5,902,080 |
| Decoder | ONE transformer block: width 384, 6 heads, QK-norm, inner width 1,536, no positions | 1,774,592 |
| Output layer | 384 to 50,304 logits per position | 19,316,736 |
| Total | | 111,203,456 |

Gradient-trained: 60,871,808 (54.7 percent). v1 for comparison: 60.6M with 9 levels and 48 tokens.

Levels, meaning the resolution at each of the 32 passes: 1, 1, 2, 2, 2, 3, 4, 5, 6, 7, 9, 12, 15,
18, 23, 29, 36, 45, 56, 70, 88, 109, 137, 171, 214, 268, 335, 419, 524, 655, 819, 1024. Codes per
1,024-token block: 5,109. The last five passes add 84, 105, 131, 164 and 205 codes.

How a window is compressed. The encoder gives 1,024 vectors of 384 numbers. Each level pools what
is still unexplained to its resolution, picks the nearest of its 4,096 code vectors at every pooled
position, spreads the result back to 1,024 positions, smooths it with its own conv, adds it to the
running reconstruction and subtracts it from the remainder. The decoder turns the summed vectors
into token logits through one transformer block. During training, with probability 0.5, the decoder
is given only the first few levels, so every prefix learns to decode on its own.

## Cost, measured on the RTX 3060

| Item | Value |
|---|---|
| Arithmetic per block | 65.4 GFLOP forward: code search 16.1, decoder block 5.2, output layer 39.6, Phi convs 4.5 |
| One training step | 8 blocks, 1.57 TFLOP: 0.295 s in 16-bit, which is 5.3 TFLOP/s reached. The card does 21.2 on one big multiply, so one quarter is used |
| Speed | 27,786 tokens/s in 16-bit; 20,516 with TF32; 12,720 in 32-bit |
| Memory and power | 7.85 GB and 133 W in 16-bit; 8.89 GB and 166 W in 32-bit, of 12 GB and 170 W |
| Throughput | 100 million tokens an hour, 2.4 billion a day. The paper's 61.7 billion budget is 26 days |
| Data | 1.4 GB of parquet a day; a 10 GB local buffer is a week |
| Checkpoint | 648 MB for weights plus EMA state; 1,135 MB with optimizer moments |
| Write side, later | the writer decides 5,109 codes per block in 32 passes |

## Readout depth, owner's order of 22:45, and its measured price

The owner ordered ten transformer layers for the readout, not one, and asked that their weights be
copied from a known decoder if possible. Measured 22:50, same loop as the table above:

| Variant | Parameters | Ten blocks | Readout total | Speed 16-bit | Memory | Tokens in 57 hours | Paper budget |
|---|---|---|---|---|---|---|---|
| 1 layer, width 384 | 111,203,456 | 1,774,592 | 21,091,712 | 26,403 tokens/s | 7.85 GB | 5.42 billion | 27.0 days |
| 10 layers, width 384 | 127,174,784 | 17,745,920 | 37,063,040 | 19,338 tokens/s | 9.64 GB | 3.97 billion | 36.9 days |
| 10 layers, width 768 | about 291 million | 70,817,280 | about 109 million | not measured: does not fit 12 GB at batch 4 with the plain loss | over 11.6 GB | about 1.4 to 2 billion, estimated | 70 to 100 days, estimated |

Gradient-trained parameters of the ten-layer, width-384 variant: 76,843,136.

Copying weights. No code-trained decoder exists at width 384 with the GPT-2 vocabulary, so a
verbatim copy means width 768, which is GPT-2 small (12 layers, 12 heads, the same 50,257 tokens
inside our 50,304). The middle route is to reduce GPT-2 small from 768 to 384 by SVD, which is
exact on its top-384 subspace, and copy its first 10 blocks, its token embedding, its position
embedding and its tied output layer that way. That variant costs a little more arithmetic per
block than the plain one and about two hours of engineering; its benefit is unproven.

## Tokenizer, owner's order of about 22:55: the body's, not GPT-2's

The codebook now uses the body's tokenizer, Qwen2.5-Coder: 151,665 tokens, model vocabulary
151,936. Measured on 4,000 real Python files from the deduplicated Stack:

| | GPT-2 | Qwen2.5-Coder |
|---|---|---|
| Vocabulary | 50,257, padded to 50,304 | 151,665, padded to 151,936 |
| Characters per token | 2.17 | 3.919 |
| Lines of code in a 1,024-token window | 60 | 108.4 |
| Characters in a 1,024-token window | 2,222 | 4,014 |
| Tokens for the same code | 1 | 0.554 |
| Functions that fit in one window | 93.9 percent, measured earlier | about 97.7 percent, estimated by interpolation |

Cost, measured 23:02, ten-layer readout, 16-bit, batch 8, cross-entropy in chunks sized by the
vocabulary:

| | GPT-2 vocabulary | Qwen vocabulary |
|---|---|---|
| Model parameters | 127,174,784 | 205,228,160 |
| Tokens per second | 19,338 | 10,796 |
| Characters of code per second | 41,963 | 42,301 |
| Memory | 9.64 GB | 7.36 GB |
| Tokens by Monday | 3.97 billion | 2.22 billion, the same amount of code |
| Paper-equivalent budget | 36.9 days | about 37 days |

The switch is free in code coverage per second and buys one tokenizer for the whole system,
body, codebook and writer. With the plain unchunked loss the Qwen vocabulary fits only at batch
2 (8,402 tokens/s); the Liger fused loss was slower here (6,217 tokens/s). C and Rust were not
measured. The v1 GPT-2 window corpus is obsolete and the evaluation set must be cut again.

## Mixture, batch and readout source, decided 2026-12-04 23:20 on the owner's "you decide"

Tokenizer check on 3,000 files per language (C and Rust measured 23:12):

| Language | GPT-2 characters per token | Qwen characters per token | Lines per 1,024-token window, GPT-2 | Lines per window, Qwen | Qwen tokens relative to GPT-2 |
|---|---|---|---|---|---|
| Python | 2.18 | 4.089 | 60.0 | 112.5 | 0.533 |
| Rust | 2.068 | 3.695 | 63.5 | 113.4 | 0.56 |
| C | 2.195 | 3.226 | 68.8 | 101.1 | 0.68 |

| Decision | Value | Why |
|---|---|---|
| Mixture by tokens | Python 50, C 35, Rust 15 | Natural shares are 52, 42, 6; Rust is lifted so it is not a footnote. Shuffled at file level from the first step, no phases. Hourly accuracy per language |
| Micro-batch | 8 blocks of 1,024 tokens | Measured 10,796 tokens/s at 7.36 GB; 12 blocks give 10,551 at 8.55 GB |
| Gradient accumulation | 32 | 256 blocks, 262,144 tokens per weight update. v1 had 3,072, the paper 4.2 million. An update every 24 s |
| Readout layers | 10 | Five would save about 0.5 GB, which is not needed |
| Corpus and epochs | about 51 billion Qwen tokens, estimate | 37 days at 0.93 billion a day sees two thirds of it once |

Readout source: a raw new decoder, random start. The body's own decoder (Qwen2.5-Coder-1.5B:
width 1,536, 28 layers, RMSNorm, rotary, SwiGLU, 46.8 million parameters per layer, the same
151,936 vocabulary) cannot serve as the readout. Widened to 1,536 the codebook passes one billion
parameters. Behind 384-wide adapters it is about 9 times slower if trained and about 3 times
slower frozen, by arithmetic at the 5.3 TFLOP/s this card reaches, and it would tie the codebook
to one body. The body's decoder stays where it is strong: as the body, and as the borrowed
weights for the writer.

## Other tokenizers on Hugging Face, measured 23:20 on the same 3,000-file samples

Characters per token; higher is better.

| Tokenizer | Vocabulary | Python | Rust | C | Mean | Tokens needed relative to Qwen |
|---|---|---|---|---|---|---|
| Qwen2.5-Coder, ours | 151,665 | 4.089 | 3.695 | 3.226 | 3.670 | 1.000 |
| Llama 3 | 128,256 | 4.168 | 3.848 | 3.381 | 3.799 | 0.966 |
| Phi 4 (Llama 3's tokenizer) | 100,352 | 4.164 | 3.846 | 3.378 | 3.796 | 0.967 |
| StarCoder2 | 49,152 | 3.564 | 3.314 | 2.780 | 3.219 | 1.140 |
| SantaCoder | 49,157 | 3.592 | 3.249 | 2.740 | 3.194 | 1.149 |
| Gemma 2 | 256,000 | 3.387 | 3.138 | 2.740 | 3.088 | 1.188 |
| DeepSeek-Coder-V2-Lite | 100,018 | 3.255 | 3.027 | 2.653 | 2.978 | 1.232 |
| Mistral-Small (2409) | 32,768 | 3.090 | 2.910 | 2.495 | 2.832 | 1.296 |

Not tested: Yi-Coder (needs the tiktoken package), Codestral's Tekken tokenizer (gated). Qwen's is
the best of the code specialists and within 3.4 percent of the best measured, Llama 3's, which no
body of ours uses. The tokenizer stays Qwen's.

## Tests before any long run

Tiny arm on CPU: the window builder gives the same windows twice; a resume round trip continues
step count, optimizer and random state; the entry point runs end to end on synthetic windows into
a temporary folder. Then a 10-minute live run of the exact entry point on the GPU.

## Still open

- GPU exclusivity until Monday: waiting on the owner's collaborator (a 7900 XTX branch; that card
  has no CUDA, so nothing in this pipeline may depend on CUDA-only kernels).
- Inference speed of the body and writer: not measured.
