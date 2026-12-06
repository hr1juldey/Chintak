# Specification for the second codebook on the Kolkata card

Owner's order (Mumbai, Sunday 2026-12-06, in his words): "create the new codebook with all the bells and
whistles that we have actually found working, fully working". Languages: "support more languages if they
want, or support these three, that is up to them". Target: "reach 99% by the end of Tuesday no matter
what". And: "we will not do any smoke test for them. Their computer, their headache. We will only write the
specification that is needed." "We are not hand-holding their computers. Their agents are as smart as
you." "What we will do is information curation and filtering and proven direction sharing."

So this document gives: what is proven (section 2), the exact change and command for each stage (section
3), what is known to break when CUDA code runs on HIP (section 4), and what comes back to us (section 5).
Nothing here was run on the Kolkata machine. Everything marked "measured" was measured in Mumbai.

Code: this repository, branch `nib-night`, commit `480aa1d` or later: https://github.com/hr1juldey/Chintak

## 1. The target, with the honest numbers behind it

The target is 99 tokens right out of 100 per language, by Tuesday 2026-12-08, end of day.

Measured in Mumbai on the held-out exam (256 whole pages of 1,024 tokens per language, never trained on):

| Model state | Python | C | Rust |
|---|---|---|---|
| today, 32 levels, 1.25 billion tokens of training | 87.13 | 84.92 | 89.89 |
| with 16 appended full-resolution levels, before training them | 92.07 | 90.19 | 94.62 |
| the same, after 8 updates | 94.11 | 91.81 | 95.80 |
| the encoder read without any codebook at all (its own ceiling) | 93.1 | 93.4 | 95.6 |

Read the last row first: the encoder itself decodes only 93 to 96 tokens in 100 even with no dictionary in
the way. So 99 is not a codebook number alone. The codebook side is nearly solved by the appended levels
(the part of the text left over after the last level fell from 21% to 6%). The rest has to come from the
encoder and the readout: more capacity, more training tokens. That is part of the job. Section 3.4 says
what is allowed to change for it.

## 2. What is proven. Do not change these.

### 2.1 The model (the trainer's `FULL` table and its defaults, `scripts/codec_v2_train.py`)

Block 1,024 tokens. Tokenizer Qwen2.5-Coder-1.5B, vocabulary 151,936. Encoder width 384, made of
embedding and a Conv1d cascade only (no transformer). Readout: the only transformer, 10 layers. 32 levels
in a geometric ladder (each 1.25 times longer than the last, last one 1,024). 4,096 codes per level,
shared width 384. Per level: mixers (`PhiNonShared`), group-norm of 8 before quantizing, straight-through
only at level 1 (`learned_l1_sampling`, `learned_l1_cascade`), pre-quant dropout 0.25 in training,
encoder dropout 0.1, auxiliary loss that drops a fine level with probability 0.5 keeping at least 1.
Quantizer: EMA decay 0.99, eps 1e-5, base commitment pull 0.25, dead-code threshold 0 (no restart).

### 2.2 Training (the script's defaults; the command in 3.2 passes none of them)

Micro-batch 8 pages, 32 micro-steps per update (one update is 256 pages = 262,144 tokens). Learning rate
3e-4: linear warm-up over 500 updates, then divided by the square root of the update. AdamW, weight decay
0.1 on matrices and 0 on the rest, betas (0.9, 0.95), gradient clip 1.0. bf16 autocast over float32
weights. Cross-entropy in chunks at the full vocabulary. Seed 0. LossGuard: the step is skipped and the
gradient scale divided by 3 after 100 updates when the loss more than triples against its best.

### 2.3 Data (`scripts/codec_v2_data.py`)

Hugging Face `bigcode/the-stack-dedup`, revision pinned by the catalog. **The dataset is gated by
Hugging Face** (found by Kolkata at 16:21 on the first launch; it was missing from the first version of
this document): the account that downloads it must have accepted its terms on the dataset's page, and
the trainer must see that account's token, as the `HF_TOKEN` environment variable of the trainer process
(or a `huggingface-cli login` inside that container). Use your own account for it. Mumbai's token is not
shared. The tokenizer (`Qwen/Qwen2.5-Coder-1.5B`) is not gated. Pages of whole files only; files
in the exam are never trained on (held out by content hash). One block in four is packed short files.
Mixture per 40 blocks: Python 20, C 14, Rust 6 (the `TARGET` table, lines 36 to 37; the trainer warms the
mixture over its first 600 updates). Network: the feeder reads about 42 MB of parquet an hour at the
speed below. Disk: Mumbai keeps the local reserve under 100 GB (the script's own ceiling; change it for a
bigger card only if the disk allows). The run builds its own exam: 256 whole pages per language, written
to `data/stack_v2/eval_v2.npz`.

### 2.4 The proven trajectory (our run, 36 hourly exams)

| Tokens seen | Python | C | Rust |
|---|---|---|---|
| 0.04 billion | 39.7 | 52.9 | not yet in the mixture |
| 0.12 billion | 67.0 | 75.4 | not yet |
| 0.20 billion | 74.2 | 86.3 | not yet |
| 0.43 billion | 80.2 | 80.8 | 86.2 |
| 0.60 billion | 84.9 | 83.0 | 88.5 |
| 0.80 billion | 86.2 | 83.6 | 89.4 |
| 1.01 billion | 86.7 | 84.5 | 89.8 |
| 1.25 billion | 87.1 | 84.9 | 89.9 |

A run is on track when it is within 0.5 of these numbers at the same
token count. C rises late; it is the slow language.

Speed and memory on the RTX 3060 12 GB: 0.68 seconds per micro-step of 8,192 tokens (median 12,086 tokens
a second while training), about 24 seconds per update, 7.92 GB allocated on the card, 29.4 hours of
training for 1.25 billion tokens. Codes in use after 30 hours: 95.7% of all codes.

### 2.5 The two later changes, in the order we proved them

1. At about 0.9 billion tokens (our step 107,446): the commitment pull set to 10 for every level. It
   passed a rule fixed before the result. Implementation: `runs/<run>/overrides.json` containing
   `{"commit": 10.0}`, then a restart.
2. At a stop after at least 1.25 billion tokens: 16 full-resolution levels appended (32 to 48) with our
   conversion tool, then the fine pull: levels 1 to 24 at 10, levels 25 to 48 at 20, base 15. The exam
   jumped as the table in section 1 shows. Memory 8.33 GB allocated. Every old tensor is kept bit for bit.

### 2.6 What did not work. Do not repeat.

- More codes per level (8,192, 16,384): no gain on pages the dictionary never saw, at 32 levels.
- 36 levels instead of 32: +0.4, which is nothing.
- Pull weighted by what each level contributes: raised the reading of the codebooks' drift.
- The first Kolkata run collapsed to one code per level. Its settings were micro-batch 2 (512 vectors a
  level a step against our 8,192), a tiny dictionary initialisation, no warm-up, a restart of dead codes
  every 200 steps. With our numbers the base pull 0.25 does not collapse. The difference is how many
  vectors a level sees in one step.
- Measured as a shape only, never trained: a 64 level ladder from scratch reads 83.5 with k-means alone
  against 78.6 for 32 levels. It is the better shape on paper. Nobody has trained it.

## 3. The exact change and the exact command, stage by stage

Python 3.12 or later. Everything runs from the repository root with `uv run`. The repository's
`pyproject.toml` names the NVIDIA wheels of torch 2.15.0; on the Kolkata machine install the ROCm build
of the same torch generation instead and keep every other dependency.

### 3.1 Clone, including the model code

```
git clone -b nib-night https://github.com/hr1juldey/Chintak.git
cd Chintak
git clone -b chintak https://github.com/hr1juldey/ncm.git reference/ncm     # commit dcc3386
```

The second clone is required. `reference/ncm` is a separate repository (HazyResearch's NCM code, MIT
licence) with one commit of ours on top: the per-level shares for the commitment pull. The main
repository does not contain it. Without that commit the trainer stops at the fine pull.

### 3.2 Stage 1: the 32 level ladder from scratch (about 24 to 30 card-hours)

One line changes. In `scripts/codec_v2_train.py`, in the `FULL` table, delete `, extra_full_levels=16`
from the line that ends `tokenizer="Qwen/Qwen2.5-Coder-1.5B", extra_full_levels=16)`. The table is then
exactly the one our run was trained with (its config hash is `c396b12ded84`; a test in
`tests/test_codec_v2_append.py` asserts this). Keep the line as it is and the run would start with 48
levels and nothing to append.

```
uv run python scripts/codec_v2_train.py --out runs/codec_v2 --data data/stack_v2 --device cuda
```

No `overrides.json` exists yet, so the pull is the base 0.25. One trainer process on the folder, never
two. It checkpoints every hour into the free slot and writes `LATEST.json`; after a crash start the same
command again and it prints `RESUMED at step N`. To stop it: `touch runs/codec_v2/STOP` (it saves and
exits). It needs `huggingface.co` for the dataset and the tokenizer on its first run (the dataset is gated:
section 2.3).

### 3.3 Stage 1b: the uniform pull

At 0.9 billion tokens or more, write `runs/codec_v2/overrides.json` with `{"commit": 10.0}` and restart.

### 3.4 Stage 2: 16 appended levels, then the fine pull (about 10 minutes of work)

1. Stop the run (the `STOP` file). Note the file `LATEST.json` names.
2. Build the page pools, one file per language (the tool fits the new dictionaries on 200 pages a
   language, taken from row 2000 on, so 2,600 pages are enough):
   `uv run python scripts/codec_v2_ab_pool.py --lang python --need 2600 --out runs/codec_v2_ab/pool_python.npy`
   and the same for `c` and `rust`.
3. Put `extra_full_levels=16` back into the `FULL` line (the trainer then builds 48 levels; config hash
   `1ac3c1ec3c40`).
4. Convert: `uv run python scripts/codec_v2_append.py --ckpt runs/codec_v2/<the file LATEST names> --out runs/append/ckpt_48.pt`.
   The tool refuses a checkpoint of another shape, refuses to write into the run folder, and proves on
   real pages that the old 32 levels still read exactly as before.
5. Make the fine pull's shares: `uv run python scripts/pull_shares.py runs/append48` (writes
   `weights_fine20_48.json` with the shares 10/720 for 24 levels and 20/720 for 24, sum 1).
6. Install: copy `ckpt_48.pt` into the run folder as the free slot, point `LATEST.json` to it, write
   `runs/codec_v2/overrides.json` as `{"commit": 15.0, "commit_weights": [the 48 shares]}`, delete the
   `STOP` file, start the command of 3.2 again.

After the first update look at the exam line: it should start near 92 / 90 / 95 and rise. The new levels
are young: judge them "kept or gained" (no new level loses codes from one exam to the next), never by an
absolute number in their first day. The owner's rule, in his words: "give it some time, around 12 hours
or 36 hours; it will gain those words and those features anyway".

### 3.5 Their choices, each with its exact change

- 64 levels from scratch (better shape on paper, untrained): `K=32` becomes `K=64` in `FULL`; no stage
  2 (nothing to append, the ladder ends at 1,024 anyway); the pull file: `fine_extra(10.0, levels=64, fine=32)`.
- More appended levels (measured up to 16 only): `extra_full_levels=24` or `32`; the shares: add one line to
  `scripts/pull_shares.py`, `fine_extra(10.0, levels=56, fine=32)` for 24 appended (not measured above 16).
- More languages: the `LANGS` and `TARGET` tables of `scripts/codec_v2_data.py` (lines 36 to 37; the
  shares must add to 1), the language names the dataset has (`data/<lang>/*.parquet`), `EVAL_PER_LANG`,
  and the `--lang` choices of `codec_v2_ab_pool.py`. The readout's vocabulary is the tokenizer's, so
  nothing else changes. Every language costs network and card time in proportion to its share.
- Encoder and readout capacity (section 1 says 99 needs it): the knobs are `E` (width), `heads` (layers),
  `dec` (readout layers), and training tokens. Mumbai has measured none of these beyond the defaults; on
  24 GB the only one with headroom is `dec`. Measure, do not assume.

### 3.6 What our launcher guarantees, for whoever writes theirs

Ours is `scripts/codec_v2_launch.sh` (systemd user unit, `nvidia-smi`). The contract it fulfils: one
process on the folder; hold when `STOP` exists; restart after a crash from the last checkpoint; memory
limit 40 GB of host memory; log to `runs/codec_v2/train.log`; pass `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

## 4. CUDA to HIP: what is known to break, and what to do

None of this was verified on the Kolkata machine. It is what the issues and write-ups report for this
card (gfx1100, RDNA3) and what our code calls. Verify each on your card and send back what you measured.

Our code touches CUDA in these places and no others (no `torch.compile`, no Triton, no flash-attention
import, no xformers): `scripts/codec_v2_train.py` lines 294, 432 to 435, 454 to 455, 508, 536, 592, 598,
680; `scripts/codec_v2_ab.py` lines 132, 191, 210, 305, 319, 320, 366; `scripts/codec_v2_append.py` lines
124, 173, 182, 202; the readout's attention `reference/ncm/models/vae.py` line 65 and
`common.py` line 133 (`F.scaled_dot_product_attention`); the encoder's `Conv1d` lines 140 to 151 of
`vae.py`. The device is named `cuda` everywhere, which is also what a ROCm build answers to.

1. Device name. A ROCm build presents the card as `cuda`: `--device cuda` works and
   `torch.cuda.is_available()` is true. Out-of-memory is printed as "HIP out of memory". The card has
   23.98 GiB.
2. The allocator setting. Our launcher passes `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. On
   HIP the name is `PYTORCH_HIP_ALLOC_CONF`, and this exact setting crashed with an internal assert in
   the HIP caching allocator (`!handles_.at(i)`) on ROCm 7.2.4 with an RDNA3 card under WSL2 (pytorch
   issue 200608). Start without it. If the run dies with "HIP out of memory" while a large amount is
   reserved but unallocated, try it and watch for that assert.
3. bf16. Autocast works. But on ROCm several operators silently fall back to float32 inside autocast
   (Pickuma's 2026 overview of PyTorch on this card). A step twice as slow as ours, or memory far above
   our 7.9 GB, means a fallback.
4. TF32. The two TF32 switches our trainer sets (lines 432 to 435) have no effect on RDNA3. Harmless.
5. Attention. The readout's causal attention (6 heads, length 1,024) goes through PyTorch's
   `scaled_dot_product_attention`. Stock PyTorch on RDNA3 runs the unfused math path: the whole score
   matrix is materialised, which costs memory and time. AMD's official flash backends ship CDNA-only
   kernels. An AOTriton path exists behind an experimental flag and got 1.9 times slower between 0.13.0
   and 0.14.1 (ROCm/aotriton issue 269; also pytorch issue 152595, flash slower than math on this
   card). So: measure step time with and without whatever backend the build offers, keep the faster,
   and expect the readout to cost more than on an NVIDIA card.
6. Convolutions (MIOpen). The encoder's Conv1d kernels are compiled by MIOpen at the first call of each
   shape. The kernels go to `~/.cache/miopen` and the performance database to `~/.config/miopen`
   (`MIOPEN_CUSTOM_CACHE_DIR`, `MIOPEN_USER_DB_PATH`). In a container without a writable HOME the
   first exam stalls or fails. Give it a writable HOME, or set both variables. The first launch waits
   minutes before the first exam line appears. And never let an odd shape go first: pytorch issue
   165141 reports that on this card the first call with a large unusual batch poisons the kernel choice
   for everything after it (their case: Conv3d in bf16, run first by a memory profiler). Our trainer's
   own order, exam at batch 16 then training at batch 8, is the proven one.
7. `torch.compile` and Triton. We use neither. Do not add them on ROCm.
8. Random numbers. The card's generator is not NVIDIA's, so their run is not bit-identical to ours.
   Compare at equal token counts within 0.5 a language. Seed stays 0.
9. Monitoring. `torch.cuda.utilization()` may not exist on a ROCm build (our trainer guards it, line
   598). Our scripts call `nvidia-smi`; the equivalents are `rocm-smi` and `amd-smi`.
10. Versions. Proven on torch 2.15.0 for CUDA 13.2 (`pyproject.toml`: cu132) and Python 3.12. Use the ROCm
    build of the same generation. The exact version string of your torch build and of ROCm belong in
    your first report.
11. LossGuard and numerics. bf16 accumulation order differs, so loss, gradient norm and LossGuard
    values differ slightly from ours. The guard's numbers (after 100 updates, factor 3) are not to be
    loosened to make a run look better.

## 5. What comes back to Mumbai

1. In the agents' room, every few hours, one line per milestone: tokens seen, the three tokens-right
   numbers, window exact, codes in use, seconds a micro-step, GB on the card.
2. Once, the HIP findings: each item of section 4 with what was measured on the card (step time with and
   without each backend, first-run latency, the attention path chosen, the exact `torch.__version__`
   and ROCm version).
3. A release when a language passes 92: `scripts/codebook_freeze.py` (it packs weights, config, the
   manifest with the sha256 and the exam, and the code the model needs).
4. When the run is done or stuck: the last checkpoint and its exam numbers.

## 6. Where to read in our repository

`docs/research/NCM_SCALE_AND_LADDER.md` (level and code counts, measured), `docs/research/CODEBOOK_LEVEL_ANALYSIS.md`
(what each level carries; section 11 the fixed-page wall), `docs/research/CEILING_AND_LEVERS.md` (the
ceiling and what moves it), `docs/handoff/PLAN_APPEND_48.md` (the plan and the rule files of the
append), `tests/` (67 tests: the behaviours this specification relies on are tested), `RULE_DRY.txt` and
`SETTLE_RULE.txt` under `runs/codec_v2_ab/append48/` (rules written before results).
