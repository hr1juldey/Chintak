# Writer experiment W1 on the 24 GB ROCm card: the operator's document

For the collaborator's card (Radeon 7900 XTX, 24 GB, ROCm). Design with every shape and its code reference:
WRITER_EXP_DESIGN.md in this folder. Code: scripts/writer_exp/ (tests: tests/test_writer_exp.py). Everything
runs from the repository root with `uv run`. Nothing in this document is a result; the gates decide.

## 1. What is frozen, what is trained

Frozen: the codebook (a release folder: weights.pt, config.json, manifest.json) and the body
(Qwen2.5-Coder-1.5B). Trained: the writer only, a head on the body's features (about 97M parameters at the
default width 768, 12 layers). The writer authors the 5,109 codes of a 1,024-token page level by level, all
units of a level in parallel, levels in order, conditioned on the body's features of a context (three arms:
span, head64, none), on the codebook's cumulative reconstruction of the levels before, and on position.

## 2. Environment

- Pure PyTorch under ROCm (the ROCm wheels of PyTorch; no CUDA-only kernel anywhere; the repository's
  pyproject names the CUDA wheels for this machine, so on the card machine install PyTorch for ROCm and keep
  the rest of the dependencies: transformers, numpy, pyarrow, omegaconf, hydra-core, pytest).
- bf16 autocast over float32 weights: the body and the codebook are loaded in float32 and run under
  `torch.autocast("cuda", dtype=torch.bfloat16)` (the code does this when `--device cuda`). No flash-attention
  (the body loader disables PyTorch's flash SDPA kernel), no vLLM, no bitsandbytes, no quantisation.
- `HF_HUB_OFFLINE=1` for everything: the body's weights must already be in the local HF cache
  (`Qwen/Qwen2.5-Coder-1.5B`, about 3.1 GB of bf16 safetensors; `huggingface-cli download Qwen/Qwen2.5-Coder-1.5B`
  once, online, before the experiments).
- `CUDA_VISIBLE_DEVICES` set to the card; the trainer of the dictionary does not run on that machine.

## 3. Inputs

| Input | What | Where |
|---|---|---|
| the release v2.0 | `weights.pt` (1.02 GB, the state dict under `model`), `config.json`, `manifest.json` with the sha256 and the exam | a folder the owner names after calling the release v2.0 (never `preview`) |
| held-out pages | `eval_v2.npz`: keys python, c, rust; 256 pages of 1,024 token ids each (int32) | `data/stack_v2/eval_v2.npz` (3 MB) |
| the body | Qwen2.5-Coder-1.5B weights | the local HF cache |
| training pages (G2 only) | The Stack parquet files per language, any number; the trainer reads `<data>/dedup/data/<lang>/*.parquet` in sorted order until `--train-pages` exist, and drops the held-out files by content hash itself | `data/stack_v2/dedup/data/{python,c,rust}/` (the 20 GB reserve; one 200 MB python file gives about 40,000 pages) |
| the code | this repository at the writer commit | `git rev-parse --short HEAD` goes into every results file |
| scratch | a folder for the feature cache and the outputs, at least 50 GB if you cache span features | anywhere on that machine |

Check the release when it arrives: `uv run python -c "import sys; sys.path.insert(0,'.');
from scripts.writer_exp.release import load_release; r = load_release('<release folder>', verify_sha=True);
print(r.name, r.sha256, r.step, r.params)"` must print the manifest's sha256, the step, 205,228,160.

## 4. Order of the gates and the exact commands

Common: `export REL=<release folder>`, `export DATA=<folder holding eval_v2.npz and dedup/>`, `export OUT=<scratch>/w1`,
`export CACHE=<scratch>/w1/cache`. Every command writes a results file that carries the release name, its
sha256, the step, the thresholds and the git commit. Hours below are estimates from stated assumptions (section 5).

### G0. The repair loop's two rates (first: about 0.3 hours)

```
HF_HUB_OFFLINE=1 uv run python scripts/writer_exp/g0_loop.py --release $REL --data $DATA --pages 256 --threshold 0.3 --out $OUT/g0.json
```

Inputs: the release, eval_v2.npz, the body. What it does: the dictionary's own codes of 768 held-out pages
read out to tokens; the body proposes a token at every position from the readout text; fix rate and
false-fix rate for the plain rule and the selective rule at 0.1, 0.3, 0.5; names (a cheap definition:
identifier-shaped token pieces that are not Python keywords) counted separately; the gate printed per language.

Gate (go on): fix rate 0.5 or more with false-fix rate 0.001 or less, at the threshold the owner picks
(the printed default is 0.3). Otherwise stop and report: the "names through the body's output layer" design
becomes mandatory before any writer training.

### G1. The ceiling of the dictionary plus repair (about 0.2 hours)

```
HF_HUB_OFFLINE=1 uv run python scripts/writer_exp/g1_ceiling.py --release $REL --data $DATA --pages 34 --threshold 0.3 --out $OUT/g1.json
```

Inputs: the release, eval_v2.npz, the body. What it does: 102 reference pages through the dictionary, the
readout and the selective repair at 0.3; exact pages and tokens right before and after, per language and
overall. No gate: this is the number the writer has to be judged against (A1 and A1 after repair).

### G2. The writer, two arms (about 1.1 days for span, 0.6 days for head64)

Arm span (the old page with a span of 10 to 25 percent removed and marked with the FIM markers):

```
HF_HUB_OFFLINE=1 uv run python scripts/writer_exp/train.py --release $REL --data $DATA --arm span \
  --steps 10000 --batch 16 --lr 3e-4 --warmup 500 --train-pages 20000 --span-seeds 4 --out $OUT/g2_span
```

Arm head64 (the first 64 tokens plus the middle marker), with the cheap feature cache (65-token contexts):

```
HF_HUB_OFFLINE=1 uv run python scripts/writer_exp/train.py --release $REL --data $DATA --arm head64 \
  --steps 10000 --batch 16 --lr 3e-4 --warmup 500 --train-pages 20000 --cache-dir $CACHE --out $OUT/g2_head64
```

Optional control (no context at all): the same with `--arm none`.

Inputs: the release, eval_v2.npz, the body, the parquet files, the code. What it does: teacher-forced on
the dictionary's own codes, cross-entropy at every level; every `--eval-every` steps (default 1,000) and at
the end, on 64 held-out pages per language: per-level top-1 code accuracy, A_writer (tokens right of the
readout of the writer's argmax codes), A1 (the dictionary's own codes), A2 (A_writer after the G0 selective
repair at `--g0-threshold`, default 0.3), A1 after the same repair, exact pages; per language. Files:
`<out>/results.jsonl` (header line, a train line every 10 steps with loss over all units, loss over the units
that overlap the span, accuracies, learning rate, grad norm, wall seconds; an eval line per evaluation),
`<out>/ckpt.pt` (the writer at the last evaluation), `<out>/last_readouts.pt`.

The span arm with the cache: add `--cache-dir $CACHE` to cache the body's features of every (page, span
seed): the body then runs once per context instead of once per step. 2.8 MB per span context: 20,000 pages
x 4 seeds = 224 GB. With `--train-pages 8000 --span-seeds 2` it is 45 GB and the one-time precompute about
1.3 hours. Without the cache the body runs inside every step (the hours in section 5 assume this).

Before a long run: `--steps 20 --eval-every 20` once, read `steps_per_s` and `eval_seconds` from
results.jsonl, and scale the plan with them. If memory runs out: `--batch 8` (the trunk is gradient-
checkpointed for levels of 256 units or more by default: `--ckpt-from`).

Gate (go on): A_writer reaches half or more of A1 on the held-out pages (both in percent tokens right,
the overall figure of the last eval line), in the arm that matters (span). Report both arms against the
gate; the control arm shows how much the context buys.

### G5 (optional). Muon against AdamW at equal hours, on the span arm (about 1.1 days more)

```
HF_HUB_OFFLINE=1 uv run python scripts/writer_exp/train.py --release $REL --data $DATA --arm span \
  --steps 10000 --batch 16 --optimizer muon --lr 3e-4 --muon-lr 0.02 --warmup 500 --train-pages 20000 --out $OUT/g5_muon
```

Muon takes the trunk's and the two projections' matrices (orthogonalised momentum, Newton-Schulz, 5 steps,
scaled by sqrt(max(1, rows / cols))); embeddings, the heads' projections, biases, scales and norms stay on
AdamW. Keep Muon only if the held-out per-level accuracy or A_writer is higher than the AdamW run's at the
same wall-clock hours.

## 5. Expected card hours, and the assumptions

Assumptions (none measured on that card): the body's forward on a 1,027-token context in bf16 takes 0.3 s
(3.1 TFLOP; the XTX at about 10 TFLOP/s reached in HF's SDPA without flash); the writer's forward and
backward on one page take 0.3 s (97M parameters over 5,109 positions); a dictionary readout takes 0.05 s a
page; a body proposal (the repair loop) about as long as a body forward. If the card is faster or slower,
the hours scale; the 20-step probe gives the real rates.

| Gate | Work | Hours |
|---|---|---|
| G0 | 768 readouts + 768 body proposals + loading | 0.3 |
| G1 | 102 readouts + 102 proposals + loading | 0.2 |
| G2 span | 160,000 page-steps x (0.3 body + 0.3 writer) + 10 evaluations of 192 pages | 27 (1.1 days); with the cache: 7 precompute + 13 |
| G2 head64 | 160,000 x (0.03 body + 0.3 writer) + evaluations | 14 (0.6 days) |
| G2 none (optional) | 160,000 x 0.3 + evaluations | 13 |
| G5 | the same as G2 span | 27 |

## 6. The result naming rule

Every result is named with: the release name and its sha256, the step of the writer, the exam of the release
per language, the writer code commit, and the card hours:

```
W1_<gate>_<arm>_<release name>_sha256<first 16 hex>_<step>_exam<python>-<c>-<rust>_code<commit>_<hours>h
example: W1_G2_span_v2.0_sha25603e6a70491def073_step010000_exam90.1-88.0-92.3_codeab12cd3_27h
```

The release name, the sha256, the step, the exam and the commit are in the header line of results.jsonl
and in every json the gate scripts write; the hours are the wall seconds of the run over 3,600 (the last
train line's `wall`). A result whose header says `sha256: null` (run with `--no-verify`) or `train_source:
eval`, or whose dry-run label is on, is not a result.

## 7. What must not be done

- No training of the dictionary. The release is loaded with `requires_grad False` on every parameter, in eval
  mode; nothing in scripts/writer_exp writes to a release folder.
- No v1 codebook: only the release v2.0 (32 levels, 4,096 codes, width 384, Qwen tokenizer) is an input.
- No reporting of preview numbers as results: the `preview` release and every number printed with the DRY RUN
  label (the dry run of 5 December 2026 included) are plumbing checks, not results.
- Nothing runs before the owner calls the release v2.0: G0, G1, G2 and G5 wait for that folder.
- Never `--no-verify`, never `--train-source eval` (training on the held-out pages), never the writer on the
  dictionary's card (the RTX 3060 here belongs to the live training).
- Do not change the thresholds after seeing the numbers; if a different threshold is wanted, report it next
  to the first, both labelled.

## 8. What the dry run on this machine showed (DRY RUN, plumbing only)

On 5 December 2026 the whole path ran on the processor under an 8 GB cap (scripts/writer_exp/dryrun.py):
the preview release loaded with its sha256 verified (205,228,160 parameters, 32 levels, 5,109 units); the
dictionary's own codes of 16 held-out pages per language read out to 88.78 / 82.05 / 91.16 percent tokens
right against the manifest's exam of 86.19 / 83.61 / 89.41 (16 pages: noisy); the codes W1 trains on rebuild
the exam's z_q to 1.6e-06; the body's FIM markers are 151659 / 151661 / 151660 / 151662; contexts were cached,
G0 and G1 ran on 2 and 4 pages, three arms trained a tiny writer for three steps and were evaluated and
repaired. None of these numbers is a result. The live trainer's speed before and after is in the final
report of that dry run.
