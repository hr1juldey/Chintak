# 11x. WRITER_EXPERIMENT_V2.md (180 ln; the XTX operator document) and KOLKATA_CODEBOOK_SPEC.md (262 ln; 6 Dec 2026), first-hand

## WRITER_EXPERIMENT_V2: card hours and gates for W1 (written for the 32-level release; now 48 levels)
- Frozen: the codebook release v2.0 (weights.pt 1.02 GB, 205,228,160 parameters) and the body. Trained: the
  writer only, about 97M at width 768, 12 layers (L9-13). No result in it; the gates decide.
- Environment: pure PyTorch under ROCm; bf16 autocast over float32 weights; no flash-attention, no vLLM, no
  quantisation; `HF_HUB_OFFLINE=1`; the body's weights are about 3.1 GB of bf16 safetensors.
- Inputs: eval_v2.npz (256 pages a language, 3 MB); training pages from The Stack parquet (one 200 MB Python
  file gives about 40,000 pages); scratch at least 50 GB when span features are cached (L28-37).
- Gates and commands (L43-124): G0 repair loop's two rates on 768 held-out pages (0.3 h): go on at fix rate
  0.5 or more with false-fix 0.001 or less; G1 ceiling of dictionary plus repair on 102 pages (0.2 h);
  G2 the writer in two arms: span `--steps 10000 --batch 16 --lr 3e-4 --warmup 500 --train-pages 20000
  --span-seeds 4` and head64; go on when A_writer reaches half or more of A1 (tokens right); G5 Muon
  (`--optimizer muon --muon-lr 0.02`) against AdamW at equal hours.
- Feature cache: 2.8 MB a span context; 20,000 pages x 4 seeds = 224 GB; 8,000 pages x 2 seeds = 45 GB with a
  one-time precompute of about 1.3 hours.
- Expected card hours on the XTX (L126-141), assumptions none measured on that card (body forward on a
  1,027-token context 0.3 s = 3.1 TFLOP at about 10 TFLOP/s; writer forward and backward 0.3 s a page over
  5,109 positions; readout 0.05 s a page): G0 0.3; G1 0.2; G2 span 27 h (1.1 days), with the cache 7 h
  precompute + 13 h; G2 head64 14 h; G2 none 13 h; G5 27 h.
- Result naming (L143-156): release name, sha256, step, exam per language, code commit, card hours; a header
  with `sha256: null` or `train_source: eval` is not a result.
- Must not (L158-169): no training of the dictionary; no v1 codebook; no preview numbers as results; nothing
  before the owner calls the release v2.0; never the writer on the dictionary's card; thresholds never
  changed after seeing the numbers.
- Dry run of 5 December (DRY RUN): the dictionary's own codes of 16 held-out pages read out to 88.78 /
  82.05 / 91.16 (16 pages: noisy); the codes W1 trains on rebuild the exam's z_q to 1.6e-06.
- Scale note for the page: these hours are for 5,109 codes a page; the 48-level release has 21,493 (4.2x),
  so the writer's cost a page rises about fourfold unless only a span is authored (estimate).

## KOLKATA_CODEBOOK_SPEC: the owner's words and the measured trajectory (line refs = the file)
- Owner (L3-8): "create the new codebook with all the bells and whistles that we have actually found
  working, fully working"; "support more languages if they want, or support these three, that is up to
  them"; "reach 99% by the end of Tuesday no matter what"; "we will not do any smoke test for them. Their
  computer, their headache. We will only write the specification that is needed."
- The target and the honest numbers (L16-33), 256 held-out pages a language: 32 levels at 1.25 billion tokens
  87.13 / 84.92 / 89.89 (Python / C / Rust); with 16 appended full-resolution levels before training them
  92.07 / 90.19 / 94.62; after 8 updates 94.11 / 91.81 / 95.80; the encoder read with no codebook at all
  93.1 / 93.4 / 95.6. "The encoder itself decodes only 93 to 96 tokens in 100 even with no dictionary in the
  way. So 99 is not a codebook number alone."
- The model, proven (L35-45): block 1,024 tokens; tokenizer Qwen2.5-Coder-1.5B (vocabulary 151,936); encoder
  width 384 made of embedding and a Conv1d cascade only (no transformer); readout: the only transformer, 10
  layers; 32 levels in a geometric ladder x1.25; 4,096 codes a level; per level mixers, group-norm of 8,
  straight-through only at level 1; pre-quant dropout 0.25; EMA decay 0.99; base commitment pull 0.25.
- Training, proven (L47-53): micro-batch 8 pages, 32 micro-steps an update (256 pages = 262,144 tokens);
  3e-4 with 500 warm-up then divided by the square root of the update; AdamW (0.9, 0.95), weight decay 0.1
  on matrices; bf16 autocast over float32 weights; seed 0; LossGuard.
- Data (L55-68): `bigcode/the-stack-dedup` (gated: the downloader's own account and token; "Mumbai's token is
  not shared"); one block in four packed short files; mixture per 40 blocks Python 20, C 14, Rust 6; about
  42 MB of parquet an hour.
- Trajectory (L70-88): 0.04B tokens 39.7 / 52.9; 0.12B 67.0 / 75.4; 0.20B 74.2 / 86.3; 0.43B 80.2 / 80.8 /
  86.2; 0.60B 84.9 / 83.0 / 88.5; 0.80B 86.2 / 83.6 / 89.4; 1.01B 86.7 / 84.5 / 89.8; 1.25B 87.1 / 84.9 /
  89.9. "A run is on track when it is within 0.5 of these numbers at the same token count."
- Speed and memory on the 3060 (L86-88): 0.68 s a micro-step of 8,192 tokens (median 12,086 tokens a
  second), about 24 s an update, 7.92 GB on the card, 29.4 hours for 1.25 billion tokens; codes in use 95.7%
  after 30 hours.
- The two later changes (L90-97): commitment pull 10 for every level at about 0.9 billion tokens (step
  107,446); then 16 full-resolution levels appended (32 to 48) and the fine pull (levels 1 to 24 at 10, 25 to
  48 at 20, base 15): the exam jumped as above; 8.33 GB; every old tensor kept bit for bit.
- What did not work (L99-109): more codes a level (8,192, 16,384): no gain on unseen pages; 36 levels
  instead of 32: +0.4; a pull weighted by what each level contributes: raised the drift reading; Kolkata's
  first run collapsed to one code a level (micro-batch 2 = 512 vectors a level a step against our 8,192: no
  warm-up, tiny dictionary init, dead-code restarts); a 64-level ladder reads 83.5 with k-means alone
  against 78.6 for 32 levels: "the better shape on paper. Nobody has trained it."
- Stages (L129-172): Stage 1 the 32-level ladder from scratch, about 24 to 30 card-hours; Stage 1b the
  uniform pull; Stage 2 the 16 appended levels and the fine pull, about 10 minutes of work; judge the young
  levels "kept or gained"; owner: "give it some time, around 12 hours or 36 hours; it will gain those words
  and those features anyway".
- CUDA to HIP, what is known to break, 11 items, none verified there (L194-242): the device is named `cuda`;
  `expandable_segments:True` crashed the HIP allocator on ROCm 7.2.4 (pytorch issue 200608); bf16 autocast
  works but operators may fall back to float32; TF32 switches have no effect; stock SDPA runs the unfused
  math path on RDNA3 (AMD's flash backends are CDNA-only); MIOpen compiles the encoder's Conv1d at first
  call (needs a writable HOME; never let an odd shape go first: pytorch issue 165141); no torch.compile or
  Triton; random numbers differ (compare within 0.5 a language); `rocm-smi` / `amd-smi`; torch 2.15.0
  generation, Python 3.12; LossGuard not to be loosened.
- What comes back (L245-254): one line a milestone in the room; the HIP findings once; a release when a
  language passes 92 (`scripts/codebook_freeze.py`); the last checkpoint when done or stuck.

## For the architecture page
- Stage 0 of the training ladder is fully specified and measured (codebook, 29.4 card-hours to 1.25B tokens
  on the 3060; 24 to 30 on the XTX); the writer stage has commands and estimated hours but no result.
- The two ways the plan is honest about scale: the codebook side is nearly solved by appended levels; the
  encoder and readout capacity is the rest ("measure, do not assume").
- HIP is secondary: everything that touches the device is listed, the code has no compiled kernels.
