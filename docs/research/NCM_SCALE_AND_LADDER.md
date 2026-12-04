# NCM at function scale, and a learn-to-code ladder

2026-12-04, evening. Study note for the owner. Nothing in here is built. No training was run.
Tags: [paper] = read in arXiv 2610.14162 (v1) full text; [code] = read in `reference/ncm`;
[lit] = other paper, cited; [measured] = measured on this machine today; [hypothesis] = unproven.

Sources read today: the paper end to end (main + appendices A to J; PDF text in `cache/papers/`);
the authors' released code (`models/next_concept.py` generate loop, `tokenization/vqvae_tokenizer.py`,
`quant.py`); the video https://youtu.be/pqUwAFhHUIs (17:41, transcript + 36 frames).

## 1. Measured: a Python function against our 48-token window

400,068 functions from the Python already on this disk (standard library, project venv, 105 era
venvs' site-packages; 26,000 files sampled; tokens counted with GPT-2, the codebook's tokenizer).
Script: `~/.hermes/cache/scratch/ncm_study/function_scale2.py`.

| | tokens |
|---|---|
| median, all functions | 149 |
| median, non-test functions (n = 289,793) | 141 |
| mean, non-test | 319 |
| p75 / p90 / p95 / p99, non-test | 336 / 736 / 1,163 / 2,619 |
| whole .py file: median / p90 | about 2,094 / 14,899 |

Share of non-test functions at or under a size: 48 tokens 20.1%; 96: 38.4%; 128: 47.0%;
192: 59.5%; 256: 67.9%; 384: 78.1%; 512: 83.9%; 768: 90.6%.
48-token windows per function: median 3, p75 7, p90 16, p99 55. Over our 16-window cap: 9.4%.

What a function is made of (Python tokens): operator/bracket 47.8%; name 32.6%; keyword 7.9%;
number 3.9%; indent 3.7%; string 3.1%; comment 1.1%. Distinct identifiers per function:
median 10, p90 25.

What the teacher actually wrote (9,323 training turns, exact lengths from the code_targets header):
new text or command: median 49, mean 85, p90 171, p95 319 tokens. One window 50%, two 31%,
3 to 4 windows 10%, 5 or more 9%. Function-sized (256+): 6%.
Old text to match: median 63, p90 334; over 48 tokens 57%.

## 2. Why 48: our codebook is the paper's summary-sized configuration [paper]

Table 5 of the paper: target length and levels per dataset. OWT 1,024 tokens / 32 levels /
111.2M params. LM1B 128 / 12. TinyStories 128 / 12. XSum 48 / 8 / 60.63M. WMT14 64 / 11.
Sudoku 89 / 12.

Our codec_v1: 48 tokens, 9 levels (4, 6, 10, 14, 20, 26, 32, 40, 48), 60.63M parameters. That is
the XSum (one-sentence summary) shape. The paper never uses a 48-token block for long text.
Trained by us for 24,001 updates in 12.3 hours (`runs/codec/summary.json`): window-exact 0.9035,
token-exact 0.9974 on its own validation. The paper's same-size XSum tokenizer saw 23.6 billion
token positions (120,001 updates x 4,096 x 48); its 1,024-token OWT tokenizer saw 61.7 billion.
Our position count is not recorded in the summary.

Codes per token: ours 200 / 48 = 4.2. Paper's 1,024 x 32 linear schedule: 16.0.
So NCM is an expansion in symbols (4x to 16x the tokens) bought down to K sequential steps.

## 3. What the levels carry, on our data [measured]

200 real edit texts through codec_v1, rebuilt after k levels: characters right 6% (1 level),
23% (3), 43% (5), 71% (8), 99% (9); texts exact 0 until level 9, then 144 of 200.
Script: `~/.hermes/cache/scratch/ncm_levels_demo.py`. The coarse levels are a blurred copy
(punctuation, then scattered key words), not a readable plan. The paper's own probe (App. H,
TinyStories, 12 levels) finds the first three levels keep the theme while names vary.

## 4. Whole-function exactness compounds [measured arithmetic]

If each token comes back right with probability p, a whole n-token text comes back right with p^n:
p = 0.9975 (our codec): 49 tokens 88.5%, 141 tokens 70.3%, 350 tokens 41.6%, 512 tokens 27.8%.
p = 0.999: 95.2 / 86.8 / 70.5 / 59.9. p = 0.9999: 99.5 / 98.6 / 96.6 / 95.0.
So function-level writing through a codebook needs about 99.99% per-token exactness, or a final
token-level pass instead of a final code level. [paper] their tokenizers: 98.79% to 100%.

## 5. Evidence that level-wise writing helps whole-answer tasks [paper] [video]

Sudoku (Table 3): NCM 25M, 12 NFE: 99.5 / 96.5 / 86.1 (easy / medium / hard). AR 25M, 128 NFE:
14.6 / 5.1 / 1.0. Best diffusion (FMLM+ 29M, 16 NFE): 97.7 / 92.8 / 81.3.
The video (independent mini reproduction on one DGX Spark, Hermes Agent driving it, 20,000
puzzles, 40 clues, 12 levels, 89 codes): NCM 58.1% solved at 58.7 ms; AR + KV cache 9.5% at
23.5 ms; masked diffusion 49.7% (16 steps), 60.7% (128 steps, 465 ms). His run 1 38.5%, run 2
with more training 52.6%, run 3 with conditioning corruption 58.1%.
His own reading on screen: "the codes are not human-readable ideas".
No code result exists for NCM: authors say "yet to test" (issue 17); a 27M NCM loses to a
same-size AR model on prefix-conditioned exact match, 51.0 vs 57.6 (memo level 3).
Wall-clock speedups in the paper are measured on one H100 80GB.

## 6. The ladder, checked against the literature

| rung (owner's words) | what exists | numbers | storage |
|---|---|---|---|
| learn what code is | the pretrained body | Qwen2.5-Coder-1.5B, never trained by us | 3 GB |
| learn how to code: self-contained problems, executable check | Reasoning Gym (2505.24760): 100+ procedural generators with verifiers and difficulty knobs; LiveCodeBench (ICLR 2025): LeetCode/AtCoder/Codeforces problems by release date, self-repair and code-execution tasks; CodeContests / APPS | StepCoder (2402.01391): DeepSeek-Coder-6.7B, RL from compiler feedback, MBPP 67.0 vs PPO 65.0; SFT on APPS+ alone dropped HumanEval 78.0 to 55.5. Absolute Zero (2505.03335), zero data, executor-validated self-play: coding 3B 51.2 to 54.9, 7B 56.6 to 61.6, 14B 60.0 to 63.6; 3B plateaus after about 200 steps | near zero if generated or streamed |
| compete on efficient code | BigO(Bench) (2503.15242, Meta, open source): fuzzing + profiling + regression infers time and space complexity of a Python function at 92% / 84%; 3,105 problems, 1.19M labelled solutions | "hundreds of CPU hours" for a full evaluation | low; CPU-bound |
| PR solving | R2E-Gym (2504.07164): 8.1K executable tasks from commits; SWE-smith (NeurIPS 2025): 50K synthetic bug tasks, each validated to break a test | R2E-Gym 32B: 34.4% pass@1 on SWE-bench Verified; SWE-smith 32B: 14.3 to 40.2 | heavy: repo environments |
| top of the ladder | OpenAI 2502.06807 | Codeforces rating o1 1673, o1-ioi 2214, o3 2724 (99.8th percentile) | not ours |

## 7. Where the ladder is weaker than it sounds

1. [lit] Every result above is 3B and up, mostly 7B to 32B, with full-model RL and thousands of
   rollouts. Gains shrink with size: Absolute Zero's 3B gains 3.7 on coding and stops early.
2. [hypothesis] RL needs a policy that sometimes passes. Our head solves 0 of 9 exam tasks and
   writes 20 of 100 texts right. At that pass rate the reward is all zeros and RL has no
   gradient. Order must be: supervised on solutions first, RL second.
3. [lit] A head that bypasses the body's own output layer starts below it (Dead Weights 2604.08335:
   16.8M head on Mistral-7B 60.5 vs 66.0). The ceiling of any head on the frozen 1.5B body is
   what that body can do with its own output layer. Not measured yet on function-level problems.
4. [hypothesis] LeetCode skill need not transfer to PR editing. Our teacher's own moves are
   small: median 49 tokens, 6% function-sized. Repo work is navigation plus small exact edits.
5. [hypothesis] NCM on code is a bet. The case for it is Sudoku-style global consistency. The
   case against: no code result, 8% codec round-trip on JSON-like text in a public repro, and
   our own 144 of 200 on real edits.

## 8. On "corrupt good code step by step" [lit] [hypothesis]

Nearest published things: SWE-smith breaks working code and keeps only breaks that fail a test
(a source of repair tasks, not a graded noise ladder). NCM's conditioning corruption corrupts
what the writer sees, not the target; it is the paper's largest ablation, and +5.5 points in the
video's run. StepCoder's curriculum completes code from the end backwards. A graded ladder from
perfect to garbage as a training signal for an NCM head: not found in the literature; hypothesis.

## 9. Cheapest tests, in order. None run

1. Body cold: Qwen2.5-Coder-1.5B with its own output layer on 200 function-level problems.
   Gives the ceiling for every head. About an hour of GPU. Nothing stored.
2. Codebook at function scale: 512 tokens, 16 levels, code-trained; report per-token and
   per-function exactness. Needs a training budget decision first (section 2).
3. Writer vs plain fine-tune on the same function-level data; pass@1 on held-out problems.

Falsifiers not yet run: all of section 9.

## 10. Block size: coverage of non-test functions (289,793; `function_cdf.py`, counts saved in `function_tokens.npz`)

| block | functions that fit | leftover |
|---|---|---|
| 512 | 83.9% | 16.1% |
| 640 | 87.9% | 12.1% |
| 768 | 90.6% | 9.4% |
| 896 | 92.5% | 7.5% |
| 1,024 | 93.9% | 6.1% |
| 1,152 | 94.9% | 5.1% |
| 1,280 | 95.8% | 4.2% |
| 1,536 | 97.0% | 3.0% |
| 2,048 | 98.3% | 1.7% |

Largest functions seen: 72,279 tokens down to 19,075 (ten largest). Owner's rule (2026-12-04): pick the
size that covers 90 or 95%; whatever does not fit gets a fix mechanism.
Whole-block exactness if each token is right with probability p: p = 0.9975 (our codec today):
14.6% of 768-blocks, 7.7% of 1,024-blocks. p = 0.999: 46.4% / 35.9%. p = 0.9999: 92.6% / 90.3%.
Codes per block on the paper's linear schedule (1 code up to L codes): 25 levels 12,812; 32 levels
16,400; 36 levels 18,450 for L = 1,024. Sequential passes: 25 / 32 / 36 instead of 1,024.

Released checkpoints (HF `hazyresearch/ncm-checkpoints`, MIT, checked 2026-12-04): tokenizers for
xsum (48 tokens), wmt14 (64), sudoku (89), lm1b (128, 12 levels, 111.40M), tinystories (128). The
`owt` folder holds only a TODO: the 1,024-token / 32-level tokenizer is NOT released. No ready-made
function-scale codebook exists; it would have to be trained.

## 11. Turbo-dLLM, arXiv 2609.19242 (Suresh, Chaturvedi, Kang, Shroff, Khare, Kumbong, Mirhoseini)

Two NCM authors (Khare, Kumbong) are on it. Read: abstract, sections 1 to 4, appendices L and M,
repo tree (1,936 files), the DFlash2 guide, `fast_dllm_v2.py`, `schedules/block.py`.
- Block diffusion LM: autoregressive across blocks, parallel denoising inside a block. Training
  objective separates over target blocks: each target block is a corrupted copy conditioned on the
  clean prefix. Block parallelism puts each corrupted-block computation on one rank; CSBP adds
  context sharding of the clean prefix. Gradients identical to standard training.
- Numbers: 16 H200, 256K context: 1.18 to 1.45x SFT throughput, 1.27 to 1.33x AR-to-BDLM
  conversion; 1.61x at 512K; DFlash2 drafter training 2.48x (512K) and 7.59x (1M) on 8 H100.
  12-hour DiffusionGemma 26B-A4B SFT: higher pass rates on SWE-bench Verified and Terminal-Bench Lite.
- Fast-dLLM v2 objective (from the code): one blockwise Bernoulli draw makes two complementary
  views; every supervised token is masked in exactly one view; labels shift one row to match the
  next-token loss. It converts an AR checkpoint; same vocabulary, no codebook.
- DFlash2 (guide): a draft model trained from frozen verifier features; feature capture is a
  separate pass over the data; default 1,000 optimizer steps; exported with block size 8 and served
  through vLLM or SGLang as a speculative decoder (the verifier keeps the final say).
- Limits for us: GPU bundles are qualified for SM90 (H100/H200) only; the portable package covers
  config, data preparation and CPU validation. Algorithms are plain PyTorch and readable. All
  reported speedups are multi-GPU at 128K to 1M context; nothing measured on one small GPU.
- What transfers to this project: (a) overflow = chain blocks left to right, each conditioned on
  the clean prefix, parallel inside; (b) training from cached frozen-body features is the same
  pattern as our body-state cache; (c) a parallel writer can be used as a draft with the body's own
  output layer verifying, so correctness is not lost; (d) no codebook means no exactness ceiling.
- Not transferable: distributed block parallelism (we have one GPU), H100-class speedups.

## 12. Do the coarse codes already carry code concepts? (measured 2026-12-04, GPU, `concept_purity.py`)

2,000,000 real 48-token windows from our Stack corpus, frozen codec_v1. For each concept (regex on the
window text): share of the concept's uncertainty removed by knowing ONE level-1 code slot (mutual
information / entropy), and the purest single code. Control: same on shuffled codes.
Result files: `~/.hermes/cache/scratch/ncm_study/concept_{purity.json,codes.npy,labels.npy,rows.npy}`.

| concept | windows containing it | uncertainty removed by one level-1 code | purest level-1 code |
|---|---|---|---|
| function def | 10.7% | 22.1% | code 519: 100.0% of 1,062 |
| for loop | 4.6% | 21.0% | code 280: 99.4% of 1,394 |
| import | 3.2% | 32.2% | code 1491: 99.8% of 937 |
| class def | 1.9% | 18.4% | code 4018: 41.3% of 1,583 |
| decorator | 2.5% | 16.0% | code 2548: 99.6% of 541 |
| if / elif | 13.8% | 15.2% | code 657: 99.9% of 1,910 |
| self | 24.8% | 15.4% | code 1211: 99.9% of 759 |
| call | 62.0% | 18.6% | code 63: 100.0% of 807 |
| assignment | 49.9% | 14.7% | code 653: 100.0% of 930 |
| return | 8.1% | 13.4% | code 235: 99.1% of 2,487 |
| while loop | 0.4% | 8.2% | code 2160: 7.3% of 919 |

Control (shuffled codes): 0.1% to 0.8% for common concepts (up to 3.6% for the rarest, finite-sample).
Level 3 slots (10 to 13): lower on common categories (function 8.9%, if 5.3%, assignment 4.3%), about
equal on rare ones (import 22.1%, while 12.5%, yield 13.7%).
Level-1 slot 0 usage: 3,135 of 4,096 codes alive; 1,319 codes with 500 or more windows; top 10 codes
cover 8.3% of windows; one code (2907, deep indentation) covers 34,249.
Reading: coarse codes carry syntax categories without being taught; one of four codes removes about
a fifth of the uncertainty for function, loop, import. Not measured: the four codes jointly; any
1,024-token block; algorithm-level meaning. Codebook size: the 48-token table is not saturated
(3,135 live codes); for a whole-function block the single level-1 slot has to cover far more kinds,
so 8,192 (the paper's LM1B choice) is an open question, not a conclusion.

## 13. Level schedule: the paper's own ablation (Figure 10, page 27, read from the rendered page)

TinyStories, 128 tokens, 12 levels, final generator perplexity after 10k steps (lower is better):
exponential (doubling) 57.7; quadratic 59.6; cosine 77.8; linear 89.4; logarithmic 169.2;
square-root 196.7. Schedules that put few codes early and many late win; the opposite loses.
The paper's main models use the straight line anyway. Not measured on code, not at 1,024.
Figure 9 (number of levels, straight line 1 to 128): final perplexity K=4 322, K=8 149, K=16 101,
K=32 80; all reconstruct at least 99.95% of tokens.
Owner's proposal 2026-12-04 evening: iterative subdivide by powers of two (1,024, then 512 per code,
down to 1) = the exponential schedule = 11 levels for 1,024 (1, 2, 4, ..., 1,024; 2,047 codes).
Alternative keeping 32 passes: quadratic, codes k^2 (1, 4, 9, ..., 1,024; 11,440 codes).
Correction recorded: I had advised against doubling from reasoning alone; the paper's ablation says
the opposite for generation quality. Schedule choice for v2 awaits the owner.

## 14. Cost of each schedule by Monday 2026-12-07 09:00 (computed 2026-12-04 19:07 IST, 61.9 hours)

Cost model: per code a nearest-code search of 2 x 4,096 x 384 = 3.15 MFLOP; per token a decoder block
plus the 50,304-word output layer = 42 MFLOP; training = 3 x forward. Sustained speed taken from the
v1 run's measured range (fp32, 3.9 to 7.2 TFLOPS; bf16 assumed x2, unmeasured). Script:
`research/ncm-codebook-study/scripts/schedule_cost.py`.

| schedule | codes per block | compute vs doubling | tokens by Monday, fp32 | bf16 (assumed) |
|---|---|---|---|---|
| doubling, 11 levels | 2,047 | 1.00 | 6.1 to 11.1 B | 12.1 to 22.3 B |
| geometric x1.25, 32 levels | 5,109 | 1.19 | 5.1 to 9.3 B | 10.1 to 18.6 B |
| quadratic, 32 levels | 11,440 | 1.60 | 3.8 to 7.0 B | 7.6 to 13.9 B |
| straight line, 32 levels | 16,400 | 1.91 | 3.2 to 5.8 B | 6.3 to 11.6 B |

Geometric x1.25 (ratio 1024^(1/31) = 1.251): level 1 one code for 1,024 tokens, level 17 has 36 codes
(28 tokens each), level 32 has 1,024. Pure doubling cannot give 32 levels: that would need a block
of 2^31 tokens. Paper budgets for reference: 1,024-token codebook 61.7 B tokens (99.99% exact);
48-token XSum codebook 23.6 B tokens (99.79% exact, Table 1); ours 0.074 B tokens (24,001 steps x 64
windows x 48 tokens; 99.74%). Correction 2026-12-04 20:30: the "2.0 B" used here until tonight is
the size of the sampled corpus, not the amount v1 was trained on (section 16).

## 15. Measured training speed of the v2 shape (2026-12-04 19:41 to 19:50, `bench_codec_v2.py` in scratch)

Real model (`reference/ncm` VQVAE, 60M arm, 1,024 context, 4,096 codes), real windows from
`windows_final.npy`, batch 8 blocks, 3 warm + 8 timed steps, GPU otherwise idle. 32-level model is
111.20M parameters (v1: 60.63M) because every level adds its own small projections.

| shape | precision | tokens/s | s/step | power | peak VRAM |
|---|---|---|---|---|---|
| D, 32 levels x1.25 | fp32 | 12,720 | 0.644 | 166 W | 8.89 GB |
| D | fp32 + tensor cores | 20,516 | 0.399 | 142 W | 8.89 GB |
| D | bf16 math, fp32 weights | 27,786 | 0.295 | 133 W | 7.85 GB |
| B, 12 levels x1.88 | fp32 | 21,309 | 0.384 | 157 W | 8.02 GB |
| B | bf16 | 42,900 | 0.191 | 118 W | 7.09 GB |

Isolated GEMMs on this card: output head 6.6 / 11.1 / 21.2 TFLOP/s, code search 6.0 / 7.6 / 15.5
(fp32 / TF32 / bf16). The whole step gains less (x2.18 for D, x2.01 for B) because it is not
GEMM-bound: profile of one D step lists 648 `copy_`, 317 elementwise, 128 mse-backward, 42
conv-backward calls; GPU reads 100% busy at 118 to 143 W of 170 W.

What did NOT help (measured): batch 32 with a chunked loss (26,017 tok/s for D); a Triton fused
linear-cross-entropy (Liger) at batch 8 (21,733), at batch 16 only 28,894 (+4%) though VRAM falls
7.85 to 3.71 GB; `torch.compile` on the reference quantizer (graph break on a random draw at
`quant.py:461`, recompile limit hit because every level has its own length); batch 16 without a
chunked loss = out of memory.

Early parity, 150 steps, same seed and batches, both judged in pure fp32: fp32 arm eval CE 4.7056,
37.82% tokens right; bf16 arm 4.7771, 37.88%. Long-run exactness under bf16 remains unproven.
Loss rose from step 50 to 150 in both arms (lr 1e-3, batch 8): the real run's LR needs settling.

CORRECTION of section 14: its cost model counts only GEMMs. Measured, D costs 1.54x B in bf16
(1.68x in fp32), not 1.19x; and both run slower per token than v1's 25 to 45k. Tokens by Monday
09:00 with a 2-hour build: D bf16 5.9 B (10% of the paper's 61.7 B), B bf16 9.1 B (15%), D fp32
2.7 B, B fp32 4.5 B. The remaining lever is restructuring the quantizer loop (batch the per-level
searches, fuse the EMA updates): unmeasured, estimated up to 2x.

## 16. Does more training buy accuracy? (2026-12-04 20:30, from `runs/codec/train_log.jsonl` and the paper's Table 1)

v1 saw 73.7M tokens (24,001 steps x 64 windows x 48 tokens), not 2.0 B: 2.0 B is the corpus size.
Its 13 evaluations: windows exact 86.80% at 7.7M tokens, 89.80% at 15.4M, best 90.55% at 46.1M,
90.35% at 73.7M; tokens 99.650 / 99.720 / 99.750 / 99.740. Log-log fit of error against tokens:
exponent 0.03 (R^2 0.00), flat after about 15M tokens; first-to-last average -0.13. Paper Table 1:
OWT (1,024 tokens, 61.7 B) 99.99; LM1B (128, 16.4 B) 99.86; TinyStories (128, 13.1 B) 99.98; XSum
(48, 23.6 B) 99.79; WMT14 (64) 98.79; Sudoku 100; codebook utilisation 62 to 90%. No token-budget
curve for the tokenizer is published; the 1,024 curve will first be measured by v2. Time and
compute are linear in tokens (27,786 tok/s for D in bf16: 1 B = 10.0 h, the paper's budget = 26
days non-stop), memory is flat (7.85 GB). Effective batch was 64 windows in v1 against the paper's
4,096; D6 showed batch statistics move window exactness by 19 points, so v2 needs accumulation.
