# NCM deep dive: four levels, and what it changes for Chintak

2026-12-03. Four parallel literature passes (paper; lineage; citing work and the
degradation literature; adjacent agentic-code work). Full memos in
[`docs/research/lit/`](lit/): `ncm_level1_paper.md`, `ncm_level2_lineage_raw.txt`,
`ncm_level3_citing_and_degradation.md`, `ncm_level4_agentic_code.md`.
Every number below is from those memos, each with its arXiv id.

## 0. Correction of the anchor

The campaign notes carried the wrong paper. The NCM paper is
**arXiv 2610.14162, "Next-Concept Modeling: Fast, Parallel Coarse-to-Fine Text
Generation"** (Kumbong, Khare, Mlauzi, Woen, Ding, Buchanan, Arora, Mirhoseini,
Ré; Stanford Hazy Research and Together AI; 9 Oct 2026; code
github.com/HazyResearch/ncm, weights `hazyresearch/ncm-checkpoints`).
arXiv 2510.06500 is a LUX-ZEPLIN detector paper; the title "The Mystery of
Low-Loss Degradation in Large Concept Models" does not exist; "low-loss
degradation" appears nowhere in the NCM paper. What the campaign remembered as
that phenomenon is real, but it lives in Meta's LCM line (section 2).

## 1. What NCM is, and how it was trained (level 1)

- **Target = next scale, not next sentence.** A multiscale residual VQ-VAE
  maps L tokens into K levels of discrete codes (level k has l_k codes,
  l_1 < ... < l_K = L). The generator predicts all l_k codes of level k in
  parallel, conditioned on the cumulative reconstruction of the levels below.
  K = 8 to 32 steps. "Concept" = the information in the coarse levels.
- **No SONAR, no regression head.** Codes are discrete (4k to 8k per level); the
  generator is a softmax classifier trained with cross-entropy. MSE exists
  only inside the tokenizer (commitment and codebook losses).
- **Sizes.** Tokenizer 36 to 144M, trained alone, then frozen. Generator
  88 to 120M (12 blocks, width 768, block-diagonal attention); scaling probe
  97M / 317M / 725M on one frozen tokenizer.
- **Training recipe (generator):** weighted CE over levels (w_k proportional
  to l_k^-alpha, alpha <= 1; alpha = 1.5 hurts slightly); AdamW(0.9, 0.95),
  weight decay 0.1, grad clip 1.0, peak LR 3e-4 to floor 3e-5, warmup 500 to
  1,000, global batch 256 to 2,048 sequences, 50k to 350k updates, dropout 0.1,
  BF16, torch.compile. Curriculum only for conditional tasks (unpaired text
  first, then pairs). No diffusion loss, no contrastive loss, no RL.
- **The number-one ablation: conditioning corruption.** All levels are trained
  teacher-forced in one pass with clean labels, while a fraction of the
  conditioning codes is replaced by uniformly sampled codes (mean rate 0.5,
  linearly decreasing across levels). Moderate corruption "greatly improves"
  generation; too much destroys the conditioning signal. This fixes exposure
  bias: training on clean codes versus inference on its own codes.
- **Results:** Gen-PPL better than the strongest diffusion LM on LM1B at 21x
  the speed (matched parameters); OWT 10x; XSum 31x at matched ROUGE-L; Sudoku
  beats AR and diffusion at every difficulty with fewer function evaluations.
- **Reported failure modes:** tokenizer swaps named entities, numerals,
  diacritics, markup (reconstruction 98.8 to 100%); errors accumulate across
  levels; intermediate quality is not monotonic; artifacts at coarse-level
  transitions. **No optimizer instability is reported for the head**: it is a
  vanilla AdamW CE classifier.

## 2. The lineage, and where "low loss, bad output" actually lives (level 2)

- **Large Concept Models (2412.08821, Meta, Dec 2024).** Concept = SONAR
  sentence embedding; 1.6B trained on 1.3T tokens, scaled to 7B on 2.7T.
  Base-LCM regresses the next embedding with MSE: it has the **lowest L2
  (0.177 vs 0.233 to 0.240) and the worst output** (contrastive accuracy 72.4
  vs 80.2 to 81.1; LCM-BLEU -0.105 vs +0.98/+1.14; coherence after tuning 0.482
  vs 0.968). Diagnosis: with many valid continuations, MSE predicts their
  average, "which may not correspond to any relevant point in SONAR space."
  Fixes that worked: a diffusion objective over embeddings (One/Two-Tower), or
  Quant-LCM, discrete residual-VQ codes over SONAR.
- **SONAR-LLM (2508.05305).** Predict the next sentence embedding, decode with
  the frozen SONAR decoder under teacher forcing, and apply **token-level CE
  through the frozen decoder**. Coherence 6.0 vs 1.3 (MSE-LCM) vs 2.9
  (diffusion-LCM) at 900M; needed a higher LR (1e-3 vs 5e-4). Unfreezing only
  the decoder interface lifted NIAH exact match 21.6% to 99.7%. Their stated
  limit: contrastive CE matters for "code or math generation."
- **ConceptLM (2602.08984) and NCP-ArchPreview (2609.10715).** Discrete VQ over
  the trunk's own hidden states; the concept module predicts future concepts
  that condition token generation; tokens condition on the *predicted* concept
  (no leakage). NCP: 8.9B trunk, 17M VQ module, reaches OLMo-3-7B loss with
  51.3% of the tokens. Closest published precedent for "small concept module
  over a large trunk."
- **Dynamic LCM (2512.24617).** Stability at the token/concept seam needs
  decoupled muP (per-component LR and init scaling), QK-norm, Adam eps scaled;
  the learned boundary detector was unstable and became rule-based.
- **HiLP (2608.05806).** Latent prediction as a *training-only* auxiliary keeps
  inference token-level: HumanEval pass@1 8.77 (NTP) to 11.33 at small scale.
- **Diffusion and latent reasoning:** LLaDA (2502.09992), Dream (2508.15487,
  initialized from an AR donor, 0.6T tokens, beats LLaDA and its donor on
  constraint tasks: Sudoku 81.0 vs 21.0), recurrent-depth latent reasoning
  (2502.05171, 3.5B, 800B tokens). **Patchifiers:** MEGABYTE (2305.07185),
  BLT (2412.09871, entropy-based patches, 8B/4T bytes), H-Net (2507.07955,
  learned chunking, largest gains in code and DNA).

**Patterns across the lineage.** (1) Discrete codes or CE-through-decoder beat
regression to a continuous target, every time it was tried. (2) Condition on
the model's own predictions (corruption, predicted concepts), never on clean
ground truth alone. (3) The seam between a frozen body and a new head is where
instability lives: normalization (robust scaling, L2, QK-norm), init and LR
scaled per component. (4) Loss is never the evidence; reconstruction, Gen-PPL,
ROUGE, or task score is. (5) Coarse units lose exact strings; identifiers need
a raw-token side channel. (6) A training-only latent objective is the cheapest
win when inference must stay token-level.

## 3. What cites NCM, and the reproduction record (level 3)

Eight weeks old, zero citing papers on Semantic Scholar. The empirical record
is in the repo's issues: quality reproduces on three GPU types (WMT14 22.61 vs
22.6 BLEU; XSum and Sudoku within 0.1); **wall-clock does not reproduce from
the released code, and a same-shape eager AR transformer matches or beats NCM
at batch 64 and above** (#26); a 12 GB from-scratch reproduction leaves a 1.4x
tokenizer gap and found that most of the recipe's gain was the learning rate
(#30); the codec round-trips sentences at 99.9% but **pipe/JSON-like text at
8%** (#19); a 27M NCM **loses to a same-size AR model on prefix-conditioned
exact match (51.0 vs 57.6%)**; the authors say coding is "yet to test" (#17).
Training code is not released; the corruption schedule is under-specified.

The degradation literature that matters for us is LCM's (section 2) plus two
more: "Hacking Generative Perplexity" (2606.08417) shows a sampler can score
Gen-PPL 19.6 while producing incoherent text, so a single scalar under a frozen
scorer is gameable by collapse; and the Step-Rejection and task-audit results
below.

## 4. Agentic code editing with small or frozen models (level 4)

- **Trajectory counts that worked:** SWE-Gym (2412.21139) 491 pass-filtered
  trajectories: 7B 1.8 to 10.6, 32B 7.0 to 20.6. SWE-smith (2504.21798)
  100 to 5k pass-filtered trajectories: 14.3 to 40.2 (32B); resolved-only
  beats unfiltered up to about 1.6k. Skywork-SWE (2506.19290): log-linear in
  trajectories, no saturation at 8k. OpenSWE (2603.13023): 13k curated
  trajectories from a 32B **base** model: 62.4.
- **Integrity filters are mandatory at any scale** (Open-SWE-Traces): drop
  test-suite edits, git-history reads (reflog/log/diff/blame), empty patches,
  max-turn terminations, malformed tool calls. Cap 2 trajectories per task
  (SWE-Gym); uncapped data biases toward easy tasks. A 1.5B to 7B model needs
  the format before it needs reasoning: base models in loops fail by not
  calling tools, malformed calls, looping, and stopping early.
- **RL that worked** (DeepSWE, SkyRL-Agent 2511.16108): 8 rollouts per task,
  fully on-policy, leave-one-out advantage, no reward-std, no KL, no entropy
  loss (entropy loss caused collapse), clip-higher, mask truncated and
  timed-out trajectories, reward only on deliberate submit, hints on tool
  failure. DeepSWE: 23 to 42 pass@1 in about 200 steps. **RL on top of
  teacher-distilled SFT stalled after 100 iterations** (DeepSWE section 6):
  pre-register a fallback (step-masked rejection FT, 2605.10674).
- **Reward hacking:** models modify tests on 49 to 79% of conflicted tasks
  (ImpossibleBench 2510.20270); hidden read-only tests are the guard. **74% of
  tasks a 9B never solves contain a test that rejects correct fixes**
  (2611.30207): task audits are part of the method.
- **Heads on frozen LMs:** Multi-Head Latent Control (2607.14277) reads the
  final layer for one decision and a **middle layer** for another; Dead
  Weights (2604.08335) L2-normalizes hidden states at relative depth 0.9, and
  a fresh 16.8M head on Mistral-7B scores 60.5 on MMLU vs 66.0 for the
  pretrained head: a head that bypasses the LM head forfeits the output prior.
  VLA grafting (VLA-Adapter 2509.09372, pi0.5): a head trained with backbone
  fine-tuning collapses when the backbone is frozen; RL with the VLM frozen
  and only a ~300M expert updated is the working pattern. ToolGen
  (2410.03439): one virtual token per tool, staged training, and a general-data
  mix (GSM8K 1.7 to 62.0 when mixed).

## 5. What we did not do, what we did, what we should do

**Did not do (and the field says it matters):**
1. A discrete action target with cross-entropy. pl001 and pl006 trained
   token-level on reassembled code streams: the LCM MSE pattern, a scalar
   satisfied by averaging. NCM, Quant-LCM, ConceptLM, NCP all train a
   classifier on codes; SONAR-LLM trains CE through the decoder.
2. Conditioning corruption / predicted-history training.
3. Integrity filters on teacher trajectories (test edits, git shortcuts,
   max-turn exits) and a per-task cap.
4. Measure the base trunk's zero-shot behaviour in the harness before
   training anything on it.
5. Seam hygiene: which layer the head reads, normalization, per-component LR.
6. Tie the action head's output to the trunk's embedding prior.

**Did do (and the field confirms it):** judge-decided functional evaluation
(execution reward is the field's reward); pass-filtering at small data; the
load-bearing calibration, which is exactly the task audit the field found
necessary (false-negative tests); one fresh session per episode; a real
harness (switching scaffolds costs 2 to 5 points); transcripts persisted per
turn.

**Should do, in order (this supersedes the pl007 plan of this afternoon):**
1. Base trunk zero-shot in the harness with few-shot action examples; log
   valid-call, loop, and early-stop rates. If valid calls are under 30%, the
   head's first job is format, not reasoning.
2. Head objective: cross-entropy over the action token sequence (tool name,
   typed arguments, exact old/new text as raw tokens), never a continuous
   target. Tie or initialize the output from the trunk's embedding matrix.
   Read a middle layer and the final layer, L2-normalized; ablate on a 200
   episode dev split.
3. Train with conditioning corruption of the action history (NCM's mean 0.5
   as the starting point), tool observations masked from the loss, one action
   per step as the target.
4. Teacher data: integrity filters, then pass filter, cap 2 per task; mix 30%
   general code tokens.
5. Optimizer from NCM: AdamW(0.9, 0.95), wd 0.1, clip 1.0, peak 3e-4 to floor
   3e-5, warmup 500 to 1,000, BF16. Gate on judge pass rate, never on loss;
   log action-vocabulary utilization and per-sample entropy as collapse alarms.
6. RL only after the SFT head passes something: DeepSWE/SkyRL settings, hidden
   read-only tests, reward on submit only, and the documented stall fallback
   pre-registered.
7. Positioning for the write-up: NCM has no coding result and loses to a
   same-size AR model on exact-string prefix tasks (codec 8% round-trip on
   JSON). Our contribution is the formulation that keeps exact strings on a
   token channel while the head learns the loop: an action policy over a frozen
   trunk, judged by tests, with the failure ledger as evidence.
