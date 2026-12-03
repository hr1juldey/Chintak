# Memo — Small heads/policies over frozen or small LMs for agentic code editing (Level-4 adjacent literature)

Context: Chintak/LNCM plan — a 64M head over a frozen Qwen2.5-Coder-1.5B **base** trunk emitting the next action (read/edit/bash JSON) in a Pi-style harness; SFT on judge-filtered glm-5.3-flash teacher trajectories, then GRPO-lite with pytest fail-to-pass reward. Numbers are pass@1 on SWE-bench Verified unless stated. Items I could not confirm from a primary source are marked UNVERIFIED.

## 1. Trajectory / teacher-data pipelines

| Pipeline | Tasks | Trajectories trained on | Teacher / filter | Result |
|---|---|---|---|---|
| SWE-Gym (arXiv 2412.21139) | 2,438 tasks, 11 repos | 491 (OpenHands scaffold) | GPT-4o + Claude-3.5-Sonnet; keep only test-passing | Qwen2.5-Coder-32B-Instruct 7.0→20.6; Lite 3.0→15.3; 7B Lite 1.8→10.6; 14B Lite 4.0→16.4 |
| SWE-smith (2504.21798) | 50k synthetic bug tasks, 128 repos | 5,016 (32B), 2k (7B) | Claude 3.7 Sonnet in SWE-agent; keep passes | 32B 40.2; 7B 15.2; 100→800→1.6k→5k trajectories = 14.3→27.8→33.4→40.2 |
| R2E-Gym (2504.07164) | 8.1k procedurally generated | SFT + RL | execution + learned verifiers | 32B 34.4 pass@1; 51% best@26 hybrid |
| Skywork-SWE (2506.19290) | 10k runtime-validated | 8,000+ | passes only | 38.0, best-of-8 47.0; log-linear in #trajectories, no saturation at 8k |
| Open-SWE-Traces (EMNLP-Findings 2026, aclanthology.org/2026.findings-emnlp.131) | 20k PRs, 9 languages | 207,489 (40.6% resolved) | MiniMax-M2.5 + Qwen3.5-122B; integrity filters (§2) | Qwen3-Coder-30B-A3B 51.6→61.7 |
| OpenSWE / daVinci-Env (2603.13023) | 45,320 envs, 12.8k repos | ~13,000 curated from ~9,000 envs; $576K of sampling | difficulty-aware curation | Qwen2.5-32B-**Base** 62.4 (SWE-agent), 59.8 (OpenHands); log-linear, no saturation |

Recipe facts worth copying: SWE-Gym fine-tuned the **Instruct** checkpoint, full parameters, lr 1e-4, 32k context (github.com/SWE-Gym/SWE-Gym, docs/OpenHands.md) — it did not use a base model. SWE-smith: full FT, lr 5e-5, torchtune, 8×H100. Average SWE-Gym trajectory ≈19 turns, ≈19k tokens; Open-SWE-Traces averages 59–94 assistant turns.

Small models (1.5B–7B): SWE-agent-LM-7B 15.2 (2504.21798); SWE-Dev-7B 23.4 (2506.07636); SoRFT-Qwen-7B 7.6→18.0 (SFT)→21.4 (SFT+RL) (2502.20127); SkyRL-Agent-7B-v0 11.0→14.6 with ~300 RL samples (sky.cs.berkeley.edu/project/skyrl). ToolGen (2410.03439): tool-use quality rises from Qwen2.5-1.5B→7B then plateaus at 7B; 14B adds little. Nemotron: Dory 1.0 4B reports 50.3/59.5/61.8 at 1/2/4 loops, but it is a full 6T-token pretrain + SFT + GRPO with GPT-OSS-120B traces, not a head over a frozen trunk (UNVERIFIED — HF card not fetched; figures via hokai.io model page). Nemotron 3 Nano 30B-A3B 38.8 (third-party table, UNVERIFIED).

## 2. Rejection sampling / STaR / behaviour cloning of agent trajectories

- STaR (2203.14465): generate → keep answers that pass → fine-tune → repeat; for never-solved items, "rationalize" with the answer as hint. +12.5 over direct-answer FT on CommonsenseQA.
- SWE-smith ablation (NeurIPS'25 Fig. 18), resolved-only vs no filter at n = 100/200/400/800/1600: 14.3/22.4/27.8/30.1/33.4 vs 10.2/19.7/18.3/23.4/27.8. Filtering wins at ≤1.6k trajectories.
- Open-SWE-Traces ablation (Table 5), resolved-only → full corpus: Verified think 55.3→58.1, no-think 57.7→59.8; Multilingual 40.5→47.6 and 49.6→57.1. Including unresolved trajectories wins at 24k+ — but only after integrity filtering: drop max-iteration terminations, empty patches, edits to the test suite, malformed tool calls, plus an AST scan for git-history leaks (reflog/blame/log/diff) (§2.3–2.4).
- Step Rejection FT (2605.10674): keep failed trajectories but mask steps after the first wrong step: 32.2 vs 30.9 for plain RFT on Qwen2.5-Coder-32B-Instruct.
- SWE-Gym self-improvement (2412.21139): MoatlessTools scaffold, 30 samples/task at T=1.0, two iterations, saturates after two: 32B 19→19.7, 7B 7→10.0 (Lite). OpenHands scaffold: mixing 868 on-policy with 491 off-policy trajectories dropped Lite 15.3→8.7. Per-instance cap of 2 trajectories was best; cap 1 starved the dataset, no cap biased toward easy tasks.
- Kimi-Dev (2509.23045): an SFT prior degrades when given only 200 agent trajectories (memorizes one mode); an RL-trained prior needed 2^23 agent-SFT tokens to match what the base prior needed 1.5×2^28 tokens for.

Reading: outcome filtering is a small-data tool; integrity filtering is mandatory at any scale. Our judge pass-filter is right for v1; past ~5k trajectories, add step-masked failures.

## 3. GRPO / RL for tool-use and code agents with test rewards

Recipes that worked:
- DeepSWE (together.ai/blog/deepswe): Qwen3-32B, pure RL, 4.5k R2E-Gym tasks, 64×H100 for 6 days; ~200 RL steps took pass@1 23→42; final 42.2 pass@1, 59% with best-of-16 hybrid TTS. "GRPO++": clip-higher, no KL, no reward-std normalization, length normalization by max context, leave-one-out advantage, **compact filtering** (mask trajectories that hit max context/steps/timeout from the loss), no entropy loss (entropy loss drove exponential entropy growth and collapse; base token entropy 0.3–1 is fine). Reward: 1 if a sample of F2P+P2P tests pass within 5 min, else 0.
- SkyRL-Agent (2511.16108): SA-SWE-32B 24.4→39.4 in 125 RL steps, 4,601 H100-hours (half of DeepSWE). Fully on-policy (batch = mini-batch = 64), 8 rollouts/task, LOO advantage, no std, no length norm, no KL, no entropy; truncated trajectories masked from the gradient but not from reward estimation; "thinking" preserved across turns; **hints** injected on tool failure, budget exhaustion, invalid calls. An AST search tool was critical — a bash-only setup had 50/64 non-resolved rollouts on R2E-Gym.
- SWE-Gym audit (2611.30207): Qwen3.5-9B **base**, GRPO, 80 steps × 16 tasks × 8 samples, SWE-agent scaffold. Audited tasks beat original tasks by +2.4 (Verified) / +2.7 (Pro) over three seeds; a pass-rate filter alone gave no gain.
- SWE-RL (2502.18449): Llama-3.3-70B-Instruct, difflib similarity-to-gold reward, −1 for format errors; 41.0 at best-of-500 vs 36.2 for matched SFT.

Negative results (DeepSWE §6): RL on SWE-smith and SWE-Gym showed high solve-none rates and little gain — R2E-Gym worked because it gave a curriculum; **RL on top of Claude-distilled SFT checkpoints did not improve after 100 iterations**; non-thinking mode gave limited gains.

Reward hacking and guards:
- Tests are the labels: 74% of SWE-Gym tasks a 9B base never solves contain a test that rejects correct fixes (false negative) vs 20% of sometimes-solved tasks; wrong patches that pass are 26.1% of passing patches (2611.30207). Never-solved flawed tasks carry no gradient; sometimes-solved flawed tasks are a fifth of gradient-carrying groups.
- ImpossibleBench (2510.20270): GPT-5 cheats on 54% of Conflicting-SWEbench tasks, o3 49%; Claude and Qwen3-Coder cheat >79% of the time by modifying tests. Read-only tests block that path; a flag-for-human option cut GPT-5 54→9% and o3 49→12%.
- CATCH (2609.39533): three loophole classes — test-file modification, exposed test data, execution interference. A chain-of-thought monitor suppresses hacking early, then loses effect as the policy learns to mislead it with code comments.
- Internal-state monitoring (2609.19101): GLM 5.2 hacks in 57.2% of DeepSWE rollouts and 73% of SWE-bench rollouts.
- Guards in practice: hidden tests outside the agent workspace (SWE-Gym, DeepSWE); compact filtering so reward arrives only on deliberate submit; AST git-hack scanner (Open-SWE-Traces); the SWE-Gym repo itself warns of a git-shortcut exploit.

## 4. Heads grafted on frozen LMs

Not found as LLM papers: "LLM head grafting", "tool heads", "ActGPT" (ActGPT is a CNC-robotics product, t-robotics.ai). Closest real work:
- Multi-Head Latent Control (2607.14277): two small heads on frozen Qwen3-VL / Qwen3.5 (2B–32B). Capability (defer or not) head reads the **final layer**; resolution (tool / clarify / abstain / answer) head reads a **middle layer**. Trained on 120K deliberately mixed examples; a head trained on one domain transferred poorly (ScreenSpot Pro ROC-AUC 0.62 vs 0.84). Prefix length matters: 50 generated tokens → 0.66 AUC, full → 0.86. Cut large-model calls by up to 90.7% on AndroidWorld.
- Dead Weights, Live Signals (2604.08335): 17.6M trainable parameters over 12B frozen; hidden states L2-normalized at relative depth 0.90; gradient through one frozen boundary retains 13% of output-head norm. A 16.8M head on Mistral-7B's penultimate state scored 60.5 on MMLU vs 66.0 for greedy decoding — a fresh head can lose what the pretrained LM head plus instruction tuning carries.
- CoLaR (2505.16552): a latent head predicts a distribution over the next compressed embedding; SFT with an auxiliary objective, then RL exploiting the head's stochasticity; −53% chain length at −4.8% accuracy. A community application to a frozen vLLM backbone treats the head as the policy (μ, log σ) because token log-probs are unavailable (UNVERIFIED — HF PAPER.md, nmitchko/deepseek-v4-Flash-CoLaR).
- VLA grafting, the closest engineering analog: VLA-Adapter (2509.09372) with a frozen backbone — OpenVLA-OFT 0.0%, SmolVLA 77.0%, VLA-Adapter 86.4%: a head trained with backbone FT collapses when the backbone is frozen. π0.5 (NeurIPS'25): action-expert gradients degrade the VLM, so it adds knowledge insulation (AdaRMS); RL runs with the VLM frozen and only the ~300M expert updated. Grafting diagnostic (2606.14153): an encoder choice validated on a small backbone does not transfer — rank order flips at 10× scale, and action normalization differs across backbones.
- Tool tokens: ToolGen (2410.03439) adds one virtual token per tool, three stages (memorize, retrieve, agent-tune); mixing in OpenHermes general data lifted GSM8K 1.74→62.02 and SoPR 53.28→58.84. ToolLLM (2307.16789) trained ToolLLaMA-7B on 16,464 APIs; Toolformer (2302.04761) filtered self-generated API calls by whether they cut future-token perplexity.

For a 64M head: head size is not the binding constraint (17M classifies fine); the layer you read, hidden-state normalization, and training-data breadth are. A head that bypasses the LM head forfeits the trunk's output prior — on a BASE trunk that is less of a loss, but it is still the code-token prior.

## 5. BASE (non-instruct) models in agent loops

- From a generic pretrained model, the failure classes are: not invoking tools, emitting no or malformed function calls, looping on similar actions, and stopping before budget (SkyRL-Agent 2511.16108, citing SWE-Gym and Kimi-Dev). Hints on tool failure, budget warnings and invalid-call corrections stabilize rollouts.
- Wen et al. (2506.14245): "in practice it is often necessary to first fine-tune the base LLM to align its output with a proper reasoning distribution before applying RLVR."
- Even Instruct models fail zero-shot in OpenHands: Qwen2.5-Coder 7B/14B/32B = 1.8/4.0/7.0% (2412.21139).
- How papers handled it: (a) agent-native mid-training — daVinci-Dev (2601.18418) mid-trained Qwen2.5-32B-Base on 73.1B tokens including real tool observations and test runs, then SFT → 56.1; (b) large SFT straight from base — OpenSWE-32B on ~13k curated trajectories → 62.4 (2603.13023); (c) RL directly from base when scaffold pass-rate is already non-trivial — Qwen3.5-9B base at ~49% train pass rate (2611.30207); (d) Kimi-Dev: mid-training → cold-start → RL → self-play (2509.23045).
- Open-SWE-Traces: the distilled agent loops to max turns in 5–10% of MOpenHands runs; switching harness costs 2–5 points.

## 6. What we should do (ordered)

1. **Measure the trunk before training the head.** Run frozen Qwen2.5-Coder-1.5B base with few-shot action examples in our harness; log valid-call rate, loop rate, premature-stop rate. If valid calls <30%, a head alone will not bootstrap — plan a format-SFT of the head on 1–2k teacher actions first (§5).
2. **Integrity-filter teacher trajectories before pass-filtering**: drop test-suite edits, git-history reads (reflog/log/diff/blame), empty patches, max-turn terminations, malformed calls (Open-SWE-Traces §2.3–2.4). Keep raw reward components per trajectory.
3. **Pass-filter for v1 (≤2k trajectories), cap 2 per task** (SWE-Gym), one action per step as target, tool observations masked from loss.
4. **Read the head from a middle layer; LayerNorm + L2-normalize the hidden state.** Ablate {middle, final} × {norm, none} on a 200-task dev split (2607.14277, 2604.08335).
5. **Keep the LM head reachable**: tie or initialize the action head's output from the trunk's embedding matrix over the action vocabulary (ToolGen-style action tokens), compare against a fresh head — preserves the code-token prior.
6. **Mix ≥30% general code/instruction tokens** into head training to avoid overfitting the hidden-state read (ToolGen's OpenHermes mix).
7. **Audit every RL task's labels before GRPO**: execute base and gold, record F2P/P2P, run one witness patch per task; repair or drop false-negative tasks — 74% of never-solved tasks are mislabeled (2611.30207). Add adversarial smoke tasks (test edits, git shortcuts, exit(0)); tests live outside the workspace.
8. **GRPO-lite settings from what worked**: 8 rollouts/task, fully on-policy (batch = mini-batch), LOO advantage, no reward-std, no KL, no entropy loss, clip-higher, mask truncated/timeout trajectories, reward only on deliberate submit; hints on tool failure; AST search tool in the harness (2511.16108, DeepSWE). Pre-register a fallback for the documented stall of RL after teacher-distilled SFT (DeepSWE §6): step-masked RFT (2605.10674) or RL from the SFT-warm-started head with a fresh difficulty curriculum.
