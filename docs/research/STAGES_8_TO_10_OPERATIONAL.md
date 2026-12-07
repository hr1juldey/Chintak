# Stages 8 to 10 made operational: imperfect codes, tests as the teacher, rewards

Written 2026-12-07 19:30 IST, preparation for Tuesday. Nothing here has run. Sources: the stage table of
BODY_PLAN_HYBRID_NCM_LOOP_DIFFUSION.md (stages 8, 9, 10), NEXT_ARCHITECTURE_PROPOSAL.md section 7, and the
sheets behind them (NCM's corruption and generator training; SWE-Gym; SCoRe; UltraTerminal; HybridAgent).
Every number marked "computed" is arithmetic on the cost table; "measured" names its source.

## 1. What the writer is, by stage 10

- The policy is the writer's code distribution: at every authored unit of every level, a distribution over
  4,096 codes (the tied head's logits). One rollout = one span: 48 level passes, the writer's own codes fed
  forward through the quantizer's loop (body_writer.free_codes), then the dictionary's readout turns the
  page's codes into tokens and the span is spliced into the file.
- The exact log-probability of a rollout is the sum of the chosen codes' log-probabilities. Nothing is
  hidden in a latent state, so HybridAgent's problem (no likelihood at latent positions) does not exist here.
- A rollout costs one forward: 0.46 s for a 49-token span, 1.52 s for 171 tokens, on the 3060 at the 8
  TFLOP/s prior (computed). The XTX ran our codebook 2.9 times faster than the 3060 (measured, Kolkata's
  26.2k against our 9.1k tokens a second); take 2.5x for the body until measured.

## 2. Stage 8, imperfect codes (13 h on the 3060)

- Why: until this stage the writer has only seen the dictionary's own codes as conditioning. At free decode it
  sees its own, some wrong. Exposure bias, fixed in the order corruption, RFT, RL (pl004 was negative for
  plain scheduled sampling; it stays a control only).
- What is trained: the same weights (stage 5, or stage 7 with LoRA), teacher forced, with the conditioning
  codes swapped for random same-level codes at a rate that falls with the level: 0.25 at level 1 down to
  0.025 at level 48 (sweep 0.1, 0.25, 0.5 for the top rate). The swap is on the INPUT codes (what the
  writer reads at level k+1), never on the targets.
- Better than random, when the error anatomy is in hand: swap to a WRONG NAME code at the measured rate of
  name errors (77 to 87 percent of what is left is names; numbers never wrong; whitespace 1 in 1,000,
  codec_v2_error_anatomy.py on the final checkpoint tomorrow). Random same-level codes are the control.
- Gate: free decode keeps at least half of the teacher-forced rate. Code: `scripts/writer_exp/train_body.py`
  needs one flag, `--corrupt TOP,BOTTOM`, applied in `page_tensors` (input codes only); not written tonight.

## 3. Stage 9, tests as the teacher, RFT (1 to 2 days, the tests dominate)

- Data: episodes with executable tests. Our pools first (data/episodes: click, flask, networkx, pytest,
  requests; every episode a canvas and a reference solution that passes, the ruling of 3 December), then
  SWE-rebench V2 for scale, KodCode-style short functions for cheap verification. The data-plan rule applies:
  measure the verification cost per 1,000 episodes on a sample before choosing the source.
- Loop: sample K rollouts a span from the stage-8 writer (K = 8), run the tests on each, keep the spans that
  pass, train on them (the same teacher-forced loss, the passing rollouts as targets). Rejection sampling,
  no reward model.
- Reward for a rollout: r = 1 when every fail-to-pass test passes and every pass-to-pass test still passes,
  else the fraction of fail-to-pass tests passed times 0.5, minus 0.1 times the length overrun
  (max(0, len - len_ref) / len_ref). Graded, so a near miss is worth more than a mess.
- Canaries before any hour is spent (each must hold on a handful of episodes): a no-op edit scores 0; the
  reference edit replayed scores 1; the test runner's wall time per episode is known.
- Gate: the door opens in 30 percent of samples or more (at least 3 of 8 rollouts pass on a meaningful share
  of the pool) before RL starts. UltraTerminal's one-step GRPO canary read 0 of 24: a policy that never
  succeeds gives RL nothing to amplify.

## 4. Stage 10, rewards, GRPO (1 to 2 days on the XTX)

- Algorithm: GRPO on the exact code log-probability. Per episode, G = 8 rollouts at temperature 1; reward as
  in section 3; advantage A_i = (r_i - mean_G) / (std_G + 1e-4); loss = -mean_i(min(ratio_i A_i,
  clip(ratio_i, 1 - 0.2, 1 + 0.2) A_i)) + beta * KL(pi || pi_stage9), beta 0.02 (SCoRe's KL lock; the
  stage-9 checkpoint is the reference, frozen). One optimiser step per episode batch of 16 episodes.
- Why GRPO and not PPO: no value network (the group is the baseline), which is the whole difference on a
  24 GB card that also holds the rollouts.
- What must not happen: length growth (the length penalty), reward hacking through the readout (the tests are
  the referee, never the dictionary's own accuracy), and collapse to one code (watch the code entropy per
  level; stop when the fine levels' entropy halves).
- Budget, computed: one episode-step = 8 rollouts x (0.3 s on the XTX) + the test runs. With 8 CPU runners
  and 20 s a test run, 8 x 20 / 8 = 20 s an episode: 1,000 episodes is 5.6 hours; 1 to 2 days is 3 to 6
  epochs over 1,000 to 2,000 episodes. The tests dominate; the GPU is idle most of the time. Add runners
  before adding rollouts.
- Gate: more edits pass at the same rollout budget than stage 9, and length does not grow.

## 5. Order and the words that gate them

8 then 9 then 10 (exposure bias order). Each starts only on the owner's word after the previous gate.
Kolkata's XTX takes stage 10 (rollouts); the 3060 takes 8 and 9's training steps while the runners test.
