# UltraTerminal + Inkling-2-Mini-pi-adapted study

Studied 2026-12-02 (night, while pl005 prep ran). Sources: dataset card
huggingface.co/datasets/harness-hub/UltraTerminal (full card incl. README
prose and catalog rows), the Forward Pass explainer video "HuggingFace Just
Found a Better Way to Train AI Agents with RL" (7 min, 2026-12-02; read as a
full transcript, not viewed), and the model card link the dataset page points
to (harness-hub/Inkling-2-Mini-pi-adapted). Purpose: what this means for the
Chintak head track and the RFT arm.

## 1. What was released

- **UltraTerminal**: 2,597 runnable agent tasks for RL. Each is a Harbor
  bundle: instruction, sandboxed environment (digest-pinned docker image for
  2,382 of them, pullable without credentials), a PRIVATE grader, and a
  reference solution. Catalog rows carry provenance (task_repo/revision/path,
  bundle_sha256), quality bars, per-task licenses, and a
  `training_admissible` flag.
- **Inkling-2-Mini-pi-adapted**: a rank-small LoRA adapter, RL-trained for the
  Pi coding-agent harness, merged back into a normal checkpoint. Same
  architecture, same parameter count.

## 2. The dataset's structure (the part worth copying)

| Split | n | Construction | Quality bar | Training status |
|---|---|---|---|---|
| coding | 885 | Tasksmith (38): merged GitHub PR -> remove the fix, grade with the PR's tests, keep the fix as the reference. SWE-smith + SWE-Gym conversions (847) | historical-coding-validation | coding_baseline: `training_admissible=false`, `quarantine_only` |
| cyber | 1,000 | Cedar / OpenFGA authorization decisions | historical-openenv-authorization-controls | - |
| knowledge_work | 502 | public documents/tables -> deliverables with a private answer key | nine-point review | - |
| business_automation | 210 | office-tool tasks | three-test review | - |

Two disciplines to adopt:

1. **Grader canaries.** OpenEnv checked every environment three ways before
   release: the reference solution must PASS, a no-op must FAIL, a replay of
   the reference must PASS again. This is our F2P referee with the missing
   half made explicit - we check that gold passes; they also check that
   doing nothing fails and that the check is stable.
2. **Quarantine is a first-class state.** 871 of the 885 coding tasks ship
   but are marked `training_admissible=false` / `quarantine_only`. A dataset
   can publish what it will not train on, and say so per row. Our bank
   (17,323 episodes) has no such flag; the honest-mask audit found ~37%
   filler by measurement. A per-episode admissibility column is cheap and
   makes the corpus legible.

The Tasksmith construction is our mining pipeline's logic exactly: merged PR
minus fix, graded by the PR's own tests. The converted rows are synthetic
mutation tasks with typed operators (`func_pm_flip_operators`,
`func_pm_ctrl_invert_if`, `func_pm_op_change_const`) - a taxonomy our miner
could emit as metadata, and the natural grouping key for the proposer/HRPO
idea from the Dr. Zero study.

## 3. The video, read closely

Recipe: OpenEnv + TRL asynchronous GRPO on 4 B300s (two generate attempts,
two update the model), 8 attempts per task, trained on ~1,400 of the 2,597
environments (coding + cyber). Reward: solved = 1, failed = 0; solved
attempts earn up to +0.1 for fewer tool calls and lose up to 0.2 for long
outputs. Success dominates speed by construction.

Results on Terminal-Bench 2.1: in 25 minutes it reaches what the base model
needs an hour for; given the hour, 70.8% solved within three tries vs 56.2%.
Tool calls per solved attempt ~10 -> ~7; output tokens down ~40% (38% on
Terminal-Bench, 40% on the SWE-bench Pro hard subset; tool calls -22% / -33%).

**The finding that matters:** with unlimited time and context, base and
adapted models solve about the SAME number of Terminal-Bench tasks. The
median time to solve fell from 12 to 8 minutes. Only the one-hour gain is
statistically significant. The RL bought efficiency, not new skill - "much
of the game comes from using existing skills more efficiently."

Cross-harness: an earlier Qwen adapter trained only for Pi also improved
under OpenCode and the Hermes agent (~45% fewer tool calls in both) - the
learned habits were harness-agnostic. Open question in the video; the
author's caveat: rewarding efficiency must not teach the model to skip
necessary checks.

The dataset card adds an honest null the video skips: Qwen3.8-27B LoRA GRPO
(75 steps) on knowledge-work tasks raised a held-out panel by 5.9 points
over base, but a control arm gained 4.0 - the +1.9 difference is within
noise (95% interval -0.6 to +4.5). And a one-step GRPO canary on three
harder coding tasks ran the loop end to end with all 24 rollouts scoring
zero.

## 4. What this means for Chintak

1. **It confirms the RFT arithmetic we did tonight.** Their hard-task canary
   produced 24/24 zero-reward rollouts - the same all-fail-group case that
   makes RFT unrunnable on our 6.5%-first-code head. RL needs a policy that
   succeeds sometimes; the door has to open by other means first (re-proj,
   sampler, body rung).
2. **It sharpens what RFT will buy us.** Their central finding: RL made the
   model use existing skill efficiently, it did not create skill. For us,
   RFT's realistic job is to make the head RELIABLE at the first code it can
   already sample (25% under T0.8/K16) - converting the sampling ceiling into
   argmax consistency - not to teach it first codes it never produces. That
   is exactly the "usable bar on the deployment sampler" definition, and it
   is honest about the ceiling.
3. **The efficiency reward is a template for our filler problem.** Their
   -0.2 for long outputs is the reward-side answer to our padding/filler
   freebies (99.1% filler accuracy, 62.47 inflated score). For the RFT arm:
   reward = F2P pass - lambda * (codes written beyond content_len), with
   their caveat carried verbatim into the pre-registration.
4. **Grader canaries close a gap in our F2P referee.** We verify gold passes;
   we do not routinely verify that a no-op FAILS and that the result is
   stable under replay. Add both checks to the bench gate (Dec 3-4) - cheap,
   and it is the difference between a referee and a witness.
5. **Per-episode `training_admissible` for the bank.** Adopt the column;
   back-fill it from the honest-mask audit (filler fraction, F2P canary
   results). Makes every future data decision measurable.
6. **Cross-harness transfer is evidence for graft-by-alignment.** Habits
   learned against one harness transferred to others (-45% tool calls). The
   analogue: our head's code-writing habits should survive a trunk swap with
   only the interface re-learned - the warm-start design for the Dory graft.
   Still an analogy; the graft's paired measurement is the test.
7. **UltraTerminal as data: low direct value, high format value.** Its
   coding tasks are terminal-agent environments, not codec episodes; the
   training-admissible coding set is 14 tasks. For us it is the reference
   packaging for turning OUR F2P episodes into RL environments when the RFT
   arm becomes runnable (Harbor bundle: instruction, environment, private
   grader, reference solution, canaries).

## 5. Actions

- Bench sheet (Dec 3-4): add grader canaries (no-op fails, replay passes) to
  the F2P gate; add per-episode `training_admissible` to the bank schema.
- RFT pre-registration (when the door allows): 8 attempts/task, success-
  dominant reward with a length penalty beyond content_len, avg@8 @ T=1 as
  the metric; expect reliability, not new skill.
- Miner metadata: emit the mutation-operator family per episode (grouping
  key for a future proposer / HRPO-style baseline).
- No code changes tonight from this study; pl005 proceeds as pre-registered.

Study confidence: high on the card (full read) and the transcript (full
read, 184 lines); the model card itself was not read line-by-line - the
reward constants come from the video quoting it.
