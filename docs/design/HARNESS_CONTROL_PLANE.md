# Harness control plane (2026-11-26) — external research integrated, 3060-scaled

Source: external research addendum (sections 10–17 of
`~/Downloads/LNCM_RL_GYM_DESIGN_RESEARCHED.md`) reviewed and verified where
load-bearing. This doc keeps what survives our 4-day/12GB reality and records
what was rejected or deferred, with reasons.

## 1. The layering (adopted — Verifiers-style, slimmed)

Five contracts, separated so harness decisions never leak into the model or
the reward:

| Layer | Owns | Our v1 implementation |
|---|---|---|
| **Taskset** | episodes, task manifest, hidden tests, reward spec | PR-episode store + immutable per-episode manifest |
| **Harness** | agent loop, tools, budgets, context policy, stop conditions | `chintak_structured_v1`: typed tools, no shell, fixed budgets |
| **Runtime** | checkout, execution, resource policy, cleanup | subprocess + rlimits + no-network (Docker deferred — see §6) |
| **Gateway/ledger** | exact sampled tokens + log-probs, event stream | instrumented local decode (no proxy — policy is local) |
| **Trainer/eval** | updates, checkpoint selection, independent eval | SFT/RL stages + G0–G5 (+ G1v/G1h/G2r below) |

## 2. HarnessSpec (recorded per rollout, pinned per comparison)

**Isolation invariant (user law, 2026-11-26): the only "agent" inside the gym
is the policy under training (Chintak). Hermes — the orchestration agent that
builds and monitors the gym — NEVER executes inside an episode runtime.
Episode runtimes are isolated subprocess worktrees (no network, rlimits,
repo read-only except canvas, tests/evaluator outside the workspace): nothing
an episode does can reach the orchestrator's environment, config, or memory.
External coding agents (Claude Code / Codex CLI / small local models) may
appear ONLY as eval-only baselines in their own sandboxed runtimes — never
trainable, never merged with Chintak's scores.**

```yaml
harness_id: chintak_structured_v1
model_id + policy_checkpoint_id + tokenizer_hash
max_turns / max_tool_calls / token budgets     # exact values are settings;
context_policy: bounded_3_tier_v1              # the invariant is that they
compaction: none                               # are RECORDED and held fixed
subagent_policy: disabled                      # for any comparison
stop: [submit, budget_exhausted, fatal_runtime_error]
system_prompt_hash / tool_schema_hash
```

Typed tool surface (no full shell for v1): `repo.search/read`, `ast.query`,
`graph.trace`, `edit.apply/undo(tree_edit)`, `check.tests/rules`, `repo.diff`.
Bounded output bytes + execution time per tool. Tool observations are
EVIDENCE, not policy tokens — never loss-masked.

## 3. Event + trajectory ledger (adopted, simplified)

JSONL event stream per rollout: `episode.start / model.request /
model.response / tool.call / tool.result / patch.apply / verifier.start /
verifier.result / episode.finish`, each with `(episode_id, rollout_id,
event_id, parent_event_id, turn_id)`. For the LOCAL policy, the gateway IS
instrumented decode: log exact VQ-code/action IDs, per-token old
log-probabilities, sampling params, checkpoint hash — at generation time,
never reconstructed by re-tokenizing transcripts (the addendum's correct
warning: chat templates, compaction, and multi-call episodes break
re-tokenization).

RL accounting rules: loss only on policy-sampled tokens; advantages at
ROLLOUT level, not per model-call (long episodes must not gain statistical
weight from more harness calls); every trajectory stamped with
`policy_checkpoint_id`; external-API traces (Claude Code/Sonnet/Opus, Codex
CLI) marked **eval/teacher-only** — no weights, no policy statistics, no RL
claims from them; baselines compare at task/runtime/reward level with
matched budgets, reporting action-space differences.

## 4. Verifier integrity — G1v (adopted, the real catch)

Verified: arXiv:2611.30207 (2026-11-23). In their audited SWE-Gym: 74% of
tasks a 9B base never solved had tests rejecting at least some CORRECT fixes
(false negatives); ~25% of passing patches were false positives; REPAIRING
labels gained +2.4/+2.7 pts at matched difficulty while DROPPING unsolved
tasks gained nothing (filtering is not auditing); FP-only cleanup didn't move
their scores. Their standard: a suspected error counts only if EXECUTION
reproduces it.

Our G1v (runs on every episode before it enters training; see GATES.md):
executed evidence that base fails F2P, gold passes F2P, gold passes P2P
regression; tests relevant to the task text (the FN archetype: a test calling
a private helper the issue never mentions); flakiness = distinct label from
failure; no solution leak in the visible history; evaluator/test tampering
impossible from the agent workspace (tests + evaluator outside the canvas);
adversarial smoke suite (test deletion/skip, git shortcuts — the documented
SWE-Gym exploit, monkeypatching, symlink/path escape, out-of-worktree
writes).

**Cross-connection the addendum missed (ours): the audit protects the FATE
labels too.** A "reverted" PR may be a correct fix rejected by bad tests —
unaudited verifiers would mislabel the trade-off curriculum itself. G1v runs
before fate assignment, not just before reward.

Priority order (from their ablation): FN audit > FP audit > pass-rate
anything.

## 5. Reward amendment (adopted — corrects our §5c)

Tree-edit distance to the historical gold is NOT a correctness reward —
multiple valid patches differ structurally from the merged one; large
gold-imitation pressure would teach patch mimicry over problem solving.
Amended table:

- **Correctness (primary):** F2P + P2P/regression + repo rules.
- **Integrity:** reject tampering/shortcuts/invalid edits/sandbox violations.
- **Efficiency shaping (bounded):** NFE, tool calls, edit churn — small
  enough that the policy never learns to skip inspection.
- **Gold distance:** SFT target / diagnostic / small tie-breaker ONLY.
- **Fate:** covariate + training weight, never a gate (unchanged).

Components reported separately; raw verifier outcome vectors stored alongside
the scalar so reward-weight changes cannot rewrite evidence.

## 6. What was rejected or deferred (with reasons)

| Item | Verdict | Reason |
|---|---|---|
| Docker/container runtime as the boundary | DEFERRED | subprocess + rlimits + no-network + read-only repo + unprivileged user = 95% of the isolation for 5% of the complexity inside 4 days; revisit for arbitrary-language scale-out |
| Proxy gateway architecture (Agent Lightning/Polar style) | REJECTED for v1 | our policy is LOCAL — instrumented decode replaces the proxy entirely; adopt their trace CONTRACT, not their topology |
| Multi-harness adapters (Claude Code, Codex CLI) in-week | DEFERRED | eval-only, optional, paper-nice; not required for the G3 headline; Inspect-SWE integration if time remains after G5 |
| CoHARL harness-population experiments | OUT OF SCOPE | correctly deferred by the addendum itself; later-paper extension |
| verl Uni-Agent integration | OUT OF SCOPE for this budget | later scaling option |
| Agent Lightning's 14.6pp | NOT OUR EXPECTATION | single-seed external result on a different stack — a pattern demonstration, never a forecast (research-craft law) |
| SWE-Gym/R2E-Gym/SWE-rebench corpora | CONTROL TRACKS ONLY | provenance-labeled, never merged into PR-episode scores; SWE-rebench useful as G5 contamination check |

## 7. External references (verified where load-bearing)

- R10 SWE-Gym audit: arXiv:2611.30207 — VERIFIED (existence + claims).
- R3 Verifiers v1 (Prime Intellect), R1 Agent Lightning, R2 Polar
  (arXiv:2605.24220), R4 Uni-Agent, R5 Inspect AI, R8 CoHARL, R9
  HarnessSecurity-Bench, R11 SWE-Gym (ICML'25), R12 R2E-Gym, R13 SWE-rebench:
  carried as reported by the addendum; pin hashes/versions in the
  implementation manifest before any paper citation.
