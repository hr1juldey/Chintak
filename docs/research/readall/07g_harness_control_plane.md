# 07g. docs/design/HARNESS_CONTROL_PLANE.md (133 ln, 2026-11-26), first-hand

- Five contracts, separated so harness decisions never leak into the model or the reward (L8-19): TASKSET
  (episodes, hidden tests, reward spec), HARNESS (agent loop, tools, budgets, context policy, stop
  conditions: `chintak_structured_v1`, typed tools, no shell, fixed budgets), RUNTIME (checkout, execution,
  resource policy), GATEWAY / LEDGER (exact sampled tokens and log-probs, event stream: instrumented local
  decode), TRAINER / EVAL (updates, checkpoint selection, independent eval).
- Isolation invariant, owner law 2026-11-26 (L23-31): the only "agent" inside the gym is the policy under
  training; the orchestration agent never executes inside an episode runtime; external coding agents may
  appear only as eval-only baselines.
- HarnessSpec recorded per rollout and pinned per comparison (L21-42): model, checkpoint, tokenizer hash,
  budgets, context policy `bounded_3_tier_v1`, no compaction, no subagents, stop conditions, hashes of the
  system prompt and the tool schema.
- Typed tool surface (L44-47): repo.search/read, ast.query, graph.trace, edit.apply/undo (tree edit),
  check.tests/rules, repo.diff; bounded output and time; "tool observations are EVIDENCE, not policy tokens:
  never loss-masked".
- Ledger and RL accounting (L49-67): a JSONL event stream per rollout; log exact code and action ids and
  per-token log-probabilities at generation time, never by re-tokenising transcripts; loss only on
  policy-sampled tokens; advantages at ROLLOUT level, not per model call; teacher traces marked
  eval/teacher-only.
- G1v, verifier integrity (L69-94): arXiv:2611.30207 (23 Nov 2026): in an audited SWE-Gym, 74% of the tasks a
  9B base never solved had tests that reject at least some correct fixes (false negatives); about 25% of
  passing patches were false positives; repairing labels gained +2.4 / +2.7 points at matched difficulty
  while dropping unsolved tasks gained nothing. A suspected error counts only if execution reproduces it.
  Our gate: executed evidence that base fails the fail-to-pass tests, gold passes them, gold passes
  pass-to-pass; flakiness is a distinct label; tests and evaluator sit outside the agent's workspace;
  adversarial smoke suite. "FN audit > FP audit > pass-rate anything." The audit also protects fate labels.
- Reward amendment (L97-112): correctness (primary) = fail-to-pass + pass-to-pass + repo rules; integrity;
  bounded efficiency shaping (decode steps, tool calls, edit churn: "small enough that the policy never learns
  to skip inspection"); gold distance as SFT target or small tie-breaker only; fate as covariate. Raw
  verifier vectors stored beside the scalar.
- Deferred or rejected (L114-124): Docker as the boundary (deferred then; later adopted through SWE-rebench
  images); proxy gateways (the policy is local); multi-harness adapters; "Agent Lightning's 14.6pp is not
  our expectation"; SWE-Gym, R2E-Gym, SWE-rebench as control tracks only (later: SWE-rebench V2 became the
  owner's test and training environment).

## For the architecture page
- The agent loop around the model is specified: typed tools, bounded three-tier context, no compaction, a
  ledger of exact codes and log-probs. The inference section draws the model INSIDE this loop; the training
  section uses the ledger's rules (loss on policy tokens only, advantages per rollout).
