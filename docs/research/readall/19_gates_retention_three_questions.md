# 19. docs/gates/GATES.md (204, v1.1), docs/gates/RETENTION_GATE.md (51, 28 Nov), docs/research/CODEBOOK_THREE_QUESTIONS.md (137, 5 Dec 20:05), read first-hand

## GATES (line refs = the file)
- Law (L12-15): "Every gate: metric + threshold + budget, PASS to advance, FAIL to named diagnostic to
  fallback. results.json is the sole numeric source; every number traces to a commit. Gates can and must be
  able to FAIL."
- G0 assembly and reproduction (L18-33): ROUGE-L 29.58 against their 29.57 on 500 XSum examples; tokenizer
  exact reconstruction on code of 48 tokens or less 93.5% (the named-entity mode); 9 levels; about 0.2 s a
  summary.
- G1a codec on code (L35-46): pass at token-exact 90% and utilisation 40% a level.
- G1b the edit-proposal gate (L48-71): "the fine-tune trains the GRAFT (weld/adapter + NCM nib + action
  head + cell) on the FROZEN WRITER... The 88M stack is nib material, not the brain." Data from our own
  git-history miner; pass at edit-action accuracy at majority + 15 points and 60% of gold hunks inside 48
  tokens. Muon only on 2D matrices, never on the backbone.
- Training law from the dLM course (L73-83): mask proportion t ~ U(0, 1) a sample, Bernoulli(t) a token,
  never a fixed ratio; loss only on masked positions, rebalanced by 1/t (SFT also by answer length); full
  bidirectional attention, pads trained; condition tokens are NEVER masked; "expect 3 to 6x more steps than
  an AR fine-tune".
- Decoding law (L85-89): "NFE = inference-time hyperparameter: t = linspace(1 to 0, N+1), pairs (t, s)";
  remask with probability s/t or low-confidence remasking (both arms); committed tokens never revert; the
  condition span is never maskable; "canvas = the edit region only; quality@NFE (5 steps is the floor,
  2 = broken)".
- G1v verifier integrity (L91-114): base fails the fail-to-pass tests; gold passes them and the pass-to-pass
  suite; tests relevant to the task text; flaky is not failing; no gold in the task text; the agent cannot
  modify tests, runner or git metadata; "FN > FP > pass-rate".
- G2 execution feedback (L132-143): arm A single shot, arm B the same model with the failing test output in
  the prefix; pass at +5 absolute points; "NO liquid/loop work until this passes".
- G3 liquid concept-state gate (L145-155): four arms (no-carry / raw-carry / liquid-carry with a CfC cell /
  + dt-gating); pass when liquid >= raw >= none at 1.02x wall-clock.
- G4 pre-commitment loop gate (L157-163): L0 training-free damped sub-stepping K in {1, 2, 3} inside the
  level pass; L1 dLoop-style K-pass with loop-entry injection; pass on quality per FLOP at K = 2 to 3.
- G5 context-graded end to end (L165-170): all tests pass, rule compliance by the repo's own lint and
  ast-grep, preference against single-shot; 5 seeds.
- Training-launch law (L186-204): no job over 30 minutes without a green tiny-config smoke pass of the
  same entrypoint; tests green first.

## RETENTION GATE (the one that failed, D8)
- Gold edit text through the frozen codec, decoded, spliced into the repo at the FIM middle, the episode's
  real fail-to-pass nodes run (L8-11); arms `full_strict` (the ceiling) and `full_keep` (failed windows
  bypass to literal gold: the primary metric); threshold 0.80 delegated by the owner (L23-33).
- Measured later: 53% episode round trip (recorded in 07a as D8: "the cost of a learned codec on code").

## THREE QUESTIONS (5 Dec 20:05; tables are the output of `two_legs_math.py`)
- Speed (L18-31): 10,300 to 11,200 tokens a second live, about 12 TFLOP/s of the card's 25; forward about
  364 MFLOP a token, the 151,936-way output layer 117 (32%); no free doubling.
- Climb (L35, L40-49): +3.3 to +5.0 points for each e-fold (2.72x) of time; levers: cooldown, weight
  averaging, Muon (A/B), a bigger dictionary (8,192 / 16,384: later found no gain), the readout's output
  layer tied to the body's vocabulary behind an adapter (about 2x the arithmetic a token; unmeasured).
- How much accuracy is needed (L69-87), median edit of 49 tokens: for 80 of 100 edits whole: no repair
  99.49; weak loop (fixes 9 of 10 wrong names, breaks 1 in 1,000) 95.57; strong loop (19 of 20, breaks 1
  in 3,300) 90.23. Whole pages of 1,024 tokens: 99.98 without help, 98.24 with a near-perfect loop. Long
  edits of 171 tokens need about 99 even with a near-perfect loop (89.8 at 99): "long edits must be split."
- What the rest must do at a 90% dictionary (L91-114): median edit whole: no repair 1.2, weak loop 62.7,
  strong loop 79.6, near-perfect loop (fixes 99 of 100, breaks 1 in 10,000) 95.4; at 95%: 11.0 / 78.0 /
  88.8 / 97.5. (1) author the changed span, not the page; (2) split long edits into spans of about 50
  tokens, authored one after another; (3) the loop must fix 19 of 20 and break fewer than 1 in 3,300; (4)
  the writer must add no wrong names of its own; (5) if the loop is weak: several candidates and the tests
  choose: "two candidates give 96, four give 99.8"; (6) two unmeasured helpers: a first pass that names the
  span's identifiers from the context, and the body's own output layer for the doubtful names.
- "The first measurement is the loop's two rates on today's readout pages: processor only, about an hour."

## What the proposal takes
- Stage 3 authors spans of about 50 tokens; a long edit is split and authored span after span.
- The diffusion mode follows the course laws exactly: t uniform a sample, loss on masked positions scaled by
  1/t, canvas = the span only, condition never masked, committed tokens never revert, remask by confidence;
  quality reported at NFE 2, 5 and more.
- Gate names and pass rules are quoted, not reinvented: G1v before any task is admitted; G2 before any loop
  work; G4 is the loop-count gate (K in {1, 2, 3}) inside a level pass; the smoke law before any launch.
- The retention gate's failed number (53%) is the reason the edit text never travels through a learned
  codec alone: in the proposal the token head is the bypass that `full_keep` assumed.
