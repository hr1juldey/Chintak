# 06c. FAILURE_LOG.md, first-hand, slice 3 (L531-800). The log is now read whole.

- F24 end (L531-538): fix: subtract the table mean before normalising (center = True). "A budget diagnosis
  needs an overfit test first: if one batch will not fit, the step count is not the variable."
- F25 (L540-579) END learned, then lost every 200 steps. Causes: about 60% of the loss mass was "predict END"
  at boundaries whose input tokens corruption replaced with random ones; the nib had no positional encoding
  (a 0.5% signal); and the real one: `<|im_end|>` has cosine 1.000 with thousands of other rows of the BASE
  table (chat specials and untrained Thai tokens are identical); 89,409 of 151,936 tokens have a neighbour above
  0.5. A tied head cannot rank a token first among its duplicates. Fixes: END targets at levels >= 2 weighted
  0.2; temperature clamped >= 0.030; position-in-level embedding (16 slots); the nib's marker became
  `<|fim_middle|>` (nearest other token 0.434). Result at step 200: tool top-1 0.87, level-1 exact 0.87,
  level-1 CE 0.64 (4.3 before). Rule: before training any head tied to a frozen vocabulary, print the target
  tokens' nearest neighbours. "Learned then lost" with CE still falling is a tie, not forgetting.
- F26 (L581-598) night-chain supervisor bugs found only when the stages ran. "A stage that has never executed
  is untested code": smoke every stage on the real device with limit 2 before an unattended night.
- F27 (L600-617) the teacher died silently (about 2.5 h of a 12-h window); per-process logs; two writers on one
  directory is a race.
- F28 (L619-633) a fuzzy patch doubled the escaping of a key export; never fuzzy-patch a line of escapes; never
  print a process start command that exports a secret.
- F29 (L635-657) teacher-forced accuracy is not generation: the metric ladder read 0.82-0.88 on level 1; the
  first free-running exam episode produced a garbage first command, then edit/bash alternation for 12 turns.
  Every metric conditioned on the gold prefix; in the harness the nib conditions on its OWN prefix (exposure
  bias). Judge pass count 0 on both arms. "A head that must generate needs one measured number produced by
  generating. Add it the day the head is written."
- F30 (L659-675) a passphrase prompt froze a worker in state T (OpenSSL reads /dev/tty); workers under setsid.
- F31 (L677-703) an agent's `git stash` reached the main repository (the episode work tree sat inside the repo
  without a .git). Fix: every work tree is its own repository; GIT_CEILING_DIRECTORIES in the harness.
  "An agent's cwd is a trust boundary."
- F32 (L705-734) one model for tool, path and text collapsed to the marginal tool: validation tool top-1 fell
  from 0.895 (step 200) to 0.60 (step 400) and stayed: 0.60 is the share of the most frequent tool, a constant
  answer; identical under every hyper-parameter change. Cause: a turn carries about 592 code positions against 2
  positions for the tool level, in one summed loss. Fix: the split form: the frozen nib-L (step 4400) supplies
  tool and path; a separate 6-layer CodeDecoder (80.9M) emits the code levels; next-code top-1 0.205 (new
  text) and 0.197 (old text) at its best (step 3600). "When one loss sums levels of very different length, the
  short level dies first. Freeze what already works before adding a long, noisy objective to it."
- F33 (L736-753) an edit with an empty anchor reported success ("replaced 0 block(s)"): a tool answers with what
  it did.
- F34 (L755-775) out of memory at 12k tokens: the causal-LM wrapper applied the LM head to every position
  ([tokens x 151,936] logits: 6.79 GiB at the 24,000-token cap) while only hidden states were read. Fix: call
  the body only; identical states (max abs diff 0.0); peak 4.69 GB at the cap. "When only the body is read,
  call only the body."
- F35 (L777-800) the normal baseline had never run once: four defects, one silent (only the FIRST action token
  of every turn carried a training signal). Trainable parameters A and B only: 18.46M (had been reported as
  1,328.72M); peak 4.7 GB. "A comparison arm needs the same smoke test as the candidate before its number is
  quoted."

## Dead ends an architecture proposal must not walk again (from the whole log)
1. A codebook trained on another domain (F1); a small batch for EMA codebooks (D1, F5, F10).
2. A learned codec standing between the edit text and the model (D8: 53% of gold edits survive).
3. A loss that mixes levels of very different length in one sum (F32); a mask that counts filler as content (F22).
4. An all-or-nothing ruler on long sequences without its per-position accuracy (F20); teacher-forced numbers
   read as generation (F17, F29); curve fits read as diagnosis (F8).
5. A head tied to a frozen vocabulary without centring, normalising and a nearest-neighbour check of its target
   tokens (F23, F24, F25).
6. A task signal that is loaded but not delivered (F19); a stage never smoke-run on the device (F26, F35).
7. Calling the causal-LM wrapper when only body states are read (F34).
