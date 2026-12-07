# 06d. chronicle/009-self-conditioning-judged-at-the-end.md, first-hand. Part 1: L1-260

- pl004 (L3-60): self-conditioning = scheduled sampling with the head's own T0.8/K16 samples, eps ramping 0 ->
  0.5. Killed at eval 4 as registered: content 36.01 (gate 36), first-code 6.52 (gate 10). Self-fed sweep on
  64 held-out episodes (best-of-16 hit rate for the gold first code): pl003 6.25 / 18.8 / 25.0 / 26.6 / 25.0
  against pl004 3.1 / 9.4 / 17.2 / 10.9 / 17.2 at greedy, T0.2, T0.4, T0.6, T0.8. Branch C: self-conditioning
  DROPPED. "Training through 50% own-sample contamination bought robustness to wrong context and paid for it
  with sensitivity at position 0. On this trunk, 'learn to live with your mistakes' and 'guess the first code
  right' pulled in opposite directions."
- pl003 recipe (L65-67): honest mask, first-code weight 4, corruption 0.25. pl003's 25% at T0.8/K16 reproduced
  the earlier night's number exactly: the instrument is stable.
- pl005, re-projection head (L69-90): position 0 has no code context; its only input is the 16 trunk latents
  through one projection. MoLT (arXiv:2611.34923) Table 2: independent projections of the encoder source beat
  one shared projection in 6 of 6 matched comparisons. V = 4 views.
- 23:20 the canvas was empty (L92-130): the prefix/suffix canvas was built with `git show` inside data/repos;
  six of 583 repos were on disk, so 96% of the corpus trained with an empty canvas (776 of 17,934 episodes had
  one: 4.3%). "6.5% first-code is the number you get writing the first line of a fix from a bug report alone."
  The trunk read only task_text[:1000]. Nobody caught it: the honest-mask audit measured the target side, and
  the canvas had no guard and no counter.
- 23:21-23:46 the fix (L132-165): one file per episode at its base commit, streamed from raw.githubusercontent:
  15,526 files in 11 minutes, 569 MB, no git history. The dataset now prints the canvas fraction and refuses
  to train when the defect rate is too high; legit-empty (new-file PRs) separated from missing. Five PROPERTY
  tests over the whole corpus: the fetcher picks exactly the hunk on all 17,934 episodes; 14,054 cached files
  each contain their hunk's own old_lines at old_start, 0 mismatches; 17k fuzzed diffs never raise.
- pl006, the canvas experiment (L167-208): pl003's recipe with the canvas populated (usable 96.5%: present
  87.6%, new-file 8.9%). First-code rose at every eval (.0776, .0821, .0861, .0928), the first monotone 4/4
  rise in any run (x1.53 over pl003), and still missed the bar; content 37.35. Sweep on 160 held-out:
  pl006 greedy 0.0875 against pl003 0.0438 (doubled); pass@16 0.256 against 0.244 (SE about 4.8: unchanged).
  "The canvas doubled greedy first-code and left pass@16 unchanged: the signature of an INFORMATION CEILING
  at this input budget. The head became sharper at its mode; its reach did not widen."
- The first code (L210-214) is the coarse latent of the first about 190 characters of the fix: a deterministic
  function of the text; the target is well-posed.
- 08:53 the door metric is a prior (L216-248): Dory 4B on the same 160 episodes, same codec and metric: exact
  first code 5.0% with the 480-char canvas, 5.6% with three times more code; exact first line 1.25%. "A 4B
  code model writing plausible fixes at the right place cannot guess the exact first line either. Bigger
  canvas is not the lever." 11 of 160 held-out episodes share one first code (import blocks); 4 of the head's
  14 greedy hits are that code. k-nearest-neighbour on the trunk latents with NO head: the 16 nearest training
  episodes contain the gold first code 25.0% of the time (the head's pass@16 is 25.6%; 16 random episodes
  16.3%): "the head extracts no more first-code information from its inputs than a lookup does".
- Conclusion (L243-248; owner 00:55: "the training objective itself was a mistake"): per-token cross-entropy
  toward an EXACT-CODE target optimises a corpus prior. Not steps, not canvas size, not views. "The lever is
  the objective: sequence-level reward. Does the edit apply and pass the tests."
- 09:05 the correction (L250-260; owner: "Dodi is not an idiot... exact copy might not be possible but
  functional copy has to be possible"): the three measurements above are copy-paste tests. A judge was built:
  splice the candidate edit into the real base file, parse it, run the episode's fail-to-pass tests. Law
  attached before the first number: the GOLD edit must pass this judge at >= 95% or every number from it is
  void.

## For the architecture page
Exact-code training is right for the CODEBOOK (exact reproduction is its half of the job) and wrong as the
WRITER's objective: the writer is judged on the end state (the fix applies, the tests pass), never on copying
a particular code sequence. The first code of a fix is a prior shared by many fixes (import blocks).
