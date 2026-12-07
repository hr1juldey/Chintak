# 06f. chronicle/010-the-number-was-about-the-harness.md (122 ln, 2026-12-03), first-hand

- Three models, three zeros, none of them the model (L5-12): Dory 1.0 4B text in, fragment out, no tools,
  issue = merge title: 0/49 (our prompt, our `strip_fences`, a format with no second look); bonsai-2:9b in a
  hand-rolled harness 0/5 (the look-alike harness); bonsai-2:9b in the REAL Pi Durable harness 1/5 (the model);
  inkling-2-mini 26b 0/5, invalid (the loader).
- Law (L14-20): "A reference model goes through the exact harness the head will be measured in before any
  number is read. Text-in probes tell you whether a model can write a fix; the harness tells you whether it
  can FIND one."
- Three glues, three defects (L24-45): `.strip()` deleted indentation; the Dory adapter served HTTP/1.0 (the
  second turn hit a closed socket); tool-call arguments (a JSON string) were passed where the template
  iterates a mapping. Pattern: "empty output is never a model verdict."
- What the harness showed (L49-63): bonsai-2:9b (9B, Q2, 3.2 GB, 100% on GPU): described bug 11 turns,
  51.1 s, PASS; undescribed bug: a wrong one-line guess; turn latency median 2 s, first turn 4.9 s.
  Dory 1.0 4B (bf16, 8.3 GB on GPU, about 10-15 tokens/s): runs the failing test first, reads the region,
  then edits. gemma4:31b: 34 of 60 layers on CPU, rejected. Our pl006: 0 of 15 samples parse as code: "the
  only zero today that is a training failure".
- What to train, and how (L67-98): "The harness defines the interface; the corpus supplies the targets; the
  judge supplies the reward. In that order."
  1. Targets in the harness's own format: the Pi `edit` tool is an exact, unique old-text to new-text
     replacement; train the model to emit a search/replace block given (problem statement, failing test, file
     region). No fragment splicing, no whole files.
  2. Teacher trajectories: keep the passing trajectories (read test, run, read region, edit, run) and train on
     the tool-call sequence. "Rejection sampling, not invention."
  3. Supervised first, in the trunk's own tool-call format; LoRA on the 1.5B coder trunk (or a full
     fine-tune: 1.5B fits in 12 GB with gradient checkpointing); one epoch over 17k diffs plus a few hundred
     trajectories is minutes; "the loss is not the metric, the harness is".
  4. Sequence-level reward only after the supervised model parses and passes something; reward = judge
     verdict on the load-bearing set; episodes with the head 5-10 s; a 160-episode, 3-seed paired evaluation
     is 1-1.5 GPU-hours a checkpoint.
  5. Problem statements are a corpus task: 69% of the load-bearing arena episodes state no problem.
- 17:58 owner ruling (L114-122): Dory is the reference (click#1551 PASS: 6 turns, 175 s, one read, one correct
  edit, 16 tests green); bonsai dropped (ternary); Inkling out of reach on this card.
