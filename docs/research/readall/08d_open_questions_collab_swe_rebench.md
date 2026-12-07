# 08d. CHINTAK_OPEN_QUESTIONS_FOR_COLLABORATOR.md (132 ln, 2026-12-01) and EDIT_ENV_SWE_REBENCH_V2.md (83 ln, 2026-12-05), first-hand

## Open questions for the collaborator: what is new beyond 08b
- Owner refinement (L9-20): the one-writer law is a PRODUCTION law, not a lab law. The AR head is kept as a
  scientific instrument: (1) CONTROL ARM (run the AR head on the same latents and episodes and compare);
  (2) INTERPRETABILITY (decode both heads' predictions to text side by side).
- Published evidence as checked then (L45-67): DiffuCoder's caveat: LLaDA often needs semi-AR (block-wise)
  decoding for its best numbers and many diffusion LLMs set timesteps = sequence length: "pure parallel
  diffusion decoding is still the weak mode in practice". Speculative Refinement: training-free, 2.4x
  speedup, "the published version of 'AR drafts, diffusion edits'". DiffuCoder on temperature: non-zero
  temperature improves code quality; the optimum for LLaDA-1.5 was 0.4.
- Measured facts table (L34-41): conditional accuracy 62.47% (8x data lifted the ceiling 47.6 -> 62.5);
  free-decode 8.0% flat over 20 evals and 28 hours; ranking gap top5 75.4 against top1 62.5 = 13 points
  harvestable by best-of-K; data filter yield 13% gold-ok (numpy second pass 0 of 969).
- Exposure bias matters less at very large data scale; we are far from that regime (L61-62, L90).

## SWE-rebench V2, the owner's test and training environment (arXiv 2602.23866, Nebius) (line refs = the file)
- Owner, verbatim (L3-4): "this is the test/training env: SWE-rebench V2, 32,000+ containerised tasks, 20
  languages, pre-built images; 120,000+ more with install instructions and fail-to-pass tests".
- L6-8: this replaces scaling edit episodes through our own mining ("data scaling must not be the headache");
  the mined episodes (625 + 17,309) stay a bounded supplement.
- Facts (L15-26): containerised set 32,079 tasks, 3,617 repositories, 20 languages, 2014 to 2025; recipe set
  120,000+ tasks with install and test recipes. Languages: Python 21.6%, Go 20.6%, then JS, TS, Rust; C++ in
  the kept-task table. TASK SIZE: median 3 files and 34 lines changed; 90th percentile 9 files and 181 lines.
  Funnel: 29.5M pull requests -> 8.59M with tests -> 805,598 linked to an issue with tests -> 583,809 ->
  41,349 with a verified fail-to-pass test -> 32,079 after the issue-clarity filter (three judges must all
  rate the issue adequate). One Docker image per task; tests run without network installs. A task is kept only
  with at least one fail-to-pass test. Metadata: difficulty, PR category, diagnostic labels, generated
  interfaces (names and signatures the tests exercise).
- Reference numbers (300 tasks, mini-sWE-agent, three runs a task) (L28-38): Claude Opus 4.5 Python pass@1
  36.1, all five languages 25.2, pass@3 32.7; GLM 4.7 27.2 / 21.3 / 26.7; MiniMax M2.1 26.1 / 19.2 / 27.0;
  Gemini 3 Flash 25.6 / 18.1 / 27.7; DeepSeek v3.2 23.3 / 17.4 / 25.0; GPT 5.2 20.6 / 17.0 / 25.0;
  gpt-oss-120b 8.9 / 8.8 / 14.3. "The ceiling to compare against, not our protocol."
- Task row fields (L50-57): base_commit, image_name, instance_id, language, license, patch (the reference
  solution), problem_statement, repo, test_patch, FAIL_TO_PASS, PASS_TO_PASS, install_config, meta.
- What it changes (L67-76): the ruler for "fix it or keep it, never corrupt it" becomes: on held-out
  SWE-rebench V2 tasks the fail-to-pass tests pass after the edit AND the pass-to-pass tests still pass; the
  split is frozen before any training on it. "Open design problem: a task is a repository plus an issue text;
  our model edits a window of about 1,024 tokens. Locating the window is the new first question."
- Research split (L78-83): Kolkata (4 TB disk, 32 GB RAM) runs task K1 (10 Python tasks end to end);
  Mumbai (this agent) reads: licence, runner code, language counts, split, mapping to our episode schema.

## For the architecture page
- A median task touches 3 files and 34 lines: the model needs a LOCATING step (which file, which span) before
  the page writer; that is the plan levels (file, span) in the NCM ladder.
- The ruler has two halves, both the owner's: the codebook's (held-out pages come back exact) and the
  model's (fail-to-pass passes, pass-to-pass stays green).
