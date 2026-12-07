# 08c. docs/PLAIN_WORDS.md (150 ln, 2026-12-05 09:55) and docs/social/discord/CHINTAK_RESEARCH_ARTICLE.md (210 ln), first-hand

## PLAIN_WORDS: the owner's own model of the system (line refs = PLAIN_WORDS)
- Goal (L6-9): "Teach an AI to edit code the way a developer does: read the task, change a few lines, keep
  everything else. The project's own tests decide whether the edit was right. Nothing else grades it."
- Parts (L13-22), a page being 1,024 tokens:
  Tokenizer = the alphabet (Qwen's, 151,665 kinds; fixed).
  Body = the reader who understands the page (Qwen2.5-Coder-1.5B, frozen; tokens in, a meaning vector per
  position out).
  Codebook encoder = the dictionary of ideas (1,024 tokens in, 5,109 idea numbers out; training).
  Readout = the one who reads the dictionary out loud (5,109 idea numbers in, the 1,024 tokens out, all at
  once; training with the encoder).
  Writer = the author who decides the ideas of the new page (context in, the 5,109 idea numbers of the new
  text out, a level at a time; not started).
  Judge = the examiner (the edit in, pass or fail out, from the task's tests).
- L30-31: "The body reads the alphabet. The writer writes in dictionary entries. The readout turns dictionary
  entries back into alphabet. Nobody writes the new text token by token."
- An idea number (L33-39): the 5,109 numbers of a page form a pyramid of 32 levels: level 1 is one number, the
  gist; level 32 is 1,024 numbers, one per token; each number is one of 4,096 choices. "Next concept modeling
  means the model predicts the ideas of the next page, coarse first and fine last, instead of predicting the
  next token."
- One edit in six steps (L41-49): cut file and request into pages -> the body reads the pages -> the codebook
  encoder turns the context pages into pyramids -> the writer writes the pyramid of the new text in 32 passes,
  one level per pass, every number of a level at the same time -> the readout turns the new pyramid into tokens
  all at once -> splice and run the tests.
- Old names (L51-62): "the writer" (the frozen Qwen writing one token at a time) is now the BODY; "the nib /
  nib head / edit head" (64M, later 153M) is now the WRITER; "the codec / stenographer" (60M, 48-token pages,
  9 levels, 200 numbers a page) is codebook v1; "the gym" is the judge + SWE-rebench V2; "window" (48 tokens)
  is now "page" (1,024 tokens).
- Numbers dated (L68-87): codebook v1 90.35% of 48-token windows exact, 99.74% of tokens (73.7M tokens; its
  target was 95%: it missed, hence v2). v2 on 5 December: Python 78.5% of tokens right, 3 of 256 pages exact
  (304M tokens); C 78.1%, 15 of 256 (364M); Rust reading inflated by a resume fault. Speed about 11,000 tokens
  a second on one RTX 3060 in bf16. Reference budget 61.7 billion token positions. Writer v1 (on the small
  codebook): 0 of 9 exam tasks solved, 20 of 100 texts exact, before any reinforcement learning. Survival test
  (28 November): round trip through v1 with a safety net 100%, without 85%, body alone 16%.
- What comes next, in order (L89-98): codebook v2 trains until it saturates -> freeze the codebook and the
  readout (their half of the ruler: held-out pages come back exact) -> push the reference fixes of SWE-rebench
  tasks and the teacher's verified fixes through the codebook and store the correct pyramids (the writer's
  answer key) -> build the writer from borrowed body layers and train it on those pairs -> reinforce it with
  the judge (the task's tests pass, the other tests stay green) -> the model's half of the ruler: fix rate on
  held-out SWE-rebench tasks in Python, C and Rust.
- Open design questions (L100-102), "to be settled by measurement after the codebook": level by level or
  whole-pyramid denoising; how the body's 1,536-wide vectors meet the codebook's 384-wide codes in the
  writer; how the writer finds the page to edit when a task is a whole repository and an issue.
- Fixed decisions, the owner's (L104-115): the writer writes a page in parallel, never one token at a time;
  its starting weights are borrowed from the body's top layers, not random; one text tokenizer everywhere
  (Qwen2.5-Coder, chosen over eight others by measurement); the body stays frozen in this stage; tests are
  the grade, exact match is a training signal only; SWE-rebench V2 is the test and training environment
  (32,079 containerised tasks, 20 languages, one Docker image per task); data scaling must never again depend
  on our own mining (our mined episodes are a supplement); one checkpoint every hour and one on every stop;
  every number comes from a results file; every run is in MLflow.
- Rules of the house (L117-122): uv for everything; explain a change before making it; bad news first; no
  reduced precision in training or benchmarking; nothing is claimed that was not measured.
- Lessons that changed the design (L139-150): the copier (F17), the blind trainer (F19), the impossible ruler
  (F20), the moving ruler (the held-out set was rebuilt on every restart: it is now saved after every
  addition), the reserved language.

## CHINTAK_RESEARCH_ARTICLE: the v1-era measurements, as published (line refs = the article)
- System (L27-41): 64M trainable head; Qwen2.5-Coder-1.5B trunk frozen; residual VQ codec, 4,096 codes, fp32;
  corpus 2,101 repositories (454 GB cloned) -> 17,784 episodes (16,006 train / 1,778 validation); 800 codes an
  episode; pytest fail-to-pass referee; one RTX 3060; pl001 25,963 updates in 28.1 h. The stored corpus is
  163 MB: 454 GB -> 163 MB. The trunk gives 16 latent vectors a window, projected to 640 for the head.
- Table 2: teacher-forced masked 62.47 / 75.39 / CE 3.01; content positions only 37.4; free decode 8.0;
  decode-exact 1 of 1,778 (0.056%). The 25.1-point gap is the mask.
- Table 3 (64 held-out): first error at position 0 in 58/64; within the first decile 64/64; perfect rollouts 0.
- Table 4: corrupting 4 / 16 / 64 of 800 prefix codes costs 1.3 / 2.6 / 13.6 points: the model is robust to
  damaged context; the failure is at the opening position, where the distribution is prior-dominated.
- Table 5: parallel with no feedback 0.43; sequential self-feedback 5.62; trunk's own fill-in-the-middle head
  4.19 (61 of its 64 rollouts also fail at position 0); first-code hit greedy 9.38, at T = 0.8 25.00.
- Oracle selector: 0.71x the real decoder's mean: decode-side selection is bounded far below the need.
- pl003 (content-only mask, 4x first-code weight, 0.25 corruption): content 36.35 / 36.66 / 36.96; first-code
  6.24 / 7.26 / 6.07: no trend; terminated itself at evaluation 3 as registered.
- L173: "With teacher-forced accuracy as the referee, the model is a 62% student; with decode-then-test, 8%.
  The model did not change between measurements; the question did."
- References worth carrying: Dory1.0-4B (NVIDIA Nemotron Labs, arXiv:2611.03998, "a looped-recurrent
  architecture candidate for a future trunk"); Terminal-Bench arXiv:2601.11868; PocketRL arXiv:2611.37942
  (a 7B model with RL on one RTX 5090).
