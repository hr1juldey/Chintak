# 06d (continued). chronicle/009. Part 2: L261-510. Chronicle read whole.

## Five defects between us and a true number, all ours (L262-301)
- Node ids are not a protocol: the fail-to-pass node ids mined from the PR do not exist as collected names on
  pytest (gold 8/45); the audit had stamped those episodes PASS vacuously. The judge runs fail-to-pass FILES.
- Shared venv races: six same-repo episodes in flight overwrote each other's package (gold 26/45 in parallel,
  passing serially). Rule: parallel across repos, serial within.
- Eleven pytest episodes fail their own gold (environment, not the edit): excluded by per-episode calibration,
  counted. Judgeable arena set 72 (click 37, networkx 1, pytest 34); of 160 held-out episodes 7 judgeable.
- The decoder was corrupting every candidate: 99.7-100% token accuracy on real positions, but the codec NEVER
  decodes EOS (p about 1e-4, EOS rank about 4,861): where a target window had EOS padding it emits invented,
  plausible code; a backed-up final window repeats the previous tail (F16). Fix: reassemble under the windowing
  law and end the middle where the readout starts guessing (argmax confidence < 0.3: real positions median
  1.00, pad positions median 0.05; exact length 52/58, never cut early; 0 false cuts on 315 full windows).
  Gold round-trip over all 479: exact text 228/479, median similarity 0.995. "Anything that read NCM output
  as text before today was reading codec hallucination."
- k = 4 sampling runs out of memory at batch 8 x 4 on the 3060 (batch 4 fits).

## Fragment protocol against Dory (L303-316)
- On the 7 judgeable held-out episodes: one functional pass, two genuine failures (parse, tests fail), four
  failures of the protocol's SHAPE: two indentation mismatches, one canvas cut mid-expression (the gold begins
  with `)`), one cut inside a string literal. "An LM cannot know it is inside a string; the NCM head can only
  because it was trained on this exact canvas."
- Ruling: fragment judging is the head's native format and fair for it; the Dory reference is the WHOLE-FILE
  protocol (whole base file + issue -> whole corrected file), gold control 72/72.

## The environment factory (L328-371)
- One working test environment per episode, no clones: a bare object cache per repo, a history-free worktree,
  a python-era venv, every dependency resolved as of the PR's merge date; the contract: tests red at base,
  green at gold. Ten versions in three hours, each earned by a measured histogram (pytest-cov/xdist in the era
  tooling; Django's own runner; a --basetemp per episode; build backends one by one; a pretend version for
  VCS-versioned builds; PYTHONPATH guarded against stdlib shadowing).
- Pace at 17:11: 1,349 processed, 606 usable (45%); 3.9 episodes a minute: two and a half to three days for
  17,309.

## The judgeable set was not load-bearing (L373-399)
- Dory whole-file: 6 of 72 (8.3%); five of the six on canvases that cannot influence the tests (a
  Windows-only module, docs/conf.py, tests that skip when the fix is absent). The set was calibrated by "gold
  passes" and never by "removing the canvas change makes the tests fail".
- New calibration (`scripts/load_bearing_calib.py`): full gold applied, canvas reverted, the fail-to-pass FILE
  tests must fail for real (exit 1; exit 4 or 5 means nothing ran and is never a fail). Of the 72: 49
  load-bearing, 23 that any candidate passes (excluded and counted).
- Two laws: a gate must be shown to FAIL before its passes count; read a number's ROWS, not its rate, the
  first time a condition runs.

## The 0/49 was three things, none of them Dory (L401-438)
- Dory under two fragment protocols on the 49 load-bearing: 98 generations, 0/49, parse rate 0.061.
  94% of the failures were "splice-shape". Counts:
  1. The "issue" in the prompt was the merge title (57 characters). Of the 49 load-bearing, 20 are merge
     titles and 11 PR titles: 69% state no problem. Corpus-wide, 17,309 episodes: 8,713 described (50%),
     7,272 title-only (42%), median 482 characters. "A model that returns the code unchanged is answering an
     unspecified request correctly."
  2. `strip_fences` called `.strip()` and deleted the leading whitespace: the 94% was manufactured by our glue.
  3. No tools, no second look: "A one-shot generator cannot read the test, run it, or retry. That is a harness
     fact, and it is where the day turned."

## The real harness and the first honest references (L440-510)
- Owner ruling: no Hermes Agent for the gym (a 45,000-80,000-token system prompt cannot sit under a small
  model); use Pi Durable itself, isolated, stripped, never a system-wide harness.
- Text-in baselines: gemma4:31b produced the gold fix verbatim on a DESCRIBED episode in 269 s and thought
  642 s to a cut-off non-answer on an UNDESCRIBED one (rejected); bonsai-2:9b: gold fix verbatim in 22 s on
  the described episode, a wrong guess in 28 s on the undescribed one.
- The real Pi Durable (`@earendil-works/pi-agent-core@0.99.2`, SQLite sessions, four tools, `gym/pi_harness/`,
  205 MB, local only): 1/5, click#1551 PASS in 11 turns and 51.1 s (16 tests), where a hand-rolled look-alike
  harness had failed the same episode (0/5).
- Loop timing, measured: episodes 6 / 12 / 32 / 51 / 169 s; first turn median 4.9 s, later turns 2.0 s;
  workspace plus judge 1.3-1.5 s.
- Inkling-2-mini:26b-a5b (26B, 5B active, 19 GB): out of reach on this card (the layout that serves keeps 24
  of 49 layers on the CPU). Dory and bonsai are the references.
- Where it stands (L500-510): "The training question for pl007 is no longer 'which fragment protocol' but
  'the harness's own edit format, learned from gold diffs and from teacher trajectories, judged by the same
  tests.'"

## For the architecture page
1. The writer needs a LOOP with tools (read the test, run it, retry): a one-shot generator cannot; the
   agent loop is where the quality comes from, and a small model cannot carry a 45k-80k-token system prompt,
   so the loop must be small and stripped.
2. Every judge needs both calibrations: gold passes (it can pass) and load-bearing (it can fail).
3. The codec must learn EOS or the writer must stop by span, not by EOS.
