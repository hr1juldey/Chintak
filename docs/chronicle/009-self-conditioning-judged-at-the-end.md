# 009 — self-conditioning, judged at the end

## 2026-12-02, 21:58 IST — pl004 killed at eval 4, as registered

```
EVAL 4 (step 4000, eps 0.5): content 0.3601 (gate 0.36, MET) | first_code 0.0652 (gate 0.10, MISSED)
KILL GATE at eval 4: content 0.360 vs 0.36 | first_code 0.065 vs 0.1
PL004_DONE rc=2
```

| eval | step | eps | content | first-code | free-decode |
|---|---|---|---|---|---|
| 1 | 1000 | 0.20 | 37.34 | 6.47 | 7.91 |
| 2 | 2000 | 0.40 | 36.54 | 6.75 | 6.37 |
| 3 | 3000 | 0.50 | 36.07 | 7.14 | 8.12 |
| 4 | 4000 | 0.50 | 36.01 | **6.52** | 6.50 |

## What it showed

Self-conditioning (scheduled sampling with the head's own T0.8/K16 samples,
eps ramping 0 -> 0.5) did not open the teacher-forced door. The three
monotonic first-code rises through eval 3 (6.47, 6.75, 7.14) broke at eval 4
(6.52) - they were noise, as the 1-in-6 caveat said. Content paid a real,
decelerating bill (37.34 -> 36.01, -1.3) and finished 0.01 above its gate.

The judging-time law was honoured: one judgment at 100% of budget. The
verdict stands as registered.

## The measurement that matches the mechanism

The gate metric is teacher-forced (gold context). The intervention trains
self-context. Pre-declared before eval 3: a self-fed first-code sweep
(diagnose_decode_sweep, 64 held-out episodes, greedy + best-of-K x
temperature) on pl004's best vs pl003's best, same instrument, same seed.

Branch rule (pre-registered 20:47, before the verdict):
- pl004 self-fed >= pl003 self-fed + 5 pts -> self-conditioning ships in
  the graft recipe; pl005 warm-starts from pl004.
- otherwise -> pl003-best recipe (self-conditioning dropped: costs content,
  buys nothing measurable); pl005 warm-starts from pl003.

## 22:32 — the sweep, and the branch

| | greedy | T0.2 | T0.4 | T0.6 | T0.8 |
|---|---|---|---|---|---|
| pl003 (best) | 6.25 | 18.8 | 25.0 | 26.6 | **25.0** |
| pl004 (best) | 3.1 | 9.4 | 17.2 | 10.9 | 17.2 |

(best-of-16 hit rate for the gold first code, 64 held-out episodes, same seeds)

pl004 is below pl003 at every temperature. Rule B needed +5 points; it is
-7.8 at T0.8 and -3.1 greedy. **Branch C.** Self-conditioning is dropped
from the graft recipe: it cost 1.3 points of content in the teacher-forced
exam AND made the door worse under the sampler it was trained for.

Reading: training through 50% own-sample contamination bought robustness to
wrong context and paid for it with sensitivity at position 0 - the greedy
top-1 halved (6.25 -> 3.1). On this trunk, "learn to live with your
mistakes" and "guess the first code right" pulled in opposite directions.
A second negative result, banked: results/sweep_t1_pl004_vs_pl003.json.

pl003's 25% at T0.8/K16 reproduces the diagnostics-night number exactly -
the instrument is stable across nights and checkpoints.

pl005 therefore warm-starts from pl003's best with the pl003 recipe
(honest mask, first-code weight 4, corruption 0.25) and the only change is
the head's eyes: `--n-task-views 4`.

## pl005 — re-projection head (pre-registered, launches ~23:15)

Mechanism: position 0 has no code context; its only input is the 16 trunk
latents through ONE projection. The door fails exactly there. MoLT
(arXiv:2611.34923) Table 2: independent projections of the encoder source
beat one shared projection in 6/6 matched comparisons. V=4 views (view 0 =
the trained task_proj, views 1-3 fresh), every existing token position
unchanged, V=1 proven bit-identical to the committed head on the pl003
checkpoint (forward, no-target, generate, sample). Same judging law: evals
1-3 observation only; judgment at eval 4 = 100% of budget; same bars;
self-fed sweep at the end. Commit 6aa3229 (code), 738156b (guard).

_(pl005 evals and sweep: appended below before morning)_

## 22:55 — pl005 launched

CUDA smoke (2 steps, V=4, warm start pl003 best): `WARM START ... n_task_views=4,
new params=7`; eval at step 2 = 36.91 / 6.13 / CE 4.19 against pl003 best's
36.96 / 6.07 / 4.19 — the warm start landed whole. tmux `pl005` started
22:55:41; recipe `pl003` + `--n-task-views 4`; 4,000 updates (~4.6 s/step),
evals 1–3 observation only, judgment at eval 4; same bars (content ≥ 0.36,
first-code > 0.10); Tier-1 sweep against pl003 at the end. ETA ≈ 04:30–05:10.

## 23:20 — the canvas was empty

The user asked the right question: "we don't have data, or we have a leaky
pipeline, or our pipeline is pressing another thing away?" And then, when
I started to answer too fast: "check your assumptions 12 times."

Checked. The code canvas — the `prefix`/`suffix` the head is supposed to
see around the edit — is built by `hunk_split` with
`git -C data/repos/<repo> show <sha_base>:<path>`. **Six of 583 repos are
on disk.** For the other 577 the command fails silently; `prefix` and
`suffix` come back as empty strings; `NibDataset` encodes EOS-only windows;
the head trains on sixteen pooled vectors of the issue text and no code.

| corpus | episodes | canvas present |
|---|---|---|
| arena | 625 | 625 |
| `nib_sft` | 17,309 | 151 |
| total | 17,934 | **776 (4.3%)** |

Every run from pl001 to pl005 trained and evaluated ~96% blind-canvas. The
6.5% first-code is the number you get writing the first line of a fix from
a bug report alone.

Two things I had said earlier were wrong and are corrected here: position 0
*does* see code (the mask gives every target row the whole canvas block),
and code *does* reach the head — 480 characters of it, where a repo exists.
What is true: the trunk reads only `task_text[:1000]`, and the canvas is
empty for 96% of the corpus. Nobody caught it because the honest-mask audit
measured the target side (filler) and the F19 guard protected the task
pool; the canvas had no guard and no counter.

What this does and does not change: pl005's verdict stands as a clean A/B
on this corpus; what it can mean about recipes is bounded by the defect.
The decisive measurement is queued first for the morning — score pl003's
checkpoint on canvas-present vs canvas-empty episodes. If the canvas
carries the missing information, the fix is data: clone the repos, guard
the dataset, re-run pl003's recipe before any conclusion about the body
rung. Filed as Ruling 0 in the bench sheet (dd130cf). Fix staged, not run;
no training code touched while pl005 trains.

## 23:21–23:46 — fixed overnight, without cloning anything

The user ruled out clones ("storage will explode") and asked whether the
GPU was burning with ROI. It was not: pl005 measured four eyes on a door
that was blind for a bug. Killed at step ~200 (23:20:30, no checkpoint
yet; pl003's best, its init, is intact).

The fix needed one file per episode at its base commit, not 577 repos.
Owners came from the miner's own `gh_cache` filenames (`owner__repo_prlist`):
573 of 577 repos unique, 4 pseudo-repos (subdirectory mines) left empty.
`scripts/fetch_base_files.py` streamed 15,526 files from
raw.githubusercontent in 11 minutes — **569 MB on disk, no git history.**
Of the 1,607 misses, 1,565 are new-file PRs (the canvas is empty by
nature; `git` would return the same) and 42 are genuine 404s (0.2%).

`hunk_split` now falls back to `data/base_files/<repo>/<sha>/<path>` when
the repo is absent. The counter that nobody had: `NibDataset` prints the
canvas fraction and refuses to train below 90% usable. Its first live
firing refused pl006 at 87.6% — and that number taught the right lesson:
the 12.4% were new files, not defects. The guard now separates
legit-empty from missing and gates on the defect rate.

**Adversarial testing, after the user's correction.** "Your failing tests
are assertions that it will fail — you are not making unexpected test
cases." True: every real bug of the night (the `or` KeyError, the `||`
regex, the 4-vs-3 tuple) was caught by real data, never by a test. So the
fix ships with five PROPERTY tests over the whole corpus, invariants the
author does not choose: the fetcher picks exactly the hunk `hunk_split`
picks on all 17,934 episodes; **14,054 cached files each contain their
hunk's own `old_lines` at `old_start` — 0 mismatches** (owner, sha, path
and alignment verified per download); cache canvas ≡ git canvas on all 625
arena episodes; hostile inputs to the counter; 17k fuzzed diffs never
raise. One of those tests first failed on its own harness (recycled
`id()`s) — the adversarial net catching the tester.

## 23:44 — pl006 launched: the canvas experiment

pl003's recipe exactly, warm start pl003 best, one variable — the canvas
is now populated (usable 96.5% of 17,784: present 87.6% + new-file 8.9%;
missing 3.5%, to be chased by owner overrides). Same judging law: evals 1–3
observation, gate at eval 4, bars unchanged, Tier-1 sweep vs pl003's 25.0
at the end. The question it answers is the one every earlier run could
not: **what does the head do when it can see the code?** ETA ≈ 05:30.

## 04:50 — pl006 judged: the canvas sharpened the door, it did not widen it

| | eval 1 | eval 2 | eval 3 | eval 4 (verdict) |
|---|---|---|---|---|
| content (pl003 blind: .3635 .3664 .3696) | .3681 | .3686 | .3712 | **.3735** |
| first-code (pl003 blind: .0624 .0726 .0607) | .0776 | .0821 | .0861 | **.0928** |
| val_ce (pl003 blind: 4.22 4.20 4.19) | 4.233 | 4.243 | 4.228 | 4.183 |

First-code rose at every eval — the first monotone 4/4 rise in any run
(+0.5 pts per 1,000 steps; ×1.53 over pl003's final). It still missed the
bar (0.093 vs 0.10) and the run was killed by its own gate, rc=2. Content
+0.4 pts over pl003: within noise.

Tier-1 sweep, n=160 held-out (the 64-episode number was inside the noise
band; ruling 0a moved the verdict sweep to 160):

| | greedy | T0.2 | T0.4 | T0.6 | T0.8 |
|---|---|---|---|---|---|
| pl006 (canvas) | **0.0875** | 0.131 | 0.219 | 0.263 | 0.256 |
| pl003 (blind) | 0.0438 | 0.163 | 0.231 | 0.281 | 0.244 |

Reading: the canvas **doubled greedy first-code** (×2.0) and left
pass@16 unchanged (Δ +1.2 pts, SE ≈ 4.8). The head became sharper at its
mode; its reach did not widen. That is the signature of an information
ceiling at this input budget — the 480-char canvas + issue text carry
enough to make the best guess twice as good, not enough to put the right
first code inside 16 samples more often. By ruling 0a this is branch F
(T < 0.30, C < 0.38): pl007 = re-proj head A/B on the populated canvas;
and the Dory reference test (same 160 episodes, same codec, same first-code
metric) now decides between "canvas too small" (condition B ≫ A) and
"target unpredictable from any model" (B ≈ A ≈ 9%) — which is the user's
"the training objective itself was a mistake" question, put to a
measurement instead of an opinion.

Also corrected tonight, before it hardened: a hypothesis that the first
code was an indentation token. False — the codec is hierarchical (200
codes per 48-token window); the first code is the coarse latent of the
first ~190 characters of the fix, a deterministic function of the text.
The target is well-posed.

## 08:53 — the door metric is a prior: three measurements, one conclusion

Power died 05:38:01, back 08:15:46 (journal). Lost: the Dory rerun at
100/160 and ~2 h 38 min of darkness. Kept: every commit before 05:18.
The reboot guard auto-launched pl007 at 08:15:55 before the evidence it
was gated on existed; killed at four minutes old, HOLD latch added
(6d0b1b1). The chain re-ran 08:21–08:52.

**Dory 4B, same 160 episodes, same codec and metric** (thinking off,
harness self-check clean): exact first code **5.0%** with the head's
480-char canvas, **5.6%** with three times more code; exact first
**line** 1.25%. A 4B code model writing plausible fixes at the right
place cannot guess the exact first line either. Bigger canvas is not
the lever.

**Majority breakdown of pl006's hits:** the most common first codes
decode to import blocks ("import importlib.util / import os / import
pathlib…"). 11 of 160 held-out episodes share one code; 4 of the head's
14 greedy hits are that code. On the 149 non-majority episodes the head's
greedy is 6.7%, pass@16 21.5%.

**k-NN on the trunk latents, no head at all:** the 16 nearest training
episodes by latent cosine contain the gold first code **25.0%** of the
time — the head's pass@16 is 25.6%. Sixteen *random* episodes already
contain it 16.3%. The head extracts no more first-code information from
its inputs than a lookup does.

Conclusion (user, 00:55: "the training objective itself was a mistake"):
confirmed. Per-token CE toward an exact-code target optimizes a corpus
prior. Not steps (pl001), not canvas size (Dory B), not views (same
metric). The lever is the objective — sequence-level reward: does the
edit apply and pass the tests. pl007 HELD; ruling 0b written; the next
GPU work is the first end-to-end, sequence-level measurement of pl006.

## 09:05 — the correction: judge the fix, not the copy

User: "Dodi is not an idiot… it is not a copy paste so did you check
that are we trying to become copy paste machines… exact copy might not
be possible but functional copy has to be possible." Correct, and the
three measurements above are all copy-paste tests. A judge was built
that does what the user asked: splice the candidate edit into the real
base file, parse it, run the episode's fail-to-pass tests in the era
venv. Law attached before the first number: the GOLD edit must pass
this judge at ≥95% or every number from it is void. That law earned
its keep five times before it passed.

## 09:11–10:40 — five defects between us and a true number, all ours

1. **Venv guard mis-read its own record** (the field is the interpreter
   path; I appended `bin/python`) → all 479 skipped, "judged 0". Fixed.
2. **Node ids are not a protocol.** The F2P node ids mined from the PR
   test diff do not exist as collected names on pytest (`ERROR: not
   found`, exit 4): gold 8/45. Worse: the audit had stamped those
   episodes **pass vacuously** — base and gold both exited 4, and the
   `ERROR: not found` line never matched its `FAILED `/`ERROR ` filters.
   The judge runs F2P FILES (the audit's file-level branch).
3. **Shared venv races.** Every episode `pip install -e`s its worktree
   into the per-repo venv; six same-repo episodes in flight overwrite
   each other's package location — gold 26/45 in parallel, passing
   serially. Parallel across repos, serial within.
4. **Eleven pytest episodes fail their own gold** at file level (a
   terminal-color test, a namespace-package test — environment, not
   the edit). Excluded by per-episode calibration, counted, never
   dropped silently. **Judgeable arena set: 72** (click 37, networkx 1,
   pytest 34). Of the 160 held-out episodes, 7 are judgeable (+3
   excluded) — the honest functional denominator for pl006 is small.
5. **The decoder was corrupting every candidate.** The gold self-test
   came back at 0.40–0.64 similarity — for GOLD codes. Measured on the
   real codec: 99.7–100% token accuracy on every real position, but it
   **never decodes EOS** (p(EOS) ≈ 1e-4; EOS rank ~4,861) — where a
   target window had EOS padding it emits invented, plausible code
   (gold: 4 import lines; decoded: 6) — and a backed-up final window
   repeats the previous tail by construction (F16). Decoder now
   reassembles under the windowing law and ends the middle where the
   decoder starts guessing (argmax confidence < 0.3 with no confident
   continuation: real positions median 1.00, pad positions median 0.05;
   exact length 52/58 short golds, misses 1–3 tokens late, never early;
   0 false cuts on 315 full windows). Gold round-trip over all 479:
   **exact text 228/479, median similarity 0.995.** Anything that read
   NCM output as text before today was reading codec hallucination;
   the door metrics compared codes and were not touched.

Plus three small ones the same morning: a `{pb}`/`{sa}` placeholder
that crashed Dory's whole-file run before a token was generated; the
greedy sampler indexed as one row; k=4 sampling OOMs at batch 8×4 on
the 3060 (batch 4).

## Dory under the fragment protocol: 1 pass, 2 real fails, 4 shape fails

On the 7 judgeable held-out episodes, fragment protocol, boundary
duplicates dropped: **one functional pass** (pytest#11308 — once the
`def` line Dory re-emitted was removed, its edit passed the tests), two
genuine failures (parse, tests fail), and four failures that are the
protocol's shape, not the model's logic: two indentation mismatches,
one canvas cut mid-expression (the gold begins with `)`), one cut
**inside a string literal**. An LM cannot know it is inside a string;
the NCM head can only because it was trained on this exact canvas.
That is the user's point, measured. Ruling: fragment judging is the
head's native format and fair for it; the Dory reference is the
**whole-file protocol** (whole base file + issue → whole corrected
file), whose gold control passes **72/72**.

## 10:45 — where this stands

GPU chain: pl006 greedy on the judgeable held-out, then k=4 at T=0.8
(pass@4 is the precondition for sequence-level reward: no variance, no
gradient). Dory whole-file on the 72 runs next. pl007 stays HELD. The
question the day set out to answer — can the head's edit be a
*functional* copy — has a calibrated judge now and no number yet.
Nothing on this page is a result about the model; it is the instrument
being made honest.

## 10:30–13:35 — the environment factory: 17,309 episodes, no clones

The user asked for every episode to have a working test environment,
not 160. The verifier (`scripts/verify_functional_labels.py`) builds one
per episode from two commits: a bare object cache per repo, a history-
free worktree, a python-era venv, every dependency resolved as of the
PR's merge date, then the contract — tests red at base, green at gold.
It ran at full-corpus scope from 10:52 and the first 1,324 receipts
taught more than the pilot did: 319 passed, and every dominant failure
class was OURS, not the data's. Ten versions in three hours, each one
earned by a measured histogram, never by a guess:

- v6: pytest-cov/xdist in the era tooling (35 of the first 49 "gold
  fails" were the repo's own `--cov` addopts); node-level gold acceptance
  (an unrelated flaky test must not veto the PR's own tests, anyio#597);
  plugins disabled by ENTRY POINT name (pytest_memray registers as
  `memray`); venvs rebuilt when the builder changes (starlette's venv
  held anyio 4.0.0 from the cutoff-less pilot — uv never downgrades).
- v7: Django's own `tests/runtests.py` runner (145 episodes in the first
  1,324); a `--basetemp` per episode (parallel pytest processes raced on
  `/tmp/pytest-of-user/`, pip's "Directory not empty"); newest-era-first
  for 2023+ repos (their python_requires is a floor, not the dev era).
- v8: build backends installed ONE BY ONE — a single resolution failed
  wholesale on `pkg-resources` (absent at old cutoffs), so hatchling,
  poetry-core and flit_core never landed and every no-isolation build
  died; the repo's own pytest choice kept (pydantic and scikit-learn
  need pytest 7 on a 3.8 era); legacy `setup.py develop` instead of a
  copied install (pip's conftest inspects its own source tree).
- v9: a pretend version for VCS-versioned builds in a history-free tree
  (black via hatch-vcs: "unable to detect version"); materialization by
  `read-tree` + `checkout-index` because `git archive` honours
  export-ignore and silently drops files tests need (pip's common
  wheels); a sibling-module PYTHONPATH for tests that import a neighbour.
- v10: that PYTHONPATH guarded against stdlib shadowing (pip's
  `_internal/utils` holds `virtualenv.py` AND `typing.py`; putting it on
  the path broke `from typing import Any`).

What stays excluded, honestly: torch-class trees (policy skip, counted),
pip's functional tests (the repo expects a prep script that downloads
wheels — we do not run repo scripts), black's test-data files that the
miner labelled as tests (14 episodes, a label defect, not an environment
one), aiohttp's C extensions (its build needs a Cython prebuild step).
At 13:35 the run relaunched under v10 with 79 of its first 93 passing;
the corpus number lands overnight.

## 13:15 — the judgeable set was not load-bearing

Dory's whole-file run finished: 6 of 72 (8.3%). Before quoting it I
checked WHERE it passed. Five of the six were on canvases that cannot
influence the tests: click#1591's canvas is the Windows-only
`_winconsole` module (the real fix was in another file), click#1807's
is `docs/conf.py`, pytest#9441's tests simply *skip* when the fix is
absent. Verified directly: with the canvas reverted to base, click#1591
passes 56/56. Any text passes those episodes, including Dory's output
truncated mid-line. The same five inflate the fragment number.

Root cause, the same species as the morning's vacuous audit passes: the
judgeable 72 were calibrated by "gold passes" and never by "removing
the canvas change makes the tests fail", and the arena's own
load-bearing check had counted pytest's exit 4 ("node not found") as a
failure. The missing calibration now exists
(`scripts/load_bearing_calib.py`: full gold applied, canvas reverted,
the F2P FILE tests must fail for real — exit 1; exit 4/5 means nothing
ran and is never a fail). Result on the 72: **49 load-bearing** in both
protocols, 23 that any candidate passes. The judge excludes those 23
and counts them (`excluded_not_load_bearing`); every condition is being
re-judged against the 49.

Two lessons, both already laws and both earned again: a gate must be
shown to FAIL before its passes count (the gold control proves the
judge can pass; the load-bearing calibration proves it can fail); and
read a number's *rows*, not its rate, the first time a condition runs.

## 13:40 — where this stands

pl006 sampled 4 tries on the 7 held-out: one of 28 parsed and passed
(pytest#10081, try 2); 26 of 28 do not parse as code. Whether #10081 is
load-bearing is in the calibration file, and the honest pass@1/pass@4
on the 49 comes out of the re-judgment now running, together with Dory
whole-file and fragment. pl007 stays HELD until those numbers exist.
The environment factory runs through the night; the arena's 625
episodes follow it under the same verifier, so the judgeable set of the
future is calibrated by construction, not by today's repair.

## 13:43–15:45 — the 0/49 was three things, none of them Dory

Dory under the two fragment protocols (fill the hole; search/replace
the region), judged on the 49 load-bearing: 98 generations, **0/49 in
both**, parse rate 0.061, judge valid. Ruling 0d (e3873d6) made
load-bearing the definition of judgeable and retired whole-file and
cond-A. Then the rows. 94% of the failures were "splice-shape": the
output dedented to column 0, or whole functions where a region was
asked for. The user asked the question that mattered: *did you tell it
what to do?* Three counts, each a defect on our side:

1. The "issue" in the prompt was the merge title, 57 characters,
   `Merge pull request #11308 from reaganjlee/iter-reporting`. The
   failing test was never shown. Task-text census (`probe_task_text.py`):
   of the 49 load-bearing, 20 are merge titles and 11 PR titles: **69%
   state no problem**. Corpus-wide, 17,309 episodes: 8,713 described
   (50%), 7,272 title-only (42%), median 482 characters. A model that
   returns the code unchanged is answering an unspecified request
   correctly.
2. Raw regenerated Dory output carried the right indentation
   (`    try:` at four spaces). Our `strip_fences` called `.strip()` on
   it and deleted the leading whitespace. The 94% was manufactured by
   our glue. Fixed in 9584ef9 (leading whitespace never stripped, test
   added).
3. No tools, no second look. A one-shot generator cannot read the test,
   run it, or retry. That is a harness fact, and it is where the day
   turned.

## 15:50–16:55 — the real harness, and the first honest reference

User ruling, verbatim in spirit: no Hermes Agent for the gym (a
45,000–80,000-token system prompt cannot sit under a small model); use
Pi Durable itself, isolated, stripped, never a system-wide harness.
Text-in baselines first: gemma4:31b produced the gold fix verbatim on
the described click#1551 in 269 s and thought for 642 s to a cut-off
non-answer on the undescribed pytest#11308 (34 of 60 layers on CPU,
rejected). bonsai-2:9b: gold fix verbatim in 22 s on the described
episode, a wrong guess in 28 s on the undescribed one. My hand-rolled
harness: 0/5. The real Pi Durable (`@earendil-works/pi-agent-core@0.99.2`,
SQLite sessions, four tools, `gym/pi_harness/`, 205 MB, local only):
**1/5**, click#1551 PASS in 11 turns and 51.1 s (16 tests), where my
look-alike had failed the same episode. Commits 9584ef9 → 2d141ee →
fdccbdf → a69e1b0. Loop timing, measured: episode 6 / 12 / 32 / 51 /
169 s; first turn median 4.9 s, later turns 2.0 s; workspace plus judge
1.3–1.5 s. The hand-rolled runner is retired.

Corpus at 17:11: 1,349 processed, 606 usable (45%); pace 3.9 episodes a
minute now that the heavy repositories install for 200–400 s each, so
two and a half to three days, not the twelve to twenty hours estimated
this morning. Two enrichment findings, both ours to fix: 2,884 of
17,309 episodes (16.7%) have no canvas on disk, and the fetch run added
zero, so they are a different class (owner-ambiguous names such as
`core`, `monkey`, `models`; 404s; path mismatches); and the first gold
diff materialization from the bare cache produced 1,405 diffs and 1,304
empties (c741f22).

## 17:15–17:40 — Inkling: a 0/5 that measured the loader

inkling-2-mini:26b-a5b (26B, 5B active, 19 GB IQ4) through the Pi
harness: five episodes, each one turn, no tool call, no text, 30–66 s.
Invalid. The server log shows why: Ollama loads Inkling as three things,
the main model plus a speculative draft model (703 MB and its own 788 MB
compute buffer) plus a vision projector (~720 MB), and the fitter
alternates between two layouts on every request. Layout A: 44 of 49
layers on GPU (7,683 MB), then the draft fails (`failed to create MTP
context`, `cudaMalloc failed: out of memory`). Layout B: **25 of 49
layers on GPU** with a 7,829 MB compute buffer; the draft fits. The
layout that serves keeps 24 layers on the CPU, and every token walks all
49, so the GPU idles through half of each token: 19 GB against an
11.9 GB card. Each harness request landed inside one of the A-fails-B-
reloads and came back empty (`done_reason: load`, the same trap as
15:55). After enough failed fits the loads fail outright (HTTP 500)
until the server is restarted. User ruling: Inkling is out of reach on
this card; Dory and bonsai are the references.

## 17:42 — Dory on the same ruler

Dory is an HF checkpoint, not an Ollama model, so it gets the adapter
the harness can talk to: `scripts/dory_server.py`, an OpenAI-compatible
server around transformers that applies Dory's own chat template with
tools (Qwen3-coder XML format), parses `<tool_call><function=…>
<parameter=…>` into `tool_calls`, and casts the XML text values to the
tool schema's types (the template emits `"1129"` where the tool wants an
integer). First smoke: a read request comes back as a correct tool call
with Dory's reasoning written as visible content before it. The
five described episodes run under the same `gym_pi_run.py` that scored
bonsai.

## 17:45 — where this stands

Two references are now on the same ruler, the one the head will be
measured on: bonsai-2:9b, 1 of 5 described episodes in the real Pi
Durable harness; Dory under the same runner via the adapter, result in
the next entry. The training question for pl007 is no longer "which
fragment protocol" but "the harness's own edit format, learned from
gold diffs and from teacher trajectories, judged by the same tests."
Inkling is out of reach on this card. The environment factory runs on
(1,349 of 17,309, 45% usable); the canvas and gold-diff gaps are
measured and queued.
