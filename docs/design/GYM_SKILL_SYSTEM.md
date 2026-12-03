# The Gym as a System of Skills — design from the present-day context

Written 2026-12-03 11:20 from the measured lessons of the Chintak campaign
(chronicle 009, bench rulings 0–0c.2, verifier v6). This is the design I would
build for a FRESH project given everything learned today: the architecture
first (what the machines are), then the skill system (how an agent runs it).

## 0. What "the gym" is

A gym is a place where a policy proposes code edits and a referee that cannot
lie says whether the edit worked. Five parts, each a machine with receipts:

1. EPISODE STORE — what to attempt (task, repo state before/after, tests).
2. ERA FACTORY — a working test environment for every episode, without clones.
3. REFEREE — mechanical pass/fail, with proof it can fail and proof it can pass.
4. POLICY INTERFACE — how any model plugs in (two protocols), model-agnostic.
5. LEDGER — receipts, results.json, rulings, chronicle. Numbers live only here.

Design rule that shapes all five: **every machine must be able to say
"ERROR about myself"** (broken environment, invalid judge, vacuous pass).
A machine that can only say yes is not a machine.

## 1. Lessons that became laws (why each part is shaped the way it is)

| Measured lesson (today) | Law | Lives in |
|---|---|---|
| Audit stamped pytest passes VACUOUSLY (exit 4 at base AND gold; "ERROR: not found" never matched its filters) | Nothing failed + nothing collected = ERROR, never pass. Count collected tests beside failures. | Referee |
| Gold control #2 read 50.6% → judge INVALID | Positive control (gold) ≥95% or every number is void. | Referee |
| 6 workers, shared per-repo venv, `pip install -e` per episode → neighbours' packages imported (gold 26/45 parallel, passing serial) | Parallel across repos, SERIAL within a repo. | Referee + Factory |
| Node ids mined as `path::test_name` don't collect on pytest (class-qualified, parametrized) | Red-at-base on NODE ids (absent = red only if the diff touches the test file); green-at-gold on the FILE, or on nodes alone when real at gold. | Referee |
| anyio#597: 140 passed, 1 unrelated flaky failed | One unrelated test must not veto the PR's own tests. | Referee |
| Dory re-emitted the prefix's last `def` line, included suffix's first line, one gold began with an empty line | Fragment judging needs `--normalize` (≤4 duplicated boundary lines dropped). | Policy interface |
| An LM cannot know a canvas cut lands mid-expression or inside a string literal | Two protocols: fragment is the head's native format; whole-file is the LM reference. | Policy interface |
| Decoder duplicated a chunk in EVERY candidate (windowing backup) and invented plausible code at EOS positions (never decodes EOS) | Gold round-trip is the gate before trusting any candidate text (Rule D end detector; 228/479 exact, median 0.995). | Policy interface |
| 17,309 episodes existed; working environments for 160; 338/479 golds never audited | Data is rarely missing; the handling pipeline is. Fix at FULL-CORPUS scope. | Factory |
| Arena repos (click, pytest) are dependency-free; every install class is invisible there | Validate environment building on a BREADTH sample before quoting yield or cost. | Factory |
| `git apply` in a dir nested in our repo silently skipped every hunk, exit 0 → every non-arena "gold fails" was false | `GIT_CEILING_DIRECTORIES` at the workdir parent; "Skipped patch" = failure. | Factory |
| venvs built before the cutoff existed stayed polluted forever (starlette: anyio 4.0.0; uv never downgrades) | Stamp venvs and receipts with the builder VERSION; rebuild once on change; resume trusts only passes + same-version receipts. | Factory |
| 35 of first 49 gold-fails were the repo's own `--cov` addopts | Era tooling carries pytest-cov/xdist/rerunfailures; retry with `-o addopts=`; disable plugins by ENTRY POINT name. | Factory |
| torch repos: litgpt pulled 4.9 GB in 2 min | Heavy-deps skip + disk guard are POLICY inside the machine, not operator judgement. | Factory |
| pl001: val CE 4.22→3.01, behavior FLAT | The objective is not the behavior. Train on sequence-level mechanical reward; judge functionally. | Trainer |
| Exact first-code metric: majority floor 0.069, kNN latents 0.250 ≈ head 0.256, Dory ≈0.05 | A metric the majority class or a lookup can pass is not a metric. Prior-check every metric before believing it. | Ledger (rulings) |
| pl006 greedy full edit: 0/7 parse — not code | Read the model's output as TEXT before any number; a model that emits non-code has a decode/objective problem, not a sampling one. | Policy interface |
| pkill -f self-matched the invoking shell (3×) | Kill by PID from /proc/<pid>/cmdline; clear lock dirs after kills. | Factory ops |

## 2. Architecture — the five machines and their contracts

### 2.1 Episode store
Record: `repo, pr, sha_base, sha_merge, merged_at, task_text, f2p_files, f2p_nodes, hunks, p2p_files`.
The gold diff is NOT stored; it is materialized from the two shas on demand.
Storage: bare object cache per repo holding only the commits episodes need
(~35–60 MB per repo), deleted after verification; receipts kept forever.

### 2.2 Era factory (`verify_functional_labels.py`, v6)
Input: one episode. Output: a receipt `{g1v_status: pass|excluded, reason, kind, verifier, era, install_mode, seconds, evidence}`.
Pipeline per episode:
1. fetch sha_base + sha_merge depth-1 into the repo's bare cache (lock per repo);
2. `git archive sha_base | tar -x` into a history-free worktree (no `.git`; ceiling set);
3. python era from `python_requires` → ladder [spec, 3.8, 3.9, 3.10, 3.11];
4. era venv per (repo, era), stamped `.gen_<VERSION>`, rebuilt once on change;
5. install: era setuptools/wheel, build helpers, repo requirements (dev/test first), `--no-build-isolation` retry, extras fallback, legacy-setuptools non-editable path, install-what-the-tests-import (never the repo's own module); every install resolved `--exclude-newer <merge date>`;
6. RED at base (nodes; file fallback) → vacuous guard → apply gold diff (`git apply`, skip = failure) → non-editable re-install → GREEN at gold (file OR nodes) with retries: addopts reset, missing module, plugin disable by entry point, pre-6 pytest API;
7. verdict: pass, or excluded with a KIND that names the cause; P2P recorded, never excludes.
Policy: heavy-deps skip counted; abort under 80 GB free; parallel across repos, serial within; receipts versioned; resumable.

### 2.3 Referee (`functional_judge.py` + `bench_one.py`)
Input: candidate edits (gens jsonl), cond, protocol. Output: `judged, parse_ok_rate, f2p_pass_rate, per_repo, excluded_gold_fail, JUDGE_VALID`.
Laws: one subprocess per episode (skip-not-crash); gold control first (`--calibrate`); gold <95% → JUDGE_INVALID and every number void; serial within repo; F2P FILES for green; `--normalize` for fragments; `--whole` for whole-file candidates.

### 2.4 Policy interface (model-agnostic)
A policy is anything that maps (canvas condition) → (candidate text). Two protocols:
- FRAGMENT (canvas-holdout): apply full gold, revert the canvas region to base, model fills the middle. Native for a codec/latent head. Needs normalization and a load-bearing canvas check (gold-minus-canvas must FAIL the F2P tests).
- WHOLE-FILE: model gets the whole base file + issue, returns the whole corrected file; the candidate IS the canvas file. Fair for any LM.
Gates before any number: (a) decode round-trip of gold through the model's decoder; (b) read the candidate as text (parse_ok); (c) then judge.
Reward = F2P pass (mechanical). P2P = filter. Diff minimality and round efficiency = later terms, each with its own measured prior check.

### 2.5 Ledger
results.json is the only numeric truth; rulings are pre-registered (thresholds written before numbers land; verdicts never amended); chronicle updated same-day in plain words; every ruling cites the gold control it stands on.

## 3. The skill system

Doctrine: tiny skills with routers; each leaf earned from a measured incident; imperative rule + why; long protocols in `references/`; descriptions ≤60 chars, no colons. The agent loads the router, the router routes by situation.

```
gym-router                      entry: "designing or running the code-editing gym"
  ├─ gym-architecture           the five machines + contracts + episode schema   (this doc §2)
  ├─ gym-mine-episodes          mining, diff parsing, hunk blocks, F2P ids as hypothesis
  ├─ gym-era-factory            environments at corpus scale: clone-free, era venvs, merge-date, VERSION rebuilds, heavy policy, git-apply ceiling, lock hygiene
  ├─ gym-referee                positive control, red/green protocol, subprocess isolation, serial-within-repo, calibrate, JUDGE_INVALID
  ├─ gym-rollouts               history-free sandbox, canvas-holdout, test-file canvas forbidden, two protocols, decode round-trip gate, k-seeding
  ├─ gym-reference-lm           the fair LM reference: whole-file protocol, thinking off, prompt asserts
  ├─ gym-trainer                tier-baseline advantage, pass-rate-in-the-middle oracle, wall-clock budget, mechanical reward only, sequence-level reward
  └─ gym-rulings                metric prior-check, pre-registered thresholds, results.json truth, chronicle same-day, verdicts never amended
```

Each leaf carries: the rules (from §1 that belong to it), a checklist the agent must tick before claiming a number, and `references/` for the full ladder (the existing `data-audit-protocol.md` moves under gym-era-factory).

The existing router `chintak-gym-router` becomes `gym-router`; `rl-gym-code-editing` is no longer speculative — it is `gym-architecture`.

## 4. Operating loop (the order is the design)

1. MINE episodes → store (schema above).
2. BUILD environments at FULL-CORPUS scope with the era factory. Read the first ~100 receipts' reason histogram; fix the dominant class; bump VERSION; restart (passes stand). Never quote a pilot's yield as the corpus yield.
3. CALIBRATE the referee on gold: ≥95% or stop. Exclude-and-count env-flaky episodes.
4. REFERENCE: run the LM baseline under the whole-file protocol → the yardstick's zero point.
5. DECODE GATE: round-trip gold through the policy's decoder; read candidates as text.
6. ROLLOUTS: k samples per episode, seeded; judge each; pass@1 / pass@k on judgeable episodes only.
7. TRAIN only with the mechanical reward; advantage across same-tier episodes; curriculum by pass-rate-in-the-middle; budget by rollout wall-clock.
8. JUDGE at 100% budget once; never amend.
9. RULE + CHRONICLE the same day; cite the gold control.

## 5. Forbidden (negative laws)
Synthetic episode generators; LLM judges; exact-match door metrics; k-samples-per-episode advantage baselines; silently dropped episodes; resuming exclusions across verifier versions; test-file canvases; history-carrying sandboxes; quoting pilot numbers as corpus numbers; a referee that has not been shown to fail.

## 6. Measured costs (today, this hardware)
Warm episode 6–15 s; new-repo build 30 s to a few minutes; gs-quant-class ladders up to 10 min; object cache ~35–60 MB/repo; venvs mean 26 MB (heavy trees GBs, skipped); full corpus ≈ 12–20 h on 6 CPU workers; GPU: one model at a time, Dory 4B ≈ 7.4 GiB, chain ordered by the live question.
