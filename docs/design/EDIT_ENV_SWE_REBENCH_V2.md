# The edit environment: SWE-rebench V2 (owner's decision, Saturday 5 December 2026, 08:55 IST)

Owner, verbatim: "this is the test/training env: SWE-rebench V2 (arXiv 2602.23866), 32,000+ containerised
tasks, 20 languages, pre-built images; 120,000+ more with install instructions and fail-to-pass tests".

This replaces the plan of scaling edit episodes through our own mining. Rule recorded the same morning:
data scaling must not be the headache. The mined episodes (`data/episodes`, 625; `data/nib_sft`, 17,309)
stay as a bounded supplement, not as the scaling source.

Everything below is read from the paper (arXiv 2602.23866v1, Nebius) on 5 December 2026 unless marked
"not verified".

## 1. What it is

| Fact | Value | Source |
|---|---|---|
| Containerised set | `nebius/SWE-rebench-V2`: 32,079 tasks, 3,617 repositories, 20 languages, years 2014 to 2025 | paper 3.7 |
| Recipe set | `nebius/SWE-rebench-V2-PRs`: 120,000+ tasks with install and test recipes and metadata; problem statement generated from the pull-request description; not containerised | paper 1, 3.6 |
| Languages | Python 21.6 percent, Go 20.6 percent, then JS, TS, Rust; C++ is in the kept-task table (35,099 kept candidates) | paper 3.7, A.1 |
| Task size | median 3 files and 34 lines changed; 90th percentile 9 files and 181 lines | paper 3.7 |
| Funnel | 29.5M pull requests, 8.59M with tests, 805,598 linked to an issue and with tests, 583,809 after repository filtering, 41,349 with a verified fail-to-pass test, 32,079 after the issue-clarity filter | paper table 1 |
| Repositories | permissive licences only; resolved issues and merged pull requests that add or modify tests | paper 3.1 |
| Environment | one Docker image per task holding the repository source and all dependencies; tests run without network installs; base image per language and toolchain version | paper 3.2 |
| Verification | test patch applied, FULL test suite run (before the fix); solution patch applied, full suite run again (after the fix); a task is kept only with at least one fail-to-pass test | paper 3.3 |
| Issue clarity | three judges (gpt-oss-120b, GLM-4.7, DeepSeek-V3.2) must all rate the issue adequate | paper 3.4 |
| Metadata per task | difficulty, pull-request category (12), diagnostic labels B1 test-suite coupling, B2 implicit naming, B3 external dependency; generated interfaces (names and signatures the tests exercise) | paper 3.5, 4.3 |

## 2. Reference numbers on it (300 tasks: 60 each in Python, JavaScript, Go, Rust, Scala; mini-sWE-agent; three runs per task)

| Model | Python pass@1 | all five pass@1 | pass@3 |
|---|---|---|---|
| Claude Opus 4.5 | 36.1 | 25.2 | 32.7 |
| GLM 4.7 | 27.2 | 21.3 | 26.7 |
| MiniMax M2.1 | 26.1 | 19.2 | 27.0 |
| Gemini 3 Flash | 25.6 | 18.1 | 27.7 |
| DeepSeek v3.2 | 23.3 | 17.4 | 25.0 |
| GPT 5.2 | 20.6 | 17.0 | 25.0 |
| gpt-oss-120b | 8.9 | 8.8 | 14.3 |

These are agent runs with a full agent scaffold and many tool calls. They are the ceiling to compare against, not our protocol.

## 3. What the paper says it does not do

- Training ablations on filtered subsets are not included (paper 5).
- Only single-container projects; no multi-service systems (paper 5).
- Reward noise exists; the B labels exist to filter it (paper 5).

## 4. Fields of one task row (verified from the dataset card at 08:52 IST) and what is still open

Verified fields: `base_commit`, `created_at` (2014-11-10 to 2025-10-31), `image_name`
(`docker.io/swerebenchv2/<repo>:<pr>-<sha7>`, one image per task), `instance_id` (`<owner>__<repo>-<pr>`),
`interface` (text, may be empty), `language` (20 values), `license` (16 values, per repository, for example
MIT, BSD-3-Clause), `patch` (the reference solution, 198 to 252k characters), `pr_description`,
`problem_statement`, `repo`, `test_patch`, `FAIL_TO_PASS` (list of test identifiers), `PASS_TO_PASS` (list),
`install_config` (`base_image_name` such as `python_base_310`, `docker_specs`, `install` commands,
`log_parser`, `test_cmd`), `meta` (`llm_metadata`: code A or B, confidence, `detected_issues` B1 to B6,
`difficulty`, `external_urls`, `intent_completeness`, `pr_categories`). Format: parquet.

Still open:
1. The dataset's licence and the licence of the runner code.
2. Image sizes on disk and the time to pull and run one task on CPU (task K1, Kolkata).
3. Whether a train/test split is predefined or we must freeze one ourselves.
4. How many tasks are Python, C, C++ and Rust after the clarity filter.
5. Whether the images run on the Kolkata box and on this machine (Docker 29.10.1 in host-network and vfs
   mode, kernel BTF workaround).

## 5. What it changes for us

- The ruler for "fix it or keep it, never corrupt it" becomes: on held-out SWE-rebench V2 tasks, the fail-to-pass
  tests pass after the edit and the pass-to-pass tests still pass. Split frozen before any training on it.
- Training episodes come from the containerised set first (verified by the paper's own dual pass); the recipe
  set is the second tier, to be containerised only if needed.
- Our own environment building (`scripts/verify_functional_labels.py`, 4,921 receipts, 1,091 passing) stops
  being on the critical path.
- Open design problem, to be solved with measurements: a task is a repository plus an issue text; our
  model edits a window of about 1,024 tokens. Locating the window is the new first question.

## 6. Research split (owner's go at 08:52 IST)

| Side | Question | Deliverable | Status |
|---|---|---|---|
| Kolkata (Ariyan's agent, 4 TB disk, 32 GB RAM) | task K1: run 10 Python tasks end to end from the containerised set (pull, run before the fix with the test patch, apply the reference fix, run after); record image size, pull seconds, test seconds, peak memory, failures; the 10 are the first Python rows with a non-empty PASS_TO_PASS and all B labels false | one markdown table with the commands, as a pull request under `docs/collab/` or in `/work/chintak/collab/from-kolkata/` | posted in the chatroom as message 5 at 08:52:50 IST, together with the request for their hand-off; no reply yet |
| Mumbai (this agent, reading only while the codebook trains) | dataset licence, runner code, language counts after filtering, any predefined split; mapping of a task row to our episode schema | this file, extended | fields done 08:52; the rest open |
