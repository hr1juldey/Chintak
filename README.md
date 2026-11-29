# Chintak — "the thinker"

Implementation home of the **LNCM campaign** — Liquid Next-Concept Modeling for
**diff-based code editing**: a CfC liquid cell carrying a constant-size concept
state across NCM levels / denoising rounds, Δt-gated by the refinement
schedule, trained on real code evolution (git history of mature pre-LLM repos).

- Campaign research + plan (read-only): `~/Downloads/Ideapot/ncm-liquid-loop/`
- Campaign budget: through **2026-11-30**. Deterministic gates G0–G5.
- Hardware: RTX 3060 12 GB (Ampere SM86 — no NVFP4/FP8; NF4/QLoRA only).

## Where the campaign stands (2026-11-29)

Three rungs on the December ladder: **codec frozen** (90.55% window fidelity,
D9 retention gate PASS, `models/codec_v1.pt`) → **nib SFT running** (64M
edit-head, 12 layers, honest per-code metrics after F19/F20) → RL stage
after the December bench. A **continuous prepare→consume→evaluate pipeline**
now runs the training campaign unattended:

```
discovery (3,945-repo GitHub pool)  →  mining shards (CPU, year-sliced,
                                       resumable, done-set tracked)
        ↓ episodes.jsonl (grows monotonically)
pipeline supervisor  →  fast tests → preflight (every model input asserted)
        ↓ GPU free + ≥25% new data
fresh training leg  →  12-epoch data law → MLflow verdict → state file → loop
```

Grading doctrine: the gym's **CPU pytest referee** is the style-invariant
scorer — tests pass or they don't; variable names and style never counted.
Exact-match metrics are stage-1 training signals only (see the F20 lesson).

## The failure ledger and the chronicle

This repo's most valuable artifact is its record of what went wrong:

- **`docs/research/FAILURE_LOG.md`** — F1–F20, written at fix time, each with
  root cause, measured evidence, the fix, and the general lesson. Headlines:
  the copier (F17: teacher-forcing can't distinguish copy from generation),
  the blind trainer (F19: loaded is not delivered), the impossible ruler
  (F20: an N-exact metric is p^N — compute the floor before trusting zeros).
- **`docs/chronicle/`** — the engineer's log: the story of each failure and
  build, written the day it happened, cross-referenced to commits.
- **`docs/PLAIN_WORDS.md`** — plain-language definitions of every term.

## Laws binding this repo

1. **UV always** — `uv sync` / `uv add`; never raw pip or `python -m venv`.
   The committed `uv.lock` is the reproducibility contract.
2. **Teach-before-do** — every non-trivial action is explained before execution.
3. **ast-grep discipline** — structural pre/post-checks around every code edit
   (binary `ast-grep`, never `sg`). Diff-based edits only; no whole-file
   rewrites to change a few lines.
4. **results.json is the sole numeric source** — every table/figure regenerates
   from it; every experiment number traces to a git commit hash.
5. **One training run < 24 h; assemble/fine-tune only** (the liquid cell is the
   allowed ~1–5M fresh component). Training data = mined git history of real
   repos — never story/synthetic datasets (LNCM DATA LAW).
6. **MLflow tracks every run** — sqlite backend (`sqlite:///runs/mlflow.db`;
   the file store is broken on MLflow ≥ 3.18). Every gate run logs: git commit,
   full params (writer id, dtype, K, NFE, codec, seed, lr, frozen/trainable
   split), per-step metrics, gate verdict, decode traces + event ledgers as
   artifacts. `results/*.json` stays the committed numeric source of truth;
   MLflow is the experiment plane. Writer runs bf16 — never quantized in
   training or benchmarking (precision law, ARCHITECTURE_SURGERY.md §5).

## Quickstart

```bash
uv sync                      # recreate the exact locked environment
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## Repository layout

```
docs/
├── gates/GATES.md            binding gate ladder G0–G5 (+G1v/G1h/G2r) — pass/fail, budgets
├── design/GYM_DESIGN.md      RL gym + PR-episode data-miner design (v0.3)
├── design/HARNESS_CONTROL_PLANE.md   taskset/harness/runtime/gateway/trainer split,
│                             verifier integrity, reward robustness (v1, 3060-scaled)
├── design/ARCHITECTURE_SURGERY.md      writer+nib two-part architecture: cut AR head,
│                             weld NCM head (cross-attention graft), CfC ink flow
├── design/AST_REPRESENTATION.md      AST tokens/relations/tree-edits analysis
└── study/dlm_course/
    ├── notes/                distilled study notes (3 files, course complete)
    ├── transcripts/          cleaned course transcripts (18 lectures)
    └── raw/                  original VTT subtitles (pinned source)
src/                          campaign code (G0 experiments: codec roundtrip,
                              protocol probes; later: miner, gym, training)
scripts/                      operational tooling (transcript cleaner, …)
data/                         datasets                          (gitignored)
results/                      results.json + eval artifacts      (json committed)
reference/ncm/                vendored HazyResearch NCM repo     (gitignored)
logs/, runs/                  run logs                           (gitignored)
```

## Gate ladder (summary — full binding spec: docs/gates/GATES.md)

G0 assembly/reproduction (done, threshold ruling pending) → G1a codec-on-code →
G1v verifier integrity + G1h harness determinism (2026-11-26) → G1b
edit-proposal fine-tune (+ G-MUON optimizer A/B) → G2 execution-feedback
kill-switch + G2r reward robustness → G3 liquid concept-state (4 pre-registered
arms) → G4 pre-commitment loop → G5 context-graded end-to-end, 5 seeds,
held-out repos.
