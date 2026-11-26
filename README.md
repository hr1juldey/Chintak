# Chintak — "the thinker"

Implementation home of the **LNCM campaign** — Liquid Next-Concept Modeling for
**diff-based code editing**: a CfC liquid cell carrying a constant-size concept
state across NCM levels / denoising rounds, Δt-gated by the refinement
schedule, trained on real code evolution (git history of mature pre-LLM repos).

- Campaign research + plan (read-only): `~/Downloads/Ideapot/ncm-liquid-loop/`
- Campaign budget: through **2026-11-30**. Deterministic gates G0–G5.
- Hardware: RTX 3060 12 GB (Ampere SM86 — no NVFP4/FP8; NF4/QLoRA only).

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
