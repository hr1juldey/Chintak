# Chintak — "the thinker"

Implementation home of the **LNCM campaign** (Liquid Next-Concept Modeling:
a CfC liquid cell carrying a constant-size concept state across NCM levels /
denoising steps / loop passes, Δt-gated by the refinement schedule).

- Research + gate plan (read-only): `~/Downloads/Ideapot/ncm-liquid-loop/campaign_plan.md`
- Campaign budget: through 2026-11-30. Gates G0–G5, deterministic pass/fail.
- Hardware: RTX 3060 12 GB (Ampere SM86 — no NVFP4/FP8; NF4 via QLoRA only).

## Laws binding this repo

1. **UV always** — `uv sync` / `uv add`; never raw pip or `python -m venv`.
   The committed `uv.lock` is the reproducibility contract.
2. **Teach-before-do** — every non-trivial action is explained before execution.
3. **ast-grep discipline** — structural pre/post-checks around every code edit
   (binary `ast-grep`, never `sg`). Diff-based edits only; no whole-file
   rewrites to change a few lines.
4. **results.json is the sole numeric source** — every table/figure regenerates
   from it; every experiment number traces to a git commit hash.
5. **One training run < 24 h; assemble/fine-tune only** (no ab-initio
   pretraining of models; the liquid cell itself is the allowed ~1–5M
   fresh component).

## Quickstart

```bash
uv sync                      # recreate the exact locked environment
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## Layout

```
pyproject.toml   deps + pytorch-cu132 index        (committed)
uv.lock          exact pins + hashes               (committed)
.python-version  3.12                              (committed)
.venv/           environment                       (gitignored)
reference/ncm/   vendored HazyResearch NLM repo    (gitignored)
src/             campaign code                     (created at G0)
results/         results.json + eval artifacts     (json committed)
logs/            run logs                          (gitignored)
```

## Gate ladder (summary — full spec in the campaign plan)

G0 assembly/reproduction → G1 fine-tune & domain (+ G-MUON optimizer A/B) →
G2 liquid-state gate (4 pre-registered arms) → G3 looping gate →
G4 diffusion arm (GO/NO-GO) → G5 end-to-end 5-seed signal by Nov 30.
