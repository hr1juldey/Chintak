# codec_v1 — FROZEN (2026-11-28, per freeze-table + D9 PASS)

- File: `models/codec_v1.pt` (weights, fp32, ~242 MB — never committed to git)
- sha256 (first 16): `20c7bdb684b09c56`
- Provenance: copy of `runs/codec/best.pt` = leg-2 best checkpoint
  (window-exact 0.9055, token-exact 0.9975, cond_ast_parse 0.92;
  MLflow 5020 run 134b5e128deb4a44b48e69beb8fa37cb's training run family).
- Retention gate (docs/gates/RETENTION_GATE.md, D9): strict 85%, keep 100%
  on the gold-verified subset — PASSED, hence frozen.
- LAW: this file is never fine-tuned, warm-started, or modified from now on.
  Every nib training/eval/bench script loads THIS path. If a Phase 2' lever
  (revival/corpus v2) is ever exercised, the result becomes codec_v2 with its
  own FREEZE.md and its own re-run retention gate — v1 stays untouched.
