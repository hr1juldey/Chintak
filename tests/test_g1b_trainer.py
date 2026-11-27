"""Regression tests for g1b_codec_train.py — the resume / stagnation /
checkpoint machinery, exercised in seconds on CPU with a tiny model and a
synthetic corpus. No GPU, no MLflow, no writes to results/ (test runs use a
tmp out-dir; the results/ + gate_run path only fires for the default
runs/codec out-dir).

These exist because the trainer consumes 5+ GPU-hours per real run and a
silent code error is only discovered at the end otherwise (user law:
'no 5-hour training on wrong code').
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
TRAINER = ROOT / "scripts" / "g1b_codec_train.py"
RESULTS = ROOT / "results" / "g1b_codec_train.json"

BASE = ["--model", "tiny", "--bs", "2", "--device", "cpu",
        "--eval-every", "2", "--eval-n", "40"]


def _corpus(path: Path, n: int, seed: int) -> Path:
    rng = np.random.default_rng(seed)
    np.save(path, rng.integers(0, 50257, size=(n, 48)))
    return path


@pytest.fixture
def env(tmp_path):
    train = _corpus(tmp_path / "train.npy", 200, 1)
    ev = _corpus(tmp_path / "ev.npy", 40, 2)
    return tmp_path, train, ev


def _run(extra, timeout=600):
    return subprocess.run([sys.executable, str(TRAINER), *extra],
                          cwd=ROOT, capture_output=True, text=True,
                          timeout=timeout)


def _snapshot_results():
    return RESULTS.read_bytes() if RESULTS.exists() else None


def test_smoke_and_state_schema(env):
    tmp, train, ev = env
    out = tmp / "run1"
    before = _snapshot_results()
    r = _run(["--updates", "4", "--out-dir", str(out),
              "--train-file", str(train), "--eval-file", str(ev),
              "--accum", "2", *BASE])
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    st = torch.load(out / "state.pt", map_location="cpu")
    assert {"model", "opt", "step", "rng_state", "best", "elapsed_s"} <= set(st)
    assert st["step"] == 4
    assert (out / "best.pt").exists()
    assert (out / "final.pt").exists()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["params_m"] < 10  # tiny arm, never confused with the 60M
    # eval records carry the parse denominator
    evals = [json.loads(l)["eval"] for l in
             (out / "train_log.jsonl").read_text().splitlines()
             if '"eval"' in l]
    assert len(evals) == 2
    assert all("n_gold_parse" in e for e in evals)
    # isolation: test run must NOT write or touch the real results file
    after = _snapshot_results()
    if before is None:
        assert after is None, "test run polluted results/g1b_codec_train.json"
    else:
        assert after == before, "test run mutated results/g1b_codec_train.json"


def test_resume_continues_from_saved_step(env):
    tmp, train, ev = env
    out = tmp / "runR"
    r1 = _run(["--updates", "4", "--out-dir", str(out),
               "--train-file", str(train), "--eval-file", str(ev), *BASE])
    assert r1.returncode == 0, r1.stderr[-2000:]
    r2 = _run(["--updates", "6", "--out-dir", str(out),
               "--train-file", str(train), "--eval-file", str(ev),
               "--resume", str(out / "state.pt"), *BASE])
    assert r2.returncode == 0, r2.stdout[-2000:] + r2.stderr[-2000:]
    assert "RESUMED from step 4" in r2.stdout
    st = torch.load(out / "state.pt", map_location="cpu")
    assert st["step"] == 6, f"resume did not advance: step={st['step']}"
    # optimizer state carried over (resumable training, not weights-only)
    assert len(st["opt"]["state"]) > 0
    # log is appended, not truncated: 2 evals from run1 + >=1 from run2
    evals = [l for l in (out / "train_log.jsonl").read_text().splitlines()
             if '"eval"' in l]
    assert len(evals) >= 3


def test_stagnation_detector_fires(env):
    tmp, train, ev = env
    out = tmp / "runS"
    # random data: window_exact stays 0.0 flat -> 3 flat evals -> STAGNATION
    r = _run(["--updates", "8", "--out-dir", str(out),
              "--train-file", str(train), "--eval-file", str(ev), *BASE])
    assert r.returncode == 0, r.stderr[-2000:]
    lines = (out / "train_log.jsonl").read_text().splitlines()
    assert any('"stagnation"' in l for l in lines), \
        f"flat curve did not raise stagnation: {lines}"


def test_loop_pattern_regression_guard():
    """The resume bug class: assigning the loop variable inside a
    `for step in range(...)` does NOT skip iterations. Keep the while-loop."""
    src = TRAINER.read_text()
    assert "while step <= args.updates:" in src
    assert "for step in range(" not in src
    assert 'map_location="cuda"' not in src  # device must be parameterized
    assert "--resume" in src
