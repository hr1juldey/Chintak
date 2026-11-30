"""The supervisor must survive a corrupt pipeline_state.json.

Real failure 2026-11-30: the disk-pressure crunch zeroed pipeline_state.json;
PipelineState.__init__ called json.loads on the empty file and the supervisor
DIED at startup (the load sits outside the retry loop). A state file is
derived state, not truth — corruption must degrade to defaults + a warning.
"""
from __future__ import annotations

import json
from pathlib import Path

from scripts.continuous_pipeline import PipelineState


def test_empty_state_file_tolerated(tmp_path, capsys):
    p = tmp_path / "pipeline_state.json"
    p.write_text("")  # the exact failure mode: zero bytes
    st = PipelineState(p)
    assert st.data["legs"] == 0
    assert st.data["best_val_top1"] == 0.0
    assert "WARNING" in capsys.readouterr().out


def test_garbage_state_file_tolerated(tmp_path, capsys):
    p = tmp_path / "pipeline_state.json"
    p.write_text("{corrupted{{")
    st = PipelineState(p)
    assert st.data["legs"] == 0
    assert "WARNING" in capsys.readouterr().out


def test_valid_state_still_loads(tmp_path):
    p = tmp_path / "pipeline_state.json"
    p.write_text(json.dumps({"legs": 3, "best_val_top1": 0.61}))
    st = PipelineState(p)
    assert st.data["legs"] == 3
    assert st.data["best_val_top1"] == 0.61


def test_missing_state_file_defaults(tmp_path):
    st = PipelineState(tmp_path / "never-written.json")
    assert st.data["legs"] == 0


def test_save_roundtrip_after_recovery(tmp_path):
    p = tmp_path / "pipeline_state.json"
    p.write_text("")  # corrupt on disk
    st = PipelineState(p)          # recovers to defaults
    st.data["legs"] = 1
    st.save()
    st2 = PipelineState(p)         # reloads cleanly
    assert st2.data["legs"] == 1
