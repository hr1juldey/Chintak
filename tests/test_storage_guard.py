"""F21 storage law — every rule as an executable contract.

The law (user, 2026-11-30, after the 454 GB disk disaster):
  - clones are transient scaffolding, never durable data
  - disk floor checked before EVERY clone (checked, not assumed)
  - one repo at a time, partial clone (--filter=blob:none)
  - per-repo size cap (no monsters)
  - clone -> extract -> ALWAYS delete (finally), except gym referees
  - mine only when starved (bank < 2x trained)
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src import storage_guard as sg


# ---- law 1: disk floor blocks the clone BEFORE anything is fetched ----

def test_floor_blocks_clone_below_minimum(tmp_path, monkeypatch):
    monkeypatch.setattr(sg, "disk_free_gb", lambda path="/": 42.0)
    cloned = []

    def fake_clone(slug, dest):
        cloned.append(slug)
        return Path(dest)

    with pytest.raises(sg.DiskFloorError):
        with sg.transient_clone("owner/tool", tmp_path / "tool",
                                run_clone=fake_clone):
            pass
    assert cloned == []  # the floor fired BEFORE any clone work


def test_floor_passes_above_minimum(tmp_path, monkeypatch):
    monkeypatch.setattr(sg, "disk_free_gb", lambda path="/": 300.0)

    def fake_clone(slug, dest):
        Path(dest).mkdir()
        return Path(dest)

    with sg.transient_clone("owner/tool", tmp_path / "tool",
                            run_clone=fake_clone):
        pass  # no exception


# ---- law 2: partial clone command (blobless) ----

def test_partial_clone_command_has_filter(monkeypatch):
    captured = {}

    def fake_run(cmd, **kw):
        captured["cmd"] = cmd

    monkeypatch.setattr(sg.subprocess, "run", fake_run)
    sg.clone_partial("owner/tool", Path("/tmp/never-used"))
    assert "--filter=blob:none" in captured["cmd"]
    assert captured["cmd"][0] == "git"


# ---- law 4: size cap aborts and deletes ----

def test_cap_aborts_and_deletes(tmp_path, monkeypatch):
    monkeypatch.setattr(sg, "disk_free_gb", lambda path="/": 500.0)
    monkeypatch.setattr(sg, "du_gb", lambda p: 2.0)  # over the 1.5 GB cap

    def fake_clone(slug, dest):
        Path(dest).mkdir()
        (Path(dest) / "blob.bin").write_bytes(b"x" * 100)
        return Path(dest)

    with pytest.raises(sg.RepoTooBigError):
        with sg.transient_clone("owner/monster", tmp_path / "monster",
                                run_clone=fake_clone):
            pass
    assert not (tmp_path / "monster").exists()  # aborted clone deleted


# ---- law 3: transience — deleted in finally, success or failure ----

def test_transient_deleted_after_success(tmp_path, monkeypatch):
    monkeypatch.setattr(sg, "disk_free_gb", lambda path="/": 500.0)
    monkeypatch.setattr(sg, "du_gb", lambda p: 0.1)

    def fake_clone(slug, dest):
        Path(dest).mkdir()
        return Path(dest)

    with sg.transient_clone("owner/tool", tmp_path / "tool",
                            run_clone=fake_clone):
        assert (tmp_path / "tool").exists()  # usable during mining
    assert not (tmp_path / "tool").exists()  # gone after


def test_transient_deleted_even_on_error(tmp_path, monkeypatch):
    monkeypatch.setattr(sg, "disk_free_gb", lambda path="/": 500.0)
    monkeypatch.setattr(sg, "du_gb", lambda p: 0.1)

    def fake_clone(slug, dest):
        Path(dest).mkdir()
        return Path(dest)

    with pytest.raises(RuntimeError, match="mining exploded"):
        with sg.transient_clone("owner/tool", tmp_path / "tool",
                                run_clone=fake_clone):
            raise RuntimeError("mining exploded")
    assert not (tmp_path / "tool").exists()  # finally-law held


# ---- law 3 exception: gym referees survive ----

def test_keep_set_survives(tmp_path, monkeypatch):
    monkeypatch.setattr(sg, "disk_free_gb", lambda path="/": 500.0)
    monkeypatch.setattr(sg, "du_gb", lambda p: 0.1)

    def fake_clone(slug, dest):
        Path(dest).mkdir()
        return Path(dest)

    with sg.transient_clone("pytest-dev/pytest", tmp_path / "pytest",
                            run_clone=fake_clone, keep={"pytest"}):
        pass
    assert (tmp_path / "pytest").exists()  # referee kept


def test_legacy_hoard_consumed_then_deleted(tmp_path, monkeypatch):
    """A pre-existing non-referee clone is mined once, then deleted."""
    monkeypatch.setattr(sg, "disk_free_gb", lambda path="/": 500.0)
    monkeypatch.setattr(sg, "du_gb", lambda p: 0.1)
    cloned = []

    def fake_clone(slug, dest):
        cloned.append(slug)  # must NOT be called: dest already exists
        return Path(dest)

    legacy = tmp_path / "oldhoard"
    legacy.mkdir()
    (legacy / "junk.bin").write_bytes(b"x" * 50)

    with sg.transient_clone("someone/oldhoard", legacy, run_clone=fake_clone):
        pass
    assert cloned == []          # no re-clone of existing material
    assert not legacy.exists()   # the hoard got cleaned by the same law


# ---- law 5: starve gate ----

def test_starved_gate_math():
    assert sg.starved(bank=99, trained=50) is True    # below 2x
    assert sg.starved(bank=100, trained=50) is False  # at 2x: fed
    assert sg.starved(bank=0, trained=0) is True      # cold start allowed


def test_gate_miner_blocks_when_fed():
    ok, why = sg.gate_miner(bank=17_309, trained=2_178, force=False)
    assert ok is False and "starved" in why
    ok2, why2 = sg.gate_miner(bank=17_309, trained=0, force=True)
    assert ok2 is True  # explicit human force overrides the gate
