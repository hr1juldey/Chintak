"""TDD for the continuous pipeline pieces (user law 2026-11-29: tests before
code, so no junk accumulates; the miner and the train-eval loop must be
guarded like everything else)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def test_resolve_repos_all():
    from scripts.mine_nib_episodes import resolve_repos
    from src.mine_nib import REPOS
    assert resolve_repos("all") == REPOS


def test_resolve_repos_short_name():
    from scripts.mine_nib_episodes import resolve_repos
    r = resolve_repos("rich")
    assert r == ["Textualize/rich"]


def test_resolve_repos_full_slug_extends_static_list():
    """The 200k-episode path: full owner/name slugs must pass through the
    static REPOS filter into the mining queue."""
    from scripts.mine_nib_episodes import resolve_repos
    r = resolve_repos("rich,someorg/somenewrepo")
    assert "Textualize/rich" in r
    assert "someorg/somenewrepo" in r
    assert len(r) == 2


def test_pick_new_dedupes():
    """Discovery must skip: already-pooled slugs, static-REPOS collisions
    (by short name), and within-batch short-name duplicates — where the
    HIGHER-starred repo wins the short name."""
    from scripts.discover_repos import pick_new
    found = [(100, "a/new1"), (200, "b/new2"), (150, "Textualize/rich"),
             (300, "c/new1")]
    have = {"b/new2"}
    known = {"rich"}
    out = pick_new(found, have, known)
    assert out == ["c/new1"]      # 300 stars beats 100 for short name new1


def test_leg_sizing_epochs_formula():
    """Leg length is sized BY the data (the leg3 lesson: 30 epochs on 2k
    episodes overfit by epoch 10). 12 epochs at bs=4 accum=2."""
    from scripts.continuous_pipeline import leg_updates
    assert leg_updates(2178, epochs=12, bs=4, accum=2) == 3267
    assert leg_updates(10000, epochs=12, bs=4, accum=2) == 15000


def test_state_roundtrip(tmp_path):
    from scripts.continuous_pipeline import PipelineState
    st = PipelineState(tmp_path / "state.json")
    st.data["episodes_trained"] = 2178
    st.data["best_val_top1"] = 0.474
    st.save()
    st2 = PipelineState(tmp_path / "state.json")
    assert st2.data["episodes_trained"] == 2178
    assert st2.data["best_val_top1"] == 0.474


def test_goal_check():
    from scripts.continuous_pipeline import PipelineState
    st = PipelineState(Path("/tmp/_no_state_test.json"))
    st.data["best_val_top1"] = 0.474
    assert not st.goal_reached(goal=0.90)
    st.data["best_val_top1"] = 0.91
    assert st.goal_reached(goal=0.90)


def test_leg_tag_namespace():
    """Regression (2026-11-30 stall): preflight and launch must use the SAME
    tag format. The 08:26 backoff loop happened because preflight asked for
    'leg1' (stale 475-entry cache) while the launch tag was 'pl001' — the
    cache namespace drifted between two inline f-strings."""
    from scripts.continuous_pipeline import leg_tag
    assert leg_tag(0) == "pl001"
    assert leg_tag(3) == "pl004"
    assert leg_tag(10) == "pl011"


# ---- power-cut resume law (2026-11-30: two cuts, one day, both restarted
# the trainer from step 0 because run_leg never passed --resume) ----

def _write_state(root, tag=None, step=1250):
    """Minimal trainer state file at the CONTRACT path: <root>/runs/nib/state.pt."""
    import torch
    d = {"model": {}, "opt": {}, "step": step, "best": {"val_top1": 0.45, "step": step}}
    if tag is not None:
        d["tag"] = tag
    nib = Path(root) / "runs" / "nib"
    nib.mkdir(parents=True, exist_ok=True)
    torch.save(d, nib / "state.pt")


def test_resume_args_matching_tag(tmp_path):
    from scripts.continuous_pipeline import resume_args
    _write_state(tmp_path, tag="pl001")
    args = resume_args("pl001", root=tmp_path)
    assert args == ["--resume", str(tmp_path / "runs" / "nib" / "state.pt")]


def test_resume_args_tag_mismatch_is_refused(tmp_path):
    """pl001's checkpoint must NEVER leak into pl002's fresh leg."""
    from scripts.continuous_pipeline import resume_args
    _write_state(tmp_path, tag="pl001")
    assert resume_args("pl002", root=tmp_path) == []


def test_resume_args_absent_state(tmp_path):
    from scripts.continuous_pipeline import resume_args
    assert resume_args("pl001", root=tmp_path) == []


def test_resume_args_corrupt_state_is_survivable(tmp_path):
    """A power-cut mid-save can leave a half-written state.pt — the
    supervisor must degrade to a fresh leg, not die at import."""
    from scripts.continuous_pipeline import resume_args
    _write_state(tmp_path, tag="pl001")
    (tmp_path / "runs" / "nib" / "state.pt").write_bytes(b"\x00garbage")
    assert resume_args("pl001", root=tmp_path) == []


def test_archive_state_rotates_completed_leg(tmp_path):
    """After a leg's verdict is read, its state.pt must be rotated away so
    the NEXT tag starts fresh (legacy no-tag files stop matching)."""
    from scripts.continuous_pipeline import archive_state
    _write_state(tmp_path, tag="pl001")
    archive_state("pl001", root=tmp_path)
    assert not (tmp_path / "runs" / "nib" / "state.pt").exists()
    assert (tmp_path / "runs" / "nib" / "state_pl001.pt").exists()
    archive_state("pl001", root=tmp_path)  # idempotent


def test_run_leg_cmd_carries_resume(tmp_path, monkeypatch):
    """The launch command itself must include --resume when state matches —
    the exact line the two power cuts proved was missing."""
    from scripts import continuous_pipeline as cp
    runs = {}

    def fake_run_verdict(tag):
        return None

    monkeypatch.setattr(cp, "n_episodes", lambda: 17_309)
    monkeypatch.setattr(cp, "read_verdict", fake_run_verdict)
    monkeypatch.setattr(cp, "ROOT", tmp_path)
    _write_state(tmp_path, tag="pl001")

    captured = {}

    class FakePopen:
        def __init__(self, cmd, **kw):
            captured["cmd"] = cmd
        def wait(self):
            return 0

    monkeypatch.setattr(cp.subprocess, "Popen", FakePopen)
    (tmp_path / "runs" / "nib" / "pl001.log").write_text("")
    cp.run_leg("pl001", 100)
    assert "--resume" in captured["cmd"]
    assert str(tmp_path / "runs" / "nib" / "state.pt") in captured["cmd"]
    # a crashed leg (verdict None) KEEPS its checkpoint for the retry;
    # only a completed leg rotates it away
    assert (tmp_path / "runs" / "nib" / "state.pt").exists()


# ---- phantom-completion law (2026-11-30: a killed trainer's MLflow run is
# still stamped RUNNING; the supervisor recorded it as a COMPLETED leg,
# advanced the tag, and deadlocked the data gate — and this same bug
# defeats the resume law after every power cut) ----

class _FakeRun:
    def __init__(self, status):
        import types
        self.info = types.SimpleNamespace(status=status,
                                          run_name="g1c-nib-1130-9999")
        self.data = types.SimpleNamespace(
            tags={"mlflow.runName": "g1c-nib-1130-9999"},
            params={"tag": "pl001"}, metrics={"best_val_top1": 0.45})


class _FakeClient:
    def __init__(self, uri):
        pass
    def search_runs(self, *a, **kw):
        return [_FakeRun(_FakeClient.status)]


def _patch_client(monkeypatch, status):
    import mlflow
    _FakeClient.status = status
    monkeypatch.setattr(mlflow, "MlflowClient", _FakeClient)


def test_running_verdict_is_not_a_leg(monkeypatch):
    """A RUNNING-stamped run is a DEAD leg (power cut / kill), not a
    completed one — read_verdict must refuse it so the tag stays put and
    the checkpoint stays resumable."""
    from scripts.continuous_pipeline import read_verdict
    _patch_client(monkeypatch, "RUNNING")
    assert read_verdict("pl001") is None


def test_killed_verdict_is_not_a_leg(monkeypatch):
    from scripts.continuous_pipeline import read_verdict
    _patch_client(monkeypatch, "KILLED")
    assert read_verdict("pl001") is None


def test_finished_verdict_counts(monkeypatch):
    from scripts.continuous_pipeline import read_verdict
    _patch_client(monkeypatch, "FINISHED")
    v = read_verdict("pl001")
    assert v is not None and v["best_val_top1"] == 0.45
