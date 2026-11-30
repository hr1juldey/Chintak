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
