"""Patch-minimization core (R2E-Gym style): strip style-only hunks by referee re-run."""
from src.patch_min import minimize, Hunk, MinimizeResult


def _ref(pass_with):
    """Fake referee: passes iff every hunk id in pass_with is applied."""
    def ref(applied: set[str]) -> bool:
        return pass_with <= applied
    return ref


def test_minimize_removes_irrelevant_hunks():
    hunks = [Hunk(id="a", text="def fix(): ..."), Hunk(id="b", text="# style nit"),
             Hunk(id="c", text="x = 1")]
    res = minimize(hunks, _ref({"a", "c"}))
    assert res.kept == ["a", "c"] and res.removed == ["b"]
    assert res.n_referee_calls == 4  # 1 full-gold sanity + 3 removal trials


def test_minimize_keeps_all_when_all_needed():
    hunks = [Hunk(id=f"h{i}", text=f"change{i}") for i in range(4)]
    res = minimize(hunks, _ref({h.id for h in hunks}))
    assert res.kept == [h.id for h in hunks] and res.removed == []


def test_minimize_empty_patch_fails():
    res = minimize([], _ref(set()))
    assert res.status == "empty" and res.kept == []


def test_minimize_base_must_pass():
    # referee fails with no hunks applied -> episode not minimizable
    res = minimize([Hunk(id="a", text="x")], lambda applied: False)
    assert res.status == "broken"
