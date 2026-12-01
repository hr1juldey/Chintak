"""oracle_text contracts: the oracle latent input must always carry the
task text AND the gold patch, truncated exactly like the real path
(build_task_cache feeds (task_text or "")[:1000] to the writer)."""
from scripts.diagnose_oracle import oracle_text


def test_short_gold_passes_through_whole():
    t = oracle_text("fix the parser", "def f(): pass")
    assert "fix the parser" in t and "def f(): pass" in t
    assert len(t) <= 1000


def test_truncates_at_limit():
    t = oracle_text("x" * 200, "y" * 5000, limit=1000)
    assert len(t) == 1000
    assert t.startswith("x" * 200)


def test_empty_gold_still_has_task():
    t = oracle_text("do the thing", "")
    assert "do the thing" in t


def test_empty_task_still_has_gold():
    t = oracle_text("", "the patch")
    assert "the patch" in t
