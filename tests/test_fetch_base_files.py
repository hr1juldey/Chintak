"""The fetcher must pick exactly the file hunk_split picks (else the cached
file is the wrong one), reject path traversal, and parse the miner's
gh_cache owner pattern."""
import types

from scripts.fetch_base_files import owner_map, pick_hunk, safe_dest
from scripts.bench_base import hunk_split


def _h(path, start=1):
    return {"path": path, "old_start": start, "old_lines": [1], "new_lines": ["x = 1"]}


def test_pick_hunk_prefers_single_hunk_non_test_file():
    hunks = [_h("tests/test_a.py"), _h("pkg/a.py"), _h("pkg/b.py"), _h("pkg/b.py")]
    h = pick_hunk(hunks)
    assert h["path"] == "pkg/a.py"          # b.py has two hunks; tests excluded


def test_pick_hunk_falls_back_to_first_non_test():
    hunks = [_h("tests/test_a.py"), _h("pkg/b.py"), _h("pkg/b.py")]
    assert pick_hunk(hunks)["path"] == "pkg/b.py"


def test_pick_hunk_matches_hunk_split_choice(monkeypatch):
    hunks = [_h("tests/t.py"), _h("pkg/a.py"), _h("pkg/b.py"), _h("pkg/b.py")]
    chosen = pick_hunk(hunks)["path"]
    # hunk_split reads attribute-style hunks (the real loader's objects)
    ep = types.SimpleNamespace(repo="r", sha_base="s", old_lines=None,
                               hunks=[types.SimpleNamespace(**h) for h in hunks])
    seen = {}

    def fake_show(cmd, **kw):
        seen["path"] = cmd[-1].split(":", 1)[1]
        return types.SimpleNamespace(stdout=b"line\n")

    monkeypatch.setattr("subprocess.run", fake_show)
    hunk_split(ep)
    assert seen["path"] == chosen


def test_safe_dest_rejects_traversal():
    assert safe_dest("r", "s", "../etc/passwd") is None
    assert safe_dest("r", "s", "/abs") is None
    d = safe_dest("r", "s", "pkg/a.py")
    assert d is not None and d.parts[-3:] == ("r", "s", "pkg", "a.py")[-3:]


def test_owner_map_parses_miner_pattern(tmp_path):
    (tmp_path / "Textualize__rich_prlist_win800_2019.json").write_text("[]")
    (tmp_path / "encode__httpx_prlist_win800_2020.json").write_text("[]")
    (tmp_path / "0voice__interview_internal_reference_prlist_win800_2019.json").write_text("[]")
    m = owner_map(tmp_path)
    assert m == {"rich": {"Textualize"}, "httpx": {"encode"},
                 "interview_internal_reference": {"0voice"}}
