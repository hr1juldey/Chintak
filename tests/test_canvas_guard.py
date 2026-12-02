"""Ruling 0 guard: hunk_split must fall back to the fetched base-file cache
when the repo is not on disk, and NibDataset must refuse to train on a
mostly-empty canvas unless explicitly allowed."""
import types

import pytest

import scripts.bench_base as bb
from src.nib_data import canvas_fraction, check_canvas


def _ep(repo="r", sha="abc", path="pkg/a.py", lines=("x = 1",)):
    return types.SimpleNamespace(
        repo=repo, sha_base=sha,
        hunks=[types.SimpleNamespace(path=path, old_start=2, old_lines=list(lines),
                                     new_lines=["x = 2"])])


def test_hunk_split_uses_cache_when_repo_absent(monkeypatch, tmp_path):
    monkeypatch.setattr(bb, "ROOT", tmp_path)
    monkeypatch.setattr(bb, "BASE_FILES", tmp_path / "data" / "base_files")
    ep = _ep()
    f = tmp_path / "data" / "base_files" / "r" / "abc" / "pkg" / "a.py"
    f.parent.mkdir(parents=True)
    f.write_text("import os\nx = 1\ny = 2\n")
    path, prefix, gold, suffix = bb.hunk_split(ep)
    assert (path, prefix, gold, suffix) == ("pkg/a.py", "import os", "x = 2", "y = 2")


def test_hunk_split_without_repo_or_cache_is_empty_canvas(monkeypatch, tmp_path):
    monkeypatch.setattr(bb, "ROOT", tmp_path)
    monkeypatch.setattr(bb, "BASE_FILES", tmp_path / "data" / "base_files")
    path, prefix, gold, suffix = bb.hunk_split(_ep())
    assert prefix == "" and suffix == "" and gold == "x = 2"


def test_canvas_fraction_and_guard():
    # NibDataset.splits are (prefix, gold, suffix) 3-tuples
    splits = [("x", "g", "y"), ("", "g", "y"), ("", "g", "")]
    assert canvas_fraction(splits) == pytest.approx(2 / 3)
    check_canvas(splits, min_frac=0.5)                 # 0.67 >= 0.5: ok
    with pytest.raises(ValueError, match="canvas"):
        check_canvas(splits, min_frac=0.9)
    check_canvas(splits, min_frac=0.9, allow_empty=True)   # explicit override
    assert canvas_fraction([]) == 0.0


def test_legit_empty_canvas_is_not_a_defect(capsys):
    # a new-file PR has no base file by nature: empty canvas is CORRECT
    splits = [("x", "g", "y"), ("", "g", ""), ("", "g", "")]
    legit = [False, True, False]        # 2nd: new file; 3rd: base file MISSING
    assert canvas_fraction(splits, legit) == pytest.approx(2 / 3)
    with pytest.raises(ValueError, match="canvas"):
        check_canvas(splits, min_frac=0.9, legit=legit)
    check_canvas(splits, min_frac=0.6, legit=legit)        # 0.67 >= 0.6
    out = capsys.readouterr().out
    assert "66.7%" in out and "legit" in out and "missing" in out
