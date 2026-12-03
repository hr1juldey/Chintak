"""bench_one: candidate lookup from a generations file (functional judge).

The judge must be able to FAIL for the right reasons: a missing candidate
is 'no_candidate', an empty candidate is spliced as '' (the edit deletes
the hunk — a real, testable outcome), a duplicate cond/k is an error.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _lines(tmp_path, rows):
    p = tmp_path / "g.jsonl"
    p.write_text("".join(__import__("json").dumps(r) + "\n" for r in rows))
    return p


def test_pick_gen_found(tmp_path):
    from scripts.bench_one import pick_gen
    p = _lines(tmp_path, [{"repo": "click", "pr": 1, "cond": "greedy", "k": 0, "text": "x = 1\n"}])
    assert pick_gen(p, "click", 1, "greedy", 0) == "x = 1\n"


def test_pick_gen_missing_is_none_not_crash(tmp_path):
    from scripts.bench_one import pick_gen
    p = _lines(tmp_path, [{"repo": "click", "pr": 1, "cond": "greedy", "k": 0, "text": "x"}])
    assert pick_gen(p, "flask", 1, "greedy", 0) is None      # other repo
    assert pick_gen(p, "click", 2, "greedy", 0) is None      # other pr
    assert pick_gen(p, "click", 1, "T0.8", 0) is None        # other cond
    assert pick_gen(p, "click", 1, "greedy", 3) is None      # other k


def test_pick_gen_empty_text_is_a_candidate(tmp_path):
    from scripts.bench_one import pick_gen
    p = _lines(tmp_path, [{"repo": "click", "pr": 1, "cond": "greedy", "k": 0, "text": ""}])
    assert pick_gen(p, "click", 1, "greedy", 0) == ""


def test_pick_gen_duplicate_is_an_error(tmp_path):
    import pytest
    from scripts.bench_one import pick_gen
    p = _lines(tmp_path, [{"repo": "click", "pr": 1, "cond": "greedy", "k": 0, "text": "a"},
                          {"repo": "click", "pr": 1, "cond": "greedy", "k": 0, "text": "b"}])
    with pytest.raises(ValueError, match="duplicate"):
        pick_gen(p, "click", 1, "greedy", 0)


def test_pick_gen_malformed_line_is_ignored(tmp_path):
    from scripts.bench_one import pick_gen
    p = tmp_path / "g.jsonl"
    p.write_text("not json\n" + __import__("json").dumps(
        {"repo": "click", "pr": 1, "cond": "greedy", "k": 0, "text": "ok"}) + "\n")
    assert pick_gen(p, "click", 1, "greedy", 0) == "ok"


def test_parse_ok_on_hostile_inputs(tmp_path):
    from scripts.bench_one import parse_ok
    py = tmp_path / "x.py"
    py.write_text("def f(:\n")
    assert parse_ok(py, "x.py") is False
    py.write_text("def f():\n    return 1\n")
    assert parse_ok(py, "x.py") is True
    py.write_text("")
    assert parse_ok(py, "x.py") is True            # empty file parses
    md = tmp_path / "x.md"
    md.write_text("anything ((( ))")
    assert parse_ok(md, "x.md") is None            # not python: not judged
