"""Tolerant edit (scripts/gym_agent.resolve_old): an approximate oldText snaps to the file's real text."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.gym_agent import resolve_old  # noqa: E402

FILE = (
    "def mark_safe(s):\n"
    "    if hasattr(s, '__html__'):\n"
    "        return s\n"
    "    return SafeString(s)\n"
    "\n"
    "def keep_lazy(*args):\n"
    "    return lambda func: func\n"
)


def test_exact_text_is_returned_unchanged():
    assert resolve_old(FILE, "    return SafeString(s)\n") == "    return SafeString(s)\n"


def test_indentation_and_trailing_spaces_do_not_matter():
    got = resolve_old(FILE, "def mark_safe(s):\n  if hasattr(s, '__html__'):\n      return s  \n")
    assert got == "def mark_safe(s):\n    if hasattr(s, '__html__'):\n        return s\n"


def test_empty_end_lines_are_trimmed():
    got = resolve_old(FILE, "\n\ndef keep_lazy(*args):\n    return lambda func: func\n\n\n")
    assert got == "def keep_lazy(*args):\n    return lambda func: func\n"


def test_ambiguous_block_is_refused():
    twice = "    if a:\n        return s\n    \n\nx\n    if a:\n        return s\n    \n"
    assert resolve_old(twice, "if a:\n    return s\n") is None   # same lines elsewhere, different indentation
    assert resolve_old(FILE, "def nothing_here():\n    pass\n") is None
    assert resolve_old(FILE, "") is None


def test_edit_with_empty_oldtext_fails_and_leaves_the_file_alone(tmp_path):
    """A head that emits no old text must get a clear refusal, never an insert (an empty file would accept it)."""
    from scripts.gym_agent import Workspace

    (tmp_path / "mod.py").write_text("def f():\n    return 1\n")
    ws = Workspace(tmp_path, tmp_path / "venv")
    r = ws.edit({"path": "mod.py", "edits": [], "oldText": "", "newText": "junk\n"})
    assert "edit 0 failed" in r and "empty" in r
    assert (tmp_path / "mod.py").read_text() == "def f():\n    return 1\n"
    (tmp_path / "empty.py").write_text("")
    r = ws.edit({"path": "empty.py", "edits": [], "oldText": "", "newText": "junk\n"})
    assert "edit 0 failed" in r
    assert (tmp_path / "empty.py").read_text() == ""
