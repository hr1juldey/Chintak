"""Mutation-family taxonomy over gold diffs (UltraTerminal-style typed
operators, derived from real PR diffs). Pure string functions; the
sidecar annotator is exercised on a tmp jsonl."""
import json

from src.mutation_family import classify_mutation, families_for_diff


def _diff(*lines):
    return "\n".join(lines) + "\n"


HDR = ("diff --git a/x.py b/x.py", "index 1..2 100644", "--- a/x.py",
       "+++ b/x.py", "@@ -10,4 +10,4 @@")


def test_header_lines_are_ignored():
    assert classify_mutation(_diff(*HDR)) == "other"


def test_flip_operator():
    d = _diff(*HDR, "-    if a == b:", "+    if a != b:")
    assert classify_mutation(d) == "flip_operator"
    assert families_for_diff(d) == ["flip_operator"]


def test_invert_control_not_removal():
    d = _diff(*HDR, "-    if not ok:", "+    if ok:")
    assert classify_mutation(d) == "invert_control"


def test_change_literal():
    d = _diff(*HDR, "-    return x * 2", "+    return x * 3")
    assert classify_mutation(d) == "change_literal"


def test_add_guard_pure_insertion():
    d = _diff(*HDR, "+    if not items:", "+        return []")
    assert classify_mutation(d) == "add_guard"


def test_remove_guard_pure_deletion():
    d = _diff(*HDR, "-    if not items:", "-        return []")
    assert classify_mutation(d) == "remove_guard"


def test_unrelated_lines_are_other():
    d = _diff(*HDR, "-    foo()", "+    bar()")
    assert classify_mutation(d) == "other"


def test_word_flip_and_or():
    d = _diff(*HDR, "-    if a and b:", "+    if a or b:")
    assert classify_mutation(d) == "flip_operator"


def test_empty_diff_is_other():
    assert classify_mutation("") == "other"


def test_multi_label_primary_by_priority():
    d = _diff(*HDR,
              "-    if a == b:", "+    if a != b:",
              "-    return 1", "+    return 2")
    fams = families_for_diff(d)
    assert fams == ["flip_operator", "change_literal"]
    assert classify_mutation(d) == "flip_operator"


def test_annotator_writes_sidecar(tmp_path):
    import subprocess
    src = tmp_path / "episodes.jsonl"
    src.write_text(json.dumps({
        "repo": "o/r", "pr_number": 1, "gold_diff": _diff(*HDR, "-    if a == b:", "+    if a != b:"),
        "f2p_nodes": ["t::a"],
    }) + "\n" + json.dumps({
        "repo": "o/r", "pr_number": 2, "gold_diff": _diff(*HDR, "-    foo()", "+    bar()"),
        "f2p_nodes": ["t::b"],
    }) + "\n")
    out = tmp_path / "families.jsonl"
    subprocess.run(
        ["/home/riju279/.local/bin/uv", "run", "python",
         "scripts/annotate_mutation_family.py", "--episodes", str(src),
         "--out", str(out)],
        check=True, cwd=".", capture_output=True)
    rows = [json.loads(l) for l in out.read_text().splitlines() if l.strip()]
    assert [r["mutation_family"] for r in rows] == ["flip_operator", "other"]
    assert rows[0]["repo"] == "o/r" and rows[0]["pr_number"] == 1
    assert rows[0]["f2p_count"] == 1
