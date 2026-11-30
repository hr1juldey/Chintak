"""split_gold_diff contracts: a gold diff must decompose into per-hunk
blocks that git-apply cleanly both whole and in subsets — the minimized
diff is the subset concatenation, so the parser is the correctness core."""
from __future__ import annotations

from scripts.minimize_patches import split_gold_diff

DIFF = """diff --git a/pkg/a.py b/pkg/a.py
index 1111111..2222222 100644
--- a/pkg/a.py
+++ b/pkg/a.py
@@ -10,4 +10,5 @@
 context
-old line
+new line
 context
@@ -40,3 +40,4 @@
 ctx2
-old2
+new2
+added
 ctx2
diff --git a/pkg/b.py b/pkg/b.py
index 3333333..4444444 100644
--- a/pkg/b.py
+++ b/pkg/b.py
@@ -1,3 +1,3 @@
 bctx
-bold
+bnew
 bctx
"""


def test_split_counts_and_ids():
    blocks = split_gold_diff(DIFF)
    assert [hid for hid, _ in blocks] == [
        "pkg/a.py#1", "pkg/a.py#2", "pkg/b.py#1"]
    for _, text in blocks:
        assert text.startswith("diff --git ")


def test_subset_reassembly_is_valid_patch():
    blocks = split_gold_diff(DIFF)
    # keep only the SECOND hunk of a.py and the b.py hunk
    subset = "".join(text for hid, text in blocks
                     if hid in {"pkg/a.py#2", "pkg/b.py#1"})
    assert subset.count("diff --git ") == 2
    assert "@@ -40,3 +40,4 @@" in subset
    assert "@@ -1,3 +1,3 @@" in subset
    assert "@@ -10,4 +10,5 @@" not in subset
    # each file block carries its own header lines
    assert subset.count("+++ b/pkg/a.py") == 1
    assert subset.count("+++ b/pkg/b.py") == 1


def test_reassembly_roundtrip():
    """Concatenating ALL blocks is a valid patch (headers repeat per hunk —
    git apply treats each diff section independently) and re-parsing it
    yields exactly the same blocks: the minimized diff stays parseable."""
    blocks = split_gold_diff(DIFF)
    joined = "".join(text for _, text in blocks)
    assert split_gold_diff(joined) == blocks


def test_header_only_diff_is_empty():
    assert split_gold_diff("diff --git a/x b/x\nindex 1..2 100644\n") == []
