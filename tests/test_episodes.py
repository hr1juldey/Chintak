from src.episodes import Episode, Hunk, Round, save_episodes, load_episodes


def _ep():
    return Episode(
        repo="flask", pr_number=1, sha_base="a" * 40, sha_merge="b" * 40,
        merged_at="2020-05-01T00:00:00Z", task_text="fix redirect loop",
        rules=["setup.cfg:[flake8]"],
        context=[{"path": "flask/app.py", "snippet": "def redirect"}],
        hunks=[Hunk(path="flask/app.py", old_start=10,
                    old_lines=["x = 1"], new_lines=["y = 2"])],
        rounds=[Round(sha="c" * 40, message="handle None",
                      review_comments=["edge case"])],
        gold_diff="--- a\n+++ b\n", f2p_files=["tests/test_redirect.py"],
        p2p_files=["tests/test_basic.py"], fate="survived")


def test_roundtrip(tmp_path):
    p = tmp_path / "eps.jsonl"
    save_episodes([_ep()], p)
    out = load_episodes(p)
    assert out[0].pr_number == 1
    assert out[0].hunks[0].new_lines == ["y = 2"]
    assert out[0].hunks[0].old_text == "x = 1"
    assert out[0].rounds[0].review_comments == ["edge case"]
    assert out[0].f2p_files[0].startswith("tests/")


def test_parse_hunks_keeps_hunks_at_file_boundaries():
    """Regression 2026-11-27: a pending hunk was DROPPED at every `diff --git`
    boundary — found via the harness self-test oracle arm. Multi-file,
    multi-hunk-per-file diff must yield ALL 4 hunks."""
    import sys
    sys.path.insert(0, ".")
    from src.miner import parse_hunks
    diff = (
        "diff --git a/CHANGES b/CHANGES\n"
        "@@ -164,6 +164,8 @@ Unreleased\n"
        " ctx\n"
        "-old\n"
        "+new1\n"
        "+new2\n"
        "diff --git a/src/click/termui.py b/src/click/termui.py\n"
        "@@ -172,21 +172,29 @@ def confirm(\n"
        " ctx1\n"
        "-old1\n"
        "+new1\n"
        "@@ -199,7 +207,7 @@ def confirm(\n"
        " ctx2\n"
        "-elif value == \"\":\n"
        "+elif default is not None and value == \"\":\n"
        "diff --git a/tests/test_utils.py b/tests/test_utils.py\n"
        "@@ -131,6 +131,14 @@ def test_prompts(runner):\n"
        " tctx\n"
        "+def test_new():\n"
        "+    assert 1\n"
    )
    hunks = parse_hunks(diff)
    got = [(h.path, h.old_start) for h in hunks]
    assert got == [("CHANGES", 164), ("src/click/termui.py", 172),
                   ("src/click/termui.py", 199), ("tests/test_utils.py", 131)], got
