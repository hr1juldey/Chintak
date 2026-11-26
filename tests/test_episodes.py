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
