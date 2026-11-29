"""Nib SFT mining structural filter (src/mine_nib.episode_ok).

A candidate is SFT-usable iff: not a banned dev/eval key (leak law), f2p
test nodes exist, a canvas hunk exists, the gold middle parses as Python,
and its GPT-2 length is 24..512 tokens.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.episodes import Episode  # noqa: E402
from src.miner import Hunk  # noqa: E402


def _ep(gold: str, repo="r", pr=1):
    h = Hunk(path="src/mod.py", old_start=1,
             old_lines=["a = 1"], new_lines=gold.splitlines())
    t = Hunk(path="tests/test_x.py", old_start=1,
             old_lines=["def t(): pass"], new_lines=["def t(): assert True"])
    return Episode(repo=repo, pr_number=pr, sha_base="x", sha_merge="y",
                   merged_at="2020-01-01", task_text="fix",
                   hunks=[h, t], f2p_nodes=["tests/test_x.py::t"],
                   f2p_files=["tests/test_x.py"])


_TOK = None


def _tok():
    global _TOK
    if _TOK is None:
        from transformers import GPT2TokenizerFast
        _TOK = GPT2TokenizerFast.from_pretrained("gpt2")
    return _TOK


def test_accepts_good_episode():
    from src.mine_nib import episode_ok
    gold = ("def f(x):\n    \"\"\"Double the value safely.\"\"\"\n"
            "    if x is None:\n        return 0\n    return x * 2\n")
    ok, why = episode_ok(_ep(gold), _tok(), banned=set())
    assert ok, why


def test_rejects_unparsable():
    from src.mine_nib import episode_ok
    ok, why = episode_ok(_ep("def f(:\n"), _tok(), banned=set())
    assert not ok and "parse" in why


def test_rejects_too_short():
    from src.mine_nib import episode_ok
    ok, why = episode_ok(_ep("x = 1\n"), _tok(), banned=set())
    assert not ok and "short" in why


def test_rejects_too_long():
    from src.mine_nib import episode_ok
    ok, why = episode_ok(_ep("v = 1\n" + "w = 2\n" * 200), _tok(),
                         banned=set())
    assert not ok and "long" in why


def test_rejects_banned_key():
    from src.mine_nib import episode_ok
    ok, why = episode_ok(_ep("def f():\n    return 2\n"), _tok(),
                         banned={("r", 1)})
    assert not ok and "banned" in why


def test_rejects_no_f2p():
    from src.mine_nib import episode_ok
    ep = _ep("def f():\n    return 2\n")
    ep.f2p_nodes, ep.f2p_files = [], []
    ok, why = episode_ok(ep, _tok(), banned=set())
    assert not ok and "f2p" in why


def test_pr_list_query_is_windowed():
    """F18-class fix: gh pr list must SEARCH the era window, else the newest
    800 merged PRs (all post-2023 for active repos) leave the window empty."""
    from src.miner import _pr_list_args
    argv = _pr_list_args(400)
    s = " ".join(argv)
    assert "--state" in s and "merged" in s
    assert "--search" in s
    assert "merged:2019-06-01..2023-12-31" in s
    assert "400" in s


def test_pr_list_year_slice_query():
    """Year-sliced search bypasses the ~1000/query cap; each year gets its
    own merged range and cache key."""
    from src.miner import _pr_list_args
    argv = _pr_list_args(1000, year=2021)
    s = " ".join(argv)
    assert "merged:2021-01-01..2021-12-31" in s
    assert "merged:2019-06-01..2023-12-31" not in s
    full = _pr_list_args(1000)
    assert "merged:2019-06-01..2023-12-31" in " ".join(full)
