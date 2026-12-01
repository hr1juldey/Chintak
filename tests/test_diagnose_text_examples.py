"""pick_episodes: earliest deaths first, then longest survivors, then
full-survival episodes. Pure dict logic - no GPU."""
from scripts.diagnose_text_examples import pick_episodes


def _led(items):
    return [{"episode": i, "first_error": f, "survival_frac": (f or 99) / 99}
            for i, f in items]


def test_earliest_death_first():
    picks = pick_episodes(_led([(1, 40), (2, 0), (3, 7)]), 2, 0)
    assert [p["episode"] for p in picks] == [2, 3]


def test_longest_survivors_after_deaths():
    picks = pick_episodes(_led([(1, 10), (2, 500), (3, 90)]), 1, 1)
    assert [p["episode"] for p in picks] == [1, 2]


def test_full_survival_episode_used_when_survivors_missing():
    picks = pick_episodes(_led([(1, 5)]), 1, 2)
    assert [p["episode"] for p in picks] == [1]


def test_empty_ledger_gives_empty():
    assert pick_episodes([], 5, 5) == []
