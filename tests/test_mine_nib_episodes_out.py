"""--out routing contracts: a parallel mining wave must NEVER append to
the live corpus the trainer's task cache was built from (F19 loaded !=
delivered guard refuses the post-power-cut resume), and it must dedupe
against the live corpus so nothing is mined twice."""
import json

from scripts.mine_nib_episodes import resolve_out_path, seen_keys


def test_resolve_out_default_is_live_corpus():
    p = resolve_out_path(None)
    assert p.name == "episodes.jsonl"


def test_resolve_out_custom_relative_becomes_absolute():
    p = resolve_out_path("data/nib_sft/episodes_pl002.jsonl")
    assert p.is_absolute() and p.name == "episodes_pl002.jsonl"


def test_seen_keys_unions_live_corpus_when_out_differs(tmp_path):
    live = tmp_path / "episodes.jsonl"
    out = tmp_path / "new.jsonl"
    live.write_text(json.dumps({"repo": "a/b", "pr": 1}) + "\n")
    out.write_text(json.dumps({"repo": "c/d", "pr": 2}) + "\n")
    assert seen_keys(out, live=live) == {("a/b", 1), ("c/d", 2)}


def test_seen_keys_live_only_when_out_is_live(tmp_path):
    live = tmp_path / "episodes.jsonl"
    live.write_text(json.dumps({"repo": "a/b", "pr": 1}) + "\n")
    assert seen_keys(live, live=live) == {("a/b", 1)}


def test_seen_keys_tolerates_truncated_last_line(tmp_path):
    live = tmp_path / "episodes.jsonl"
    out = tmp_path / "new.jsonl"
    live.write_text("")
    out.write_text(json.dumps({"repo": "c/d", "pr": 2}) + "\n{truncat")
    assert seen_keys(out, live=live) == {("c/d", 2)}
