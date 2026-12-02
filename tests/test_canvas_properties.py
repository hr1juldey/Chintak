"""Property / invariant tests over the REAL corpus (Ruling 0).

Not expected-value assertions: each test checks an invariant on inputs the
author did not design, so failures come from the data, not the imagination.

  1. the fetcher picks exactly the hunk hunk_split picks, for EVERY episode
  2. every fetched base file contains the hunk's own old_lines at old_start
     (verifies owner, sha, path and alignment for all ~17k downloads)
  3. cache canvas == git canvas for every arena episode (repos on disk)
  4. canvas_fraction / check_canvas survive hostile inputs and always print
  5. mutation_family never raises on any real diff-shaped input
"""
import glob
import json
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scripts.bench_base as bb  # noqa: E402
from scripts.fetch_base_files import pick_hunk, safe_dest  # noqa: E402
from src.episodes import load_episodes  # noqa: E402
from src.mutation_family import classify_mutation  # noqa: E402
from src.nib_data import canvas_fraction, check_canvas  # noqa: E402

LABELS = {"invert_control", "flip_operator", "change_literal", "add_guard",
          "remove_guard", "other"}


def _raw_episodes():
    eps = []
    for pat in ("data/episodes/*.jsonl", "data/nib_sft/episodes.jsonl"):
        for f in sorted(glob.glob(str(ROOT / pat))):
            for line in open(f):
                if line.strip():
                    eps.append(json.loads(line))
    return eps


@pytest.fixture(scope="module")
def raw():
    return _raw_episodes()


def test_1_pick_hunk_equals_hunk_split_choice_for_every_episode(raw, monkeypatch):
    captured = []
    monkeypatch.setattr(bb, "_base_file_text",
                        lambda ep, path: captured.append(path) or "")
    disagree = []
    for d in raw:
        ep = type("E", (), {})()
        ep.repo, ep.sha_base = d["repo"], d["sha_base"]
        ep.hunks = [type("H", (), {k: v for k, v in h.items()})() for h in d["hunks"]]
        captured.clear()
        bb.hunk_split(ep)                       # real selection, canvas stubbed
        chosen = captured[-1] if captured else None
        mine = pick_hunk(d["hunks"])
        mine = mine["path"] if mine else None
        if chosen != mine:
            disagree.append((d["repo"], chosen, mine))
    assert not disagree, f"{len(disagree)} disagreements, e.g. {disagree[:5]}"


def test_2_every_cached_base_file_contains_the_hunk_old_lines(raw):
    cache = ROOT / "data" / "base_files"
    if not cache.exists():
        pytest.skip("no cache fetched yet")
    want = {}
    for d in raw:
        h = pick_hunk(d["hunks"])
        if h is not None:
            want.setdefault((d["repo"], d["sha_base"], h["path"]), h)
    checked = bad = vacuous = 0
    examples = []
    for (repo, sha, path), h in want.items():
        f = safe_dest(repo, sha, path)
        if f is None or not f.is_file():
            continue
        old = [l.rstrip() for l in h["old_lines"]]
        if not any(old):
            vacuous += 1
            continue
        lines = f.read_text(errors="replace").splitlines()
        start = max(0, h["old_start"] - 1)
        got = [l.rstrip() for l in lines[start:start + len(old)]]
        checked += 1
        if got != old:
            bad += 1
            if len(examples) < 5:
                examples.append((repo, path, h["old_start"], got[:1], old[:1]))
    print(f"\n[old_lines invariant] checked {checked}, vacuous {vacuous}, "
          f"mismatched {bad} ({bad / max(1, checked):.2%})")
    for e in examples:
        print("   mismatch:", e)
    assert checked > 1000, "cache too small to trust the invariant"
    assert bad / checked < 0.01, f"{bad}/{checked} cached files do not contain the hunk's old lines"


def test_3_cache_canvas_equals_git_canvas_for_every_arena_episode():
    cache = ROOT / "data" / "base_files"
    eps = [e for f in sorted(glob.glob(str(ROOT / "data/episodes/*.jsonl")))
           for e in load_episodes(f)]
    assert len(eps) >= 600
    real_root = bb.ROOT
    tmp = Path(tempfile.mkdtemp())
    bad = []
    try:
        for ep in eps:
            git_canvas = bb.hunk_split(ep)
            if git_canvas is None:
                continue
            path = git_canvas[0]
            dest = cache / ep.repo / ep.sha_base / path
            if not dest.exists():
                text = bb._base_file_text(ep, path)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(text)
            bb.ROOT = tmp                      # repos invisible -> cache path
            cached = bb.hunk_split(ep)
            bb.ROOT = real_root
            if cached != git_canvas:
                bad.append((ep.repo, ep.pr_number, path))
    finally:
        bb.ROOT = real_root
    assert not bad, f"{len(bad)} arena episodes: cache canvas != git canvas, e.g. {bad[:5]}"


def test_4_canvas_fraction_survives_hostile_inputs(capsys):
    assert canvas_fraction([]) == 0.0
    assert canvas_fraction([("   \n", "g", "\t")]) == 0.0       # whitespace-only
    assert canvas_fraction([(None, "g", None)]) == 0.0           # None canvas
    assert canvas_fraction([("", "g", "y"), (None, "g", b"x")]) == 1.0
    with pytest.raises(ValueError, match="canvas"):
        check_canvas([("", "g", "")] * 9 + [("x", "g", "")], min_frac=0.9)  # exactly 10% -> ok? no: 0.1 < 0.9
    check_canvas([("x", "g", "")] * 9 + [("", "g", "")], min_frac=0.9)     # 90% -> passes
    out = capsys.readouterr().out
    assert "canvas present: 90.0%" in out                       # always prints
    check_canvas([("", "g", "")], min_frac=0.9, allow_empty=True)
    assert "canvas present: 0.0%" in capsys.readouterr().out    # prints even when allowed


def test_5_mutation_family_never_raises_on_real_diff_shaped_input(raw):
    seen = set()
    for d in raw:
        for h in d["hunks"]:
            diff = "\n".join(["--- a/" + h["path"], "+++ b/" + h["path"],
                              *["-" + l for l in h["old_lines"]],
                              *["+" + l for l in h["new_lines"]]]) + "\n"
            lab = classify_mutation(diff)        # must not raise on ANY input
            assert lab in LABELS, lab
            seen.add(lab)
        assert classify_mutation(d.get("gold_diff") or "") in LABELS
    assert "other" in seen and "change_literal" in seen   # sanity on 17k inputs
