"""Stage S5, `scripts/writer_exp/feed_log.py`: the update line (plan v2: A21 memory, A22 a lying counter;
RL-5 read from the line; the alert lines)."""
from __future__ import annotations

import json
import sys
import tracemalloc
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.writer_exp import feed_log as FL    # noqa: E402


def teach(rec, n, lang, source, form, **kw):
    for _ in range(n):
        rec.lesson(lang, source, form, **kw)


def test_shares_by_hand_over_the_window_and_since_the_start():
    rec = FL.Recorder(window=2000)
    teach(rec, 400, "python", "pages", "F1")
    for _ in range(1000):
        teach(rec, 1, "c", "synthetic", "F3")
        teach(rec, 1, "rust", "real", "F4")
    recent = rec.shares()
    assert recent["n"] == 2000 and len(rec.recent) == 2000                 # the window holds the last 2,000 only
    assert recent["lang"] == {"python": 0.0, "c": 50.0, "rust": 50.0}
    assert recent["source"] == {"pages": 0.0, "synthetic": 50.0, "real": 50.0}
    assert recent["form"] == {"F1": 0.0, "F2": 0.0, "F3": 50.0, "F4": 50.0}
    since = rec.cumulative()
    assert since["n"] == 2400 and since["lang"] == {"python": 16.67, "c": 41.67, "rust": 41.67}
    assert since["source"] == {"pages": 16.67, "synthetic": 41.67, "real": 41.67} and since["form"]["F2"] == 0.0


def test_a_million_lessons_do_not_grow_the_recorder():
    """A21: the window is bounded and the totals have one key a (language, source, form)."""
    rec = FL.Recorder()
    tracemalloc.start()
    for i in range(120_000):
        rec.lesson(("python", "c", "rust")[i % 3], ("pages", "synthetic", "real")[(i // 3) % 3], "F1")
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert rec.taught == 120_000 and len(rec.recent) == 2000 and len(rec.total) <= 36
    assert peak < 400_000_000, peak


def test_a_dropped_lesson_counts_only_as_dropped():
    rec = FL.Recorder()
    rec.lesson("c", "real", "F3", reason="no_hole", d=0.9, surprise=True)
    assert rec.taught == 0 and dict(rec.dropped) == {"no_hole": 1} and dict(rec.dist) == {}
    shares = rec.shares()
    assert shares["n"] == 1 and shares["taught"] == 0                           # it sits in the window, in no share
    assert shares["lang"] == {"python": 0.0, "c": 0.0, "rust": 0.0}
    assert rec.cumulative()["n"] == 0 and rec.d_sum == 0.0


def test_disturbances_are_counted_one_by_one():
    rec = FL.Recorder()
    rec.lesson("rust", "pages", "F2", d=0.5, surprise=True, swap_levels=3, instruction_noise=True, vague=True,
               code_noise=0.2, from_buffer=True)
    rec.lesson("rust", "pages", "F2", d=0.1)                                      # a clean one adds nothing
    assert dict(rec.dist) == {"surprises": 1, "swaps": 1, "swap_levels": 3, "d2": 1, "d3": 1, "d4": 1, "from_buffer": 1}
    assert rec.d_sum == 0.6


def a_line(rec, **feed):
    return FL.line(rec, step=100, lessons=rec.taught, seconds=55.0, loss=4.2, pace=0.55,
                   feed={"repeated": 0, "from_buffer": 0, "c_skipped_seen": 2, "c_net_fail": 0, "fatal": 0,
                         "dry_synthetic_rust": 0, **feed},
                   mixer={"impatient": 0}, gpu={"temp": 70, "gb": 9.8}, d=0.3, ramp="run",
                   reservoirs={"res_python_pages": 12})


def test_the_line_carries_what_was_taught_not_something_else():
    """A22: every number of the line is the recorder's or the feeder's own."""
    rec = FL.Recorder()
    teach(rec, 3, "python", "pages", "F1", d=0.2)
    teach(rec, 1, "c", "real", "F3", d=0.4, from_buffer=True)
    rec.lesson("rust", "pages", "F1", reason="page_short")
    ln = a_line(rec)
    assert ln["step"] == 100 and ln["lessons"] == 4 and ln["loss"] == 4.2 and ln["pace"] == 0.55
    assert ln["recent"]["lang"] == {"python": 75.0, "c": 25.0, "rust": 0.0}      # taught lessons only: the dropped rust row is in none
    assert ln["recent"]["n"] == 5 and ln["recent"]["taught"] == 4
    assert ln["dropped"] == {"too_long": 0, "page_short": 1, "no_function": 0, "no_change": 0, "no_hole": 0}
    assert ln["dist"]["from_buffer"] == 1 and ln["from_buffer"] == 0            # the feeder's own count, not the recorder's
    assert ln["mean_d_recent"] == 0.25 and ln["skipped_seen"] == 2 and ln["reservoirs"] == {"res_python_pages": 12}
    assert ln["dry"] == {"synthetic_rust": 0} and ln["gpu_temp"] == 70 and ln["gpu_gb"] == 9.8 and ln["ramp"] == "run"


def filled(n_by_lang):
    rec = FL.Recorder()
    for lang, n in n_by_lang.items():
        teach(rec, n, lang, "pages", "F1")
    return a_line(rec)


def test_the_data_red_line_is_read_from_the_line():
    assert FL.data_red_line(filled({"python": 700, "c": 700, "rust": 600}), True) is None
    low = filled({"python": 800, "c": 900, "rust": 300})["recent"]["lang"]["rust"]   # 300 of 2,000 = 15
    assert low == 15.0
    text = FL.data_red_line(filled({"python": 800, "c": 900, "rust": 300}), True)
    assert text is not None and text.startswith("RL-5: language rust")
    assert FL.data_red_line(filled({"python": 800, "c": 900, "rust": 300}), False) is None   # Rust has no stock
    assert FL.data_red_line(filled({"python": 200, "c": 250, "rust": 50}), True) is None     # under 2,000 lessons
    assert FL.data_red_line(filled({"python": 720, "c": 720, "rust": 560}), True) is None    # rust 28.0 exactly: not under
    assert FL.data_red_line(a_line(FL.Recorder(), repeated=1), True).startswith("RL-5: 1 row")
    assert FL.data_red_line(a_line(FL.Recorder(), fatal=1), True).startswith("RL-5: a reader died")


# ---- RL-5 names the rows it served twice (10 December: the control stopped at 30 repeats, none of them named) ---------
def test_a_repeated_row_is_named_in_the_line_and_the_red_line_quotes_it():
    rec = FL.Recorder()
    names = ["real|rust|nuprl--EditPackFT-Multi/data/train-00001.parquet|431 pass 1: served at 12, again at 15",
             "pages|c|stream:data-00002-of-00126.parquet|22740 pass 1: served at 14, again at 16"]
    ln = a_line(rec, repeated=2, repeat_rows=names)
    assert ln["repeated"] == 2 and ln["repeat_rows"] == names
    text = FL.data_red_line(ln, True)
    assert text.startswith("RL-5: 2 row(s) or page(s) served twice; first: ")
    assert "EditPackFT-Multi/data/train-00001.parquet|431 pass 1: served at 12, again at 15" in text
    assert "pages|c|stream:data-00002-of-00126.parquet|22740 pass 1: served at 14, again at 16" in text


def test_the_red_line_names_three_rows_at_most_and_an_old_line_still_reads():
    names = [f"row{i} pass 1: served at 1, again at 2" for i in range(9)]
    text = FL.data_red_line(a_line(FL.Recorder(), repeated=9, repeat_rows=names), True)
    assert "row0 pass" in text and "row1 pass" in text and "row2 pass" in text
    assert "row3 pass" not in text and "row8 pass" not in text
    assert a_line(FL.Recorder(), repeated=1)["repeat_rows"] == []                    # no feed names: an empty list, not a crash
    old = a_line(FL.Recorder(), repeated=1)
    del old["repeat_rows"]                                                         # a line from before the names existed
    assert FL.data_red_line(old, True) == "RL-5: 1 row(s) or page(s) served twice"
    assert FL.data_red_line(a_line(FL.Recorder(), repeated=0, repeat_rows=names), True) is None


def test_alerts_are_written_never_stops_and_the_slow_clock_needs_thirty_minutes():
    ln = a_line(FL.Recorder())
    assert FL.alerts(FL.line(FL.Recorder(), 100, 500, 900, 4.0, 0.3, {}, {}, {}, 0.0, "run", {}), None, 0) == []   # fast
    pace_only = FL.line(FL.Recorder(), 100, 500, 900, 4.0, 0.95, {}, {}, {}, 0.0, "run", {})
    assert FL.alerts(pace_only, None, 0) == ["pace 0.95 s a lesson, over 0.92 (60 percent of P1's speed)"]
    slow = FL.line(FL.Recorder(), 100, 500, 900, 4.0, 0.95, {"dry_real_rust": 1}, {"impatient": 40}, {}, 0.0, "run", {})
    texts = FL.alerts(slow, None, 0)
    assert any(t.startswith("pace 0.95") for t in texts) and "dry: real_rust" in texts
    assert any(t.startswith("impatient 8.0") for t in texts)
    assert FL.alerts(ln, None, 0) == []
    since, thirty = FL.slow_alert(slow, None, 1000.0)
    assert since == 1000.0 and thirty is False
    assert FL.slow_alert(slow, since, 2799.0) == (1000.0, False)
    assert FL.slow_alert(slow, since, 2800.0) == (1000.0, True)
    assert FL.slow_alert(ln, since, 2800.0) == (None, False)                     # the pace is back


def test_the_pace_leaves_the_trainers_own_pauses_out():
    """The pace is the pipeline's speed: the seconds a row took to arrive and be taught. What the trainer itself
    paused for (a judge, a checkpoint) is not the pipeline's doing. Before 9 December the judge's minutes were
    counted: the line after every judge read 1.6 to 2.5 seconds a lesson and the slow-pipe alert spoke eight times
    in one night for a pipe that was never slow (median 0.396)."""
    assert FL.pace(100.0, 0.0, 50) == pytest.approx(2.0)          # the old reading: a judge inside the window
    assert FL.pace(100.0, 60.0, 50) == pytest.approx(0.8)         # the same window, the judge's 60 seconds left out
    assert FL.pace(8.0, 0.0, 20) == pytest.approx(0.4)            # an ordinary line
    assert FL.pace(5.0, 9.0, 4) == 0.0 and FL.pace(5.0, 0.0, 0) == 0.0      # never negative, never a division by nothing


def test_the_line_carries_the_brakes_own_reading():
    """What the brake read at that line (from 9 December): its runs of hard and calm checks, the flat judges in a
    row, the checks still held, the ramp's offset. A mixer that says nothing reads as all zero."""
    ln = FL.line(FL.Recorder(), 100, 500, 900, 4.0, 0.3, {}, {"impatient": 0, "hard_run": 2, "calm_run": 0, "settle_run": 1,
                                                               "hold_left": 2, "offset": -0.2, "gave_up": False}, {}, 0.8, "back", {})
    assert ln["brake"] == {"hard_run": 2, "calm_run": 0, "settle_run": 1, "hold_left": 2, "offset": -0.2, "gave_up": False}
    old = FL.line(FL.Recorder(), 100, 500, 900, 4.0, 0.3, {}, {}, {}, 0.5, "run", {})
    assert old["brake"] == {"hard_run": 0, "calm_run": 0, "settle_run": 0, "hold_left": 0, "offset": 0.0, "gave_up": False}


def test_lines_are_appended_as_json_and_as_words_and_the_state_round_trips(tmp_path):
    rec = FL.Recorder()
    teach(rec, 2, "python", "pages", "F1")
    first, second = a_line(rec), a_line(rec)
    FL.write(tmp_path, first)
    FL.write(tmp_path, second)
    rows = [json.loads(x) for x in (tmp_path / "train.jsonl").read_text().splitlines()]
    assert rows == [first, second] and len((tmp_path / "train.log").read_text().splitlines()) == 2
    words = (tmp_path / "train.log").read_text().splitlines()[0]
    assert "step 100" in words and "repeated 0" in words and "gpu 70C 9.8GB" in words
    other = FL.Recorder()
    teach(other, 5, "rust", "real", "F4")                                     # what it counted before the resume
    other.load(rec.state())
    assert other.cumulative() == rec.cumulative() and other.shares()["n"] == 0     # totals kept, the window starts again


def test_an_empty_recorder_reports_zeroes_not_blanks():
    rec = FL.Recorder()
    out = rec.shares()
    assert out["n"] == 0 and set(out["lang"]) == set(FL.LANGS) and set(out["source"]["pages"] for _ in [0]) == {0.0}
    assert rec.cumulative()["lang"] == {"python": 0.0, "c": 0.0, "rust": 0.0}
