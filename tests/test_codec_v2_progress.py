"""The progress reader (owner's standing tool, 6 December 2026). A fake run with a known trend is written to disk and
every number is checked against what was written, so each test can fail. The mutation run (the trend comparing a
bucket with itself) fails the third test; a segment splitter that ignores the uptime clock fails the fourth."""
import ast
import json
import os
import time
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from scripts import codec_v2_progress as P

ROOT = Path(__file__).resolve().parents[1]


def write_run(tmp_path, with_rust=False):
    """Two starts: twenty rows with ce falling 3.0 -> 2.1, then forty rows at 2.5 and then 2.0. One row a minute."""
    rows, t0, up = [], 0, 0.0
    for seg, (n, ce_of) in enumerate(((20, lambda i: 3.0 - 0.045 * i), (40, lambda i: 2.5 if i < 20 else 2.0))):
        up = 0.05
        for i in range(n):
            minute = t0 + i
            rows.append({"kind": "train", "t": f"2026-12-06 {10 + minute // 60:02d}:{minute % 60:02d}:00", "step": 100 * (len(rows) + 1),
                         "update": len(rows) + 1, "tokens": 1.0e9 + 524288 * len(rows), "ce": round(ce_of(i), 4), "vq_loss": 11.0,
                         "loss": round(ce_of(i) + 11.0, 4), "grad_norm": 0.3, "lr": 9e-05, "tokens_per_s_wall": 9000.0,
                         "seconds_per_step": 0.84, "gpu_mem_gb": 8.3, "active_codes_frac": 0.97, "time/train_hours": 30.0 + minute / 60,
                         "time/uptime_hours": round(up, 3), "guard/lr_scale": 1.0, "ce_python": round(ce_of(i) - 0.1, 4), "ce_c": round(ce_of(i) + 0.1, 4),
                         "data/reserve_gb": 20.0, "data/queue_blocks": 200000.0, "data/stream_errors": 0.0, "data/tokens_fetched": 3.0e8})
            up += 0.05
        t0 += n
    for k, (py, c, win) in enumerate(((80.0, 70.0, 1.0), (85.0, 75.0, 2.0), (90.0, 78.0, 4.0))):
        rows.append({"kind": "eval", "t": "2026-12-06 12:30:00", "step": 100 * (k + 1), "update": k + 1, "tokens": 0.2e9 * (k + 1),
                     "eval/token_acc_python": py, "eval/token_acc_c": c, "eval/window_exact_python": win,
                     **({"eval/token_acc_rust": 88.0 + k, "eval/window_exact_c": 5.0, "eval/window_exact_rust": 1.0} if with_rust else {})})
    run = tmp_path / "run"
    run.mkdir()
    lines = [json.dumps(r) for r in rows[:30]] + ["not json"] + [json.dumps(r) for r in rows[30:]]
    (run / "results.jsonl").write_text("\n".join(lines) + "\n")
    return run


def test_load_splits_kinds_and_skips_bad_lines(tmp_path):
    train, ev = P.load(write_run(tmp_path))
    assert len(train) == 60 and len(ev) == 3


def test_exam_table_has_the_change_since_the_previous_exam(tmp_path):
    _, ev = P.load(write_run(tmp_path, with_rust=True))
    table = P.exam_table(ev, 8)
    assert len(table) == 3 and "change" not in table[0]
    assert table[-1]["change"] == {"python": 5.0, "c": 3.0, "rust": 1.0}
    assert table[-1]["tokens_bn"] == 0.6 and table[-1]["window_python"] == 4.0


def test_trend_sees_the_drop_in_ce_and_a_flat_vq(tmp_path):
    train, _ = P.load(write_run(tmp_path))
    t = P.trend(train, 20)                                      # last twenty minutes at 2.0, twenty before at 2.5
    assert t["after_n"] == 20 and t["before_n"] == 20
    assert abs(t["ce"]["change"] + 0.5) < 1e-6 and abs(t["loss"]["change"] + 0.5) < 1e-6
    assert abs(t["vq"]["change"]) < 1e-9 and abs(t["vq"]["before"] - 11.0) < 1e-9


def test_segments_split_where_the_uptime_clock_restarts(tmp_path):
    train, _ = P.load(write_run(tmp_path))
    segs = P.segments(train)
    assert len(segs) == 2
    assert segs[0]["updates"] == [1, 20] and segs[1]["updates"] == [21, 60]
    assert abs(segs[0]["first"]["ce"]["mean"] - (3.0 - 0.045 * 4.5)) < 1e-3          # mean of rows 1 to 10
    assert abs(segs[1]["last"]["ce"]["mean"] - 2.0) < 1e-9 and abs(segs[1]["hours"] - 2.0) < 1e-6


def test_bucket_means_remove_the_swing_of_single_rows(tmp_path):
    train, _ = P.load(write_run(tmp_path))
    buckets = P.bucketize(train, 10)
    assert [len(b) for b in buckets] == [10] * 6
    assert abs(P.stats(buckets[0])["ce"]["mean"] - (3.0 - 0.045 * 4.5)) < 1e-3
    assert P.stats(buckets[0])["ce"]["min"] < P.stats(buckets[0])["ce"]["max"]


def test_the_page_and_the_json(tmp_path, capsys):
    run = write_run(tmp_path, with_rust=True)
    assert P.main([str(run), "--hours", "0", "--json"]) == 0
    s = json.loads(capsys.readouterr().out)                      # strict JSON: no missing values left as numbers
    assert s["now"]["update"] == 60 and len(s["segments"]) == 2 and s["on_track"][0]["python"] == 80.0
    assert P.main([str(run), "--hours", "0", "--bucket", "10"]) == 0
    page = capsys.readouterr().out.splitlines()
    assert page[1].startswith("NOW") and any(ln.startswith("EXAMS") for ln in page) and any(ln.startswith("TREND") for ln in page)
    assert all(len(ln) <= 150 for ln in page), "the owner cannot read wide lines"


def test_a_run_without_records_is_refused(tmp_path):
    (tmp_path / "empty").mkdir()
    try:
        P.load(tmp_path / "empty")
        assert False, "should have stopped"
    except SystemExit:
        pass


def test_window_math_turns_a_token_accuracy_into_whole_pages():
    m = P.window_math(97.13)
    assert m["wrong_a_page"] == 29.4                                  # 1024 x 0.0287, to one decimal
    assert m["even_pages_pct"] < 1e-6                              # spread evenly: not one perfect page in practice
    assert P.window_math(100.0) == {"acc": 100.0, "wrong_a_page": 0.0, "even_pages_pct": 100.0}
    assert P.window_math(float("nan"))["acc"] is None


def test_reading_counts_from_the_last_start_and_flags_a_falling_exam(tmp_path):
    run = write_run(tmp_path, with_rust=True)
    s = P.summarize(run, None, 30, 8)
    assert s["segment_start"] == "12-06 10:20" and s["reading"][0].startswith("exam since the last start")
    assert s["reading"][-1] == "flags: none" and s["pages"]["python"]["wrong_a_page"] == 102.4
    assert "no perfect page" in s["reading"][2] and "5 pages" not in s["reading"][2]
    with open(run / "results.jsonl", "a") as fh:                  # an exam that falls
        fh.write(json.dumps({"kind": "eval", "t": "2026-12-06 13:30:00", "step": 400, "update": 4, "tokens": 8e8,
                             "eval/token_acc_python": 85.0, "eval/token_acc_c": 78.0, "eval/token_acc_rust": 90.0}) + "\n")
    s2 = P.summarize(run, None, 30, 8)
    assert "python fell 5.00 in the last exam" in s2["reading"][-1]
    assert s2["exam"][-1]["hours"] == 1.0                          # an hour after the exam before it


def test_hours_seg_means_since_the_last_start(tmp_path, capsys):
    run = write_run(tmp_path)
    assert P.main([str(run), "--hours", "seg", "--json"]) == 0
    s = json.loads(capsys.readouterr().out)
    assert abs(s["window_hours"] - 0.65) < 1e-9 and s["segment_start"] == "12-06 10:20"   # 10:20 to 10:59


def test_best_ce_also_looks_at_the_last_rows_of_a_short_segment():
    rows = [{"kind": "train", "t": f"2026-12-06 10:{i:02d}:00", "update": i + 1, "ce": 3.0 if i < 10 else 1.0,
             "vq_loss": 1.0, "loss": 4.0 if i < 10 else 2.0, "time/uptime_hours": 0.1 * (i + 1)} for i in range(15)]
    g = P.segments(rows)[0]
    assert g["best_ce"] == 2.0                                   # rows 5 to 14: five at 3.0 and five at 1.0


def exams_at(spec, windows=None):
    """Eval rows on 2026-12-06 from 16:00. spec: (hours since 16:00, tokens, wrong tokens a page python). windows: exact pages in percent."""
    rows = []
    for k, (h, tokens, wrong) in enumerate(spec):
        row = {"kind": "eval", "t": f"2026-12-06 {16 + int(h):02d}:{int(round((h % 1) * 60)):02d}:00", "step": 100 * k, "tokens": tokens,
               "eval/token_acc_python": 100.0 * (1.0 - wrong / 1024.0), "eval/token_acc_c": 90.0, "eval/token_acc_rust": 95.0}
        if windows:
            row["eval/window_exact_python"] = windows[k]
        rows.append(row)
    return rows


def test_projection_measures_the_hourly_ratio_and_the_time_to_halve():
    ev = exams_at([(0, 1.0e9, 40.0), (2, 1.2e9, 20.0), (4, 1.4e9, 10.0)])        # errors halve every two hours
    p = P.project(ev, ev, P.datetime(2026, 12, 7, 20, 0), P.datetime(2026, 12, 6, 20, 0))["langs"]["python"]   # now = the last exam
    assert abs(p["wrong_now"] - 10.0) < 1e-6
    assert abs(p["ratio"] - 0.5 ** 0.5) < 5e-5 and abs(p["last_ratio"] - 0.5 ** 0.5) < 5e-5   # printed to four decimals
    assert abs(p["halve_hours"] - 2.0) < 1e-6
    assert p["exact_pct_now"] is None                               # no exact-page figure recorded: nothing is invented


def test_power_law_fit_and_its_projection():
    spec = [(h, t, 10.0 * (t / 1.0e9) ** -0.5) for h, t in zip((0, 1, 2, 3, 4), (0.25e9, 0.5e9, 1.0e9, 2.0e9, 4.0e9))]
    ev = exams_at(spec)                                             # errors x tokens^-0.5, 1e9 tokens an hour
    p = P.project(ev, ev, P.datetime(2026, 12, 7, 18, 0), P.datetime(2026, 12, 6, 20, 0))["langs"]["python"]
    assert abs(p["power_exponent"] + 0.5) < 1e-6
    last = [x for x in p["path"] if x["hours"] == 22.0][0]          # 20:00 -> 18:00 next day is 22 h; 3.75e9 tokens in 4 h of exams
    assert abs(last["pow_wrong"] - 5.0 * ((4.0 + 0.9375 * 22.0) / 4.0) ** -0.5) < 0.06     # errors now are 10 x 4^-0.5 = 5; printed to one decimal


def test_exact_pages_follow_the_errors_under_negative_binomial():
    windows = [1.0, 2.0, 5.0]
    ev = exams_at([(0, 1.0e9, 30.0), (2, 1.2e9, 12.0), (4, 1.4e9, 10.0)], windows)
    p = P.project(ev, ev, P.datetime(2026, 12, 7, 20, 0), P.datetime(2026, 12, 6, 20, 0))["langs"]["python"]   # now = the last exam
    assert abs(p["exact_pct_now"] - 5.0) < 0.1                        # the dispersion is solved so today's figure comes back
    assert abs(p["ratio"] - (0.4 ** 0.5 * (10.0 / 12.0) ** 0.5) ** 0.5) < 5e-5   # the geometric mean of the hourly ratios, not the arithmetic one
    assert p["path"][0]["exp_exact_pct"] > p["exact_pct_now"]        # fewer errors, more exact pages
    flat = P.project(ev, ev, P.datetime(2026, 12, 6, 20, 0), P.datetime(2026, 12, 6, 20, 0))["langs"]["python"]
    assert flat["path"] == []                                         # a target in the present: nothing to project
    assert P.dispersion(20.0, 0.0) is None and P.dispersion(0.0, 5.0) is None       # no figure from no information


def test_projection_survives_exams_that_share_a_timestamp(tmp_path, capsys):
    run = write_run(tmp_path, with_rust=True)                       # its three exams all sit at 12:30
    s = P.summarize(run, None, 30, 8)
    assert s["projection"]["langs"]["python"]["ratio"] is None and abs(s["projection"]["langs"]["python"]["wrong_now"] - 102.4) < 1e-6   # 1024 x (1 - 0.90)
    assert P.main([str(run), "--hours", "0"]) == 0
    assert any(ln.startswith("PROJECTION") for ln in capsys.readouterr().out.splitlines())


def test_projection_sets_its_pace_from_the_exams_since_the_last_start(tmp_path):
    """A resume changes the definitions, so an exam from before it must not set the pace."""
    run = tmp_path / "run"
    run.mkdir()
    rows = [{"kind": "train", "t": t, "step": 1, "update": 1, "tokens": 1.0e9, "ce": 2.0, "vq_loss": 11.0, "loss": 13.0,
             "grad_norm": 0.3, "lr": 1e-4, "time/uptime_hours": up}
            for t, up in (("2026-12-06 10:00:00", 1.0), ("2026-12-06 11:00:00", 0.1), ("2026-12-06 12:00:00", 1.1))]
    rows += [{"kind": "eval", "t": t, "step": 1, "update": 1, "tokens": 1.0e9, "eval/token_acc_python": acc}
             for t, acc in (("2026-12-06 10:30:00", 50.0), ("2026-12-06 11:30:00", 80.0), ("2026-12-06 12:30:00", 90.0))]
    (run / "results.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    p = P.summarize(run, None, 30, 8)["projection"]
    assert p["exams"] == 2 and p["first"] == "12-06 11:30"
    assert abs(p["langs"]["python"]["ratio"] - 0.5) < 1e-9           # the two exams after the resume: 204.8 -> 102.4 wrong a page


# ---- the writer's page (--writer), 9 December 2026 -----------------------------------------------------------
def ago(minutes: float) -> str:
    from datetime import datetime, timedelta
    return (datetime.now() - timedelta(minutes=minutes)).strftime("%Y-%m-%d %H:%M:%S")


def write_writer_run(tmp_path):
    """A writer run of two stretches (a resume in the middle): four update lines, then three; three judges; the last
    line of train.jsonl cut in the middle (a power cut)."""
    run = tmp_path / "writer"
    run.mkdir()
    served = {"lang": {"python": 34.0, "c": 33.0, "rust": 33.0}, "source": {"pages": 50.0, "synthetic": 25.0, "real": 25.0},
              "form": {"F1": 25.0, "F2": 25.0, "F3": 25.0, "F4": 25.0}, "n": 0}
    rows = []
    plan = [(200, 20, 200, 0.2, 0.60, 6.0, 61), (180, 40, 400, 0.5, 0.58, 5.5, 62), (160, 60, 600, 0.9, 0.56, 5.2, 63), (140, 80, 800, 1.2, 0.55, 5.0, 64),
            (50, 80, 800, 0.95, 0.57, 5.1, 65), (30, 100, 1000, 1.3, 0.55, 4.9, 66), (10, 120, 1200, 1.6, 0.54, 4.8, 67)]
    for minutes, step, lessons, hours, pace, loss, temp in plan:
        rows.append({"at": ago(minutes), "step": step, "lessons": lessons, "hours": hours, "pace": pace, "loss": loss, "d": 0.5,
                     "ramp": "up", "served": {**served, "n": lessons}, "recent": served, "dropped": {"too_long": 3}, "no_row": 2,
                     "dist": {"surprises": 10, "swaps": 40}, "repeated": 0, "fatal": 0, "skipped_seen": 5, "net_fail": 1,
                     "from_buffer": 0, "impatient": 1, "reservoirs": {"c_real": 17, "python_pages": 0},
                     "dry": {"real_python": 1, "real_c": 0}, "gpu_temp": temp, "gpu_gb": 6.5})
    judges = []
    for k, (step, gain, above, l32) in enumerate(((40, -0.8, 1, 5.0), (80, -0.5, 4, 12.0), (120, -0.2, 6, 18.0))):
        judges.append({"kind": "judge", "step": step, "gain": gain, "above": above, "level32_pct": l32, "floor32": 1.28,
                       "level_gain": [-1.0] * 27 + [0.5] * 13 + [-0.5] * 8, "hard_pct": [0.0] * 27 + [1.0] * 13 + [0.0] * 8,
                       "free": {"own_tokens_right": 40.0 + k, "teacher_tokens_right": 88.5}})
    (run / "train.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n" + '{"kind": "judge"')
    (run / "judge.jsonl").write_text("\n".join(json.dumps(r) for r in judges) + "\n")
    (run / "status.json").write_text(json.dumps({"status": "stopped", "reason": "", "red": None, "alerts": ["dry: real_python"]}))
    (run / "STOP_REASON.txt").write_text("RL-7: 14 hours of wall clock\n")
    (run / "baseline.json").write_text(json.dumps({"floor32": [1.28] * 48, "judge_pages": 48, "ref_pages": 576}))
    return run


def test_the_writers_page_reads_the_stretch_after_a_resume_and_the_judges(tmp_path):
    s = P.writer_summary(write_writer_run(tmp_path))
    assert s["lines"] == 7 and s["stretch_lines"] == 3            # hours 0.95 after 1.2: the resume begins a stretch
    assert s["step"] == 120 and s["lessons"] == 1200
    assert abs(s["pace"] - (0.57 + 0.55 + 0.54) / 3) < 1e-9
    assert abs(s["steps_an_hour"] - 60.0) < 1e-6 and abs(s["lessons_an_hour"] - 600.0) < 1e-6   # 40 steps, 400 lessons in 40 minutes
    assert abs(s["hours_left"] - 12.4) < 1e-9 and s["loss_min"] == 4.8
    assert s["gpu_temp"] == 67 and s["gpu_temp_max"] == 67 and s["gpu_gb_max"] == 6.5
    assert s["dry"] == ["real_python"] and s["no_row"] == 2 and s["status"] == "stopped"
    assert [j["step"] for j in s["judges"]] == [40, 80, 120]
    assert s["baseline"]["floor32"] == [1.28] * 48


def test_the_writers_window_keeps_the_last_quarter_hour_only(tmp_path):
    s = P.writer_summary(write_writer_run(tmp_path), 0.25)
    assert abs(s["pace"] - 0.54) < 1e-9 and s["steps_an_hour"] is None    # one line in the window: no rate


def test_the_writers_flag_prints_json_and_the_page(tmp_path, capsys):
    run = tmp_path / "empty"
    run.mkdir()
    assert P.main(["--writer", str(run), "--json"]) == 0
    s = json.loads(capsys.readouterr().out)
    assert s["status"] == "no status file" and s["lines"] == 0 and s["step"] == 0
    assert P.main(["--writer", str(write_writer_run(tmp_path))]) == 0
    page = capsys.readouterr().out
    assert "THE WRITER" in page and "STOPPED: RL-7: 14 hours of wall clock" in page
    assert "28:+0.50" in page and "40:+0.50" in page and "3 of" not in page


def test_the_ramp_page_reads_the_brake_as_it_read_itself(tmp_path, capsys):
    """Every line is compared with the lowest line before it, as the mixer did; the checks are the 200th steps
    after 1,000; the table keeps every tenth line, the first line of each state and the lowest line."""
    run = tmp_path / "ramp"
    run.mkdir()
    rows = []
    for step, loss, d, state in ((20, 5.0, 0.0, "run"), (40, 4.0, 0.2, "run"), (60, 1.0, 0.3, "run"), (80, 3.0, 0.4, "run"),
                                 (1200, 3.5, 0.9, "back"), (1220, 3.6, 0.7, "hold"), (1240, 3.7, 0.0, "gave_up")):
        rows.append({"at": ago(100 - step / 60.0), "step": step, "lessons": step * 4, "hours": step / 1000.0,
                     "loss": loss, "d": d, "ramp": state})
    (run / "train.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    s = P.writer_summary(run, None, ramp=True)["ramp_history"]
    assert s["lines"] == 7 and s["lowest"]["loss"] == 1.0 and s["lowest"]["step"] == 60
    assert s["over"] == 4                       # 3.0, 3.5, 3.6 and 3.7 are over 1.5; 5.0, 4.0 and 1.0 were never over the lowest before them
    assert s["too_hard_line"] == 1.5 and s["recover_line"] == 1.2
    assert s["checks"] == [{"step": 1200, "hard": True, "ramp": "back", "own": None}]       # 80 is not past 1,000; 1,200 is a 200th step
    assert [(t["state"], t["lines"], t["loss"], t["d"]) for t in s["states"]] == [
        ("run", 4, 3.25, 0.225), ("back", 1, 3.5, 0.9), ("hold", 1, 3.6, 0.7), ("gave_up", 1, 3.7, 0.0)]
    assert [t["step"] for t in s["table"]] == [20, 40, 60, 1200, 1220, 1240]      # every new lowest line is kept too
    assert P.main(["--writer", str(run), "--ramp"]) == 0
    page = capsys.readouterr().out
    assert "8. THE RAMP" in page and "4 of 7" in page and "H" in page.split("H = too hard:")[1].split("\n")[0]
    assert P.writer_summary(run, None).get("ramp_history") is None and P.ramp_summary([])["lines"] == 0
    assert P.writer_summary(run, None, ramp=True)["ramp"] == "gave_up"      # the state of the last line keeps its own key
    assert "THE BRAKE'S OWN READING" not in page                         # lines of the first night carry none: nothing invented


def test_the_ramp_page_shows_the_brakes_own_reading_when_the_lines_carry_it(tmp_path, capsys):
    """From 9 December every update line carries what the brake read at that line. The ramp page prints it at the
    checks, the last twelve of them: a climb is read as three calm checks in a row, no hard check, the offset back
    from -0.2 to 0. Fourteen checks are written: the first two must not be shown."""
    run = tmp_path / "ramp2"
    run.mkdir()
    rows = [{"at": ago(100), "step": 20, "lessons": 80, "hours": 0.1, "loss": 5.0, "d": 0.0, "ramp": "run"}]
    for k in range(14):
        step = 1200 + 200 * k
        last = k == 13
        rows.append({"at": ago(100 - step / 60.0), "step": step, "lessons": step * 4, "hours": step / 1000.0, "loss": 3.0, "d": 0.9 if last else 0.7,
                     "ramp": "climb" if last else "back",
                     "brake": {"hard_run": 0 if last else 2, "calm_run": 3 if last else 0, "settle_run": 0, "hold_left": 2,
                               "offset": 0.0 if last else -0.2, "gave_up": False}})
    (run / "train.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    s = P.writer_summary(run, None, ramp=True)["ramp_history"]
    assert [c["step"] for c in s["checks"]] == [1200 + 200 * k for k in range(14)]
    assert s["checks"][0]["ramp"] == "back" and s["checks"][0]["own"]["hard_run"] == 2
    assert s["checks"][13]["ramp"] == "climb" and s["checks"][13]["own"]["calm_run"] == 3 and s["checks"][13]["own"]["offset"] == 0.0
    assert P.main(["--writer", str(run), "--ramp"]) == 0
    page = capsys.readouterr().out
    shown = page.split("THE BRAKE'S OWN READING")[1].split("For the record")[0]
    assert "3800" in shown and "climb" in shown and "1600" in shown and "back" in shown
    assert "1200" not in shown and "1400" not in shown                 # the last twelve, not the first


def test_the_ramp_page_holds_the_mixers_brake_numbers():
    from scripts.writer_exp import feed_mixer as FM
    m = FM.Mixer()
    assert P.HARD_FACTOR == FM.HARD_FACTOR and P.BACK_FACTOR == FM.BACK_FACTOR
    assert P.BRAKE_EVERY == m.brake_every and P.BRAKE_AFTER == m.brake_after


# ---- the writer's curve (--curve), 9 December 2026: the owner's "curve fitting and predictions" for this run --------
def test_a_straight_line_is_called_straight_and_read_exactly():
    steps = [1000 * k for k in range(1, 9)]
    fit = P.fit_curve(steps, [20.0 + 0.5 * s / 1000 for s in steps])
    assert fit["best"]["kind"] == "straight" and abs(fit["best"]["a"] - 20.0) < 1e-9 and abs(fit["best"]["b"] - 5e-4) < 1e-12
    assert fit["best"]["rmse"] < 1e-9 and abs(P.curve_at(fit["best"], 20000) - 30.0) < 1e-9


def test_a_log_curve_is_found_and_read_forward():
    import math
    steps = [250, 500, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000]
    fit = P.fit_curve(steps, [0.22 + 0.3 * math.log(s / 1000) for s in steps])
    assert fit["best"]["kind"] == "log" and abs(fit["best"]["b"] - 0.3) < 1e-9
    assert abs(P.curve_at(fit["best"], 25000) - (0.22 + 0.3 * math.log(25))) < 1e-9


def test_a_curve_that_flattens_is_called_bend_with_its_ceiling():
    import math
    steps = [1000 * k for k in range(1, 11)]
    fit = P.fit_curve(steps, [0.9 * (1 - math.exp(-s / 4000)) for s in steps])
    assert fit["best"]["kind"] == "bend" and abs(fit["best"]["tau"] - 4000) / 4000 < 0.05     # the grid's nearest value
    assert abs(fit["best"]["asymptote"] - 0.9) < 0.01 and fit["best"]["rmse"] < 0.01      # a ceiling is only as good as the grid
    assert abs(P.curve_at(fit["best"], 10 ** 9) - 0.9) < 0.01


def test_a_falling_line_never_gets_the_bend_curve():
    fit = P.fit_curve([1000 * k for k in range(1, 9)], [5.0 - 0.1 * k for k in range(8)])
    assert fit["best"]["kind"] == "straight" and fit["all"]["bend"] is None


def test_too_little_or_no_spread_gives_no_curve():
    assert P.fit_curve([], []) is None
    assert P.fit_curve([1000], [0.5]) is None
    assert P.fit_curve([1000, 1000, 1000], [0.1, 0.2, 0.3]) is None            # the same step three times
    assert P.fit_curve([0, 1000, 2000], [0.1, 0.2, 0.3])["best"]["n"] == 2       # step 0 has no logarithm: left out
    assert P.fit_curve([1000, 2000, 3000, 4000], [0.1, None, 0.3, float("nan")])["best"]["n"] == 2


def test_the_bend_curve_needs_five_points_and_earns_its_third_parameter():
    few = P.fit_curve([1000, 2000, 3000, 4000], [0.1, 0.4, 0.6, 0.7])
    assert few["all"]["bend"] is None and few["best"]["kind"] == "log"
    nearly = P.fit_curve([1000 * k for k in range(1, 11)], [0.1 * k + 0.001 * (-1) ** k for k in range(1, 11)])
    assert nearly["best"]["kind"] == "straight"                                # a whisker of noise does not buy the bend


def test_noisy_points_do_not_buy_the_bend_curve():
    fit = P.fit_curve([1000 * k for k in range(1, 8)], [-0.11, 0.0, 0.29, 0.32, 0.49, 0.84, 0.76])   # found by a search, 9 December
    assert fit["best"]["kind"] == "straight" and fit["all"]["bend"]["sse"] < fit["all"]["straight"]["sse"]   # less raw error, less earned


def test_the_typical_miss_is_the_root_of_the_mean_squared_miss():
    noise = [0.3, -0.3, -0.3, 0.3, 0.3, -0.3, -0.3, 0.3]                        # symmetric, so the line itself does not tilt
    fit = P.fit_curve([1000 * k for k in range(1, 9)], [0.1 * k + noise[k - 1] for k in range(1, 9)])
    assert fit["best"]["kind"] == "straight" and abs(fit["best"]["rmse"] - 0.3) < 1e-9


def judges_on(gain, level32, free, n=10, first=1000, gap=1000):
    return [{"kind": "judge", "step": first + gap * k, "gain": gain(first + gap * k), "level32_pct": level32(first + gap * k),
             "free": {"own_tokens_right": free(first + gap * k)}} for k in range(n)]


def test_the_lines_are_read_to_the_step_where_the_clock_ends():
    import math
    js = judges_on(lambda s: 0.3 * math.log(s / 1000), lambda s: 5.0 + 3.0 * (s - 1000) / 1000, lambda s: 12.0 + (s - 1000) / 1000)
    fit = P.writer_fit(js, 10500, 1000.0, 10.0, now=P.datetime(2026, 12, 9, 11, 30))
    assert fit["end_step"] == 20500 and fit["end_at"] == "12-09 21:30"
    gain, l32, free = (fit["lines"][k] for k in ("gain", "level32", "free"))
    assert gain["kind"] == "log" and abs(gain["at_end"] - 0.3 * math.log(20.5)) < 1e-9
    assert l32["kind"] == "straight" and abs(l32["at_end"] - (5.0 + 3.0 * 19.5)) < 1e-6
    assert abs(free["at_end"] - (12.0 + 19.5)) < 1e-6 and gain["judges"] == 10
    assert gain["how_sure"] == "fairly sure" and gain["give_or_take"] < 1e-6 and gain["ceiling"] is None
    reach = gain["reaches"][0]
    assert reach["target"] == 1.0 and abs(reach["step"] - 1000 * math.exp(1 / 0.3)) < 0.01 and reach["far"]
    assert reach["clock"] == "12-10 05:01 if the run went on"                      # 17.53 h after 11:30 at 1,000 steps an hour
    assert l32["reaches"][0]["target"] == 75.0 and abs(l32["reaches"][0]["step"] - 24333.333) < 0.01 and l32["reaches"][0]["far"]
    assert [r["target"] for r in free["reaches"]] == [30.0, 50.0]
    assert abs(free["reaches"][0]["step"] - 19000) < 1e-6 and not free["reaches"][0]["far"] and free["reaches"][1]["far"]


def test_a_line_that_flattens_says_so_and_never_promises_what_its_ceiling_forbids():
    import math
    js = judges_on(lambda s: 0.9 * (1 - math.exp(-s / 4000)), lambda s: 80.0 * (1 - math.exp(-s / 3000)), lambda s: 25.0 * (1 - math.exp(-s / 2500)))
    fit = P.writer_fit(js, 10500, 1000.0, 10.0)
    gain = fit["lines"]["gain"]
    assert gain["kind"] == "bend" and abs(gain["ceiling"] - 0.9) < 0.01 and abs(gain["at_end"] - 0.894) < 0.01
    assert gain["reaches"][0]["step"] is None and gain["reaches"][0]["clock"] is None       # 1.00 is above the ceiling
    assert fit["lines"]["free"]["reaches"][0]["step"] is None                               # the ceiling is 25: 30 is never reached
    assert fit["lines"]["free"]["how_sure"] == "fairly sure"


def test_a_line_whose_last_judge_fell_off_its_curve_is_called_shaky():
    def gain(s):                                       # on a straight line until 9,000, then the last judge falls to a fifth
        return 0.1 * s / 1000 if s <= 9000 else 0.2
    fit = P.writer_fit(judges_on(gain, lambda s: 1.0 * s / 1000, lambda s: 2.0 * s / 1000), 10500, 1000.0, 5.0)
    assert fit["lines"]["gain"]["how_sure"] == "shaky" and fit["lines"]["level32"]["how_sure"] == "fairly sure"


def test_the_nights_free_writing_line_is_called_shaky_not_given_a_promise():
    steps = [250, 500, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000]          # the judges of 9 December, as measured
    free = [12.60, 15.69, 19.79, 19.56, 20.48, 19.91, 19.53, 20.67, 21.57, 20.77, 22.15]
    js = [{"kind": "judge", "step": s, "gain": 0.0, "level32_pct": 0.0, "free": {"own_tokens_right": v}} for s, v in zip(steps, free)]
    line = P.writer_fit(js, 10500, 984.0, 5.73)["lines"]["free"]
    assert line["now"] == 22.15 and line["give_or_take"] > line["rmse"]                # the curves disagree by more than the miss
    assert line["how_sure"] == "shaky" and "log" in line["others"] and line["at_end"] < line["now"]


def test_without_a_pace_there_is_no_end_step_and_no_judge_no_curve():
    fit = P.writer_fit(judges_on(lambda s: 0.1 * s / 1000, lambda s: 80.0 * s / 1000, lambda s: 0.1 * s / 1000), 5000, None, 5.0)
    assert fit["end_step"] is None and fit["lines"]["gain"]["at_end"] is None and fit["lines"]["gain"]["kind"] == "straight"
    assert fit["lines"]["level32"]["now"] == 800.0 and fit["lines"]["level32"]["reaches"] == []   # already past its targets: nothing promised
    empty = P.writer_fit([], 100, 1000.0, 5.0)
    assert empty["end_step"] == 5100 and all(empty["lines"][k]["judges"] == 0 and empty["lines"][k]["kind"] is None for k in empty["lines"])
    assert empty["lines"]["gain"]["how_sure"] == "too few judges" and empty["lines"]["gain"]["reaches"] == []


def test_a_judge_without_a_value_is_left_out_of_that_line_only():
    js = judges_on(lambda s: 0.1 * s / 1000, lambda s: 0.1 * s / 1000, lambda s: 0.1 * s / 1000)
    js[4]["gain"], js[6]["free"] = None, {}
    fit = P.writer_fit(js, 10500, 1000.0, 5.0)
    assert (fit["lines"]["gain"]["judges"], fit["lines"]["level32"]["judges"], fit["lines"]["free"]["judges"]) == (9, 10, 9)
    assert fit["lines"]["gain"]["now"] == 1.0 and fit["lines"]["free"]["now"] == 1.0


def test_the_fit_flag_adds_section_eight_and_nothing_changes_without_it(tmp_path, capsys):
    run = write_writer_run(tmp_path)
    assert P.main(["--writer", str(run), "--json"]) == 0
    assert "fit" not in json.loads(capsys.readouterr().out)
    assert P.main(["--writer", str(run)]) == 0
    assert "CURVE AND PREDICTION" not in capsys.readouterr().out
    assert P.main(["--writer", str(run), "--curve", "--json"]) == 0
    s = json.loads(capsys.readouterr().out)
    gain = s["fit"]["lines"]["gain"]
    assert gain["kind"] == "straight" and gain["judges"] == 3 and gain["how_sure"] == "too few judges"
    assert s["fit"]["end_step"] == 864 and s["fit"]["end_at"]                       # 60 steps an hour over the stretch, 12.4 h left
    assert P.main(["--writer", str(run), "--curve"]) == 0
    page = capsys.readouterr().out
    assert "8. CURVE AND PREDICTION" in page and "too few judges" in page and "at about step 864" in page
    assert "at the end 5.380, give or take 0.000" in page                          # -0.8 + 0.3 x (864 - 40) / 40, an exact line
    with pytest.raises(SystemExit) as stopped:
        P.main(["--curve", str(run)])                                                 # the flag goes with --writer
    assert stopped.value.code == 2 and "--curve goes with --writer" in capsys.readouterr().err
    empty = tmp_path / "empty2"
    empty.mkdir()
    assert P.main(["--writer", str(empty), "--curve", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["fit"]["lines"]["gain"]["judges"] == 0


def kinds_run(tmp_path, damage=0, lessons=503):
    """A kind log with truths to read: F2's clean lessons fall 5.0 to 4.0 over the same cells, F4's stay at
    4.0. Disturbed lessons get more of the second window (their mean rises 9.0 to 9.4), so the MIXED number
    rises (6.374 to 6.682) while the clean kinds do not: the trap the per-kind reading exists to avoid.
    F1 has too few clean lessons to read (3 a window) and enough disturbed ones (5.0 falling to 4.0): as on
    the real run of 11 December, where every lesson carries a disturbance."""
    run = tmp_path / "kinds_run"
    run.mkdir(parents=True)
    mode = {"one_pass": False, "noise": False, "own_frac": 0.125}
    at_500 = {"form=F2|lang=python|clean|L32": [100, 500.0, 2500.5], "form=F4|lang=python|clean|L32": [100, 400.0, 1600.5],
              "form=F1|lang=python|clean|L32": [3, 6.0, 12.0], "form=F1|lang=python|disturbed|L32": [100, 500.0, 2500.5],
              "form=F2|lang=python|disturbed|L32": [100, 900.0, 8100.5], "form=F4|lang=python|disturbed|L32": [100, 900.0, 8100.5],
              "source=pages|clean|L32": [203, 906.0, 4113.0], "hole=64|clean|L32": [203, 906.0, 4113.0],
              "source=pages|disturbed|L32": [300, 2300.0, 18701.5], "hole=64|disturbed|L32": [300, 2300.0, 18701.5],
              "flag=surprise|L32": [100, 500.0, 2500.5]}
    at_1500 = {"form=F2|lang=python|clean|L32": [200, 900.0, 4100.5], "form=F4|lang=python|clean|L32": [200, 800.0, 3201.0],
               "form=F1|lang=python|clean|L32": [6, 12.0, 24.0], "form=F1|lang=python|disturbed|L32": [300, 1300.0, 5700.5],
               "form=F2|lang=python|disturbed|L32": [300, 2780.0, 25772.5], "form=F4|lang=python|disturbed|L32": [300, 2780.0, 25772.5],
               "source=pages|clean|L32": [406, 1712.0, 7325.5], "hole=64|clean|L32": [406, 1712.0, 7325.5],
               "source=pages|disturbed|L32": [900, 6860.0, 57245.5], "hole=64|disturbed|L32": [900, 6860.0, 57245.5],
               "flag=surprise|L32": [200, 900.0, 4100.5]}
    lines = [json.dumps({"step": 500, "mode": mode, "lessons": lessons, "rejected": 0, "cells": at_500})]
    lines += ["oops"] * damage
    lines.append(json.dumps({"step": 1500, "mode": mode, "lessons": 1306, "rejected": 1, "cells": at_1500}))
    (run / "kinds.jsonl").write_text("\n".join(lines) + "\n")
    return run


def test_the_kinds_page_reads_a_fall_and_a_flat_and_says_when_it_cannot(tmp_path, capsys):
    run = tmp_path / "no_kinds"
    run.mkdir()
    assert P.main([str(run), "--kinds"]) == 0
    assert "no kinds.jsonl" in capsys.readouterr().out
    run = kinds_run(tmp_path)
    assert P.main([str(run), "--kinds"]) == 0
    page = capsys.readouterr().out
    lines = page.splitlines()
    f2 = [ln for ln in lines if ln.startswith("form F2 ") and " clean " in ln]
    f4 = [ln for ln in lines if ln.startswith("form F4 ") and " clean " in ln]
    f2_all = [ln for ln in lines if ln.startswith("form F2 ") and " all " in ln]
    f1 = [ln for ln in lines if ln.startswith("form F1 ")]
    assert len(f2) == 1 and "FALLS" in f2[0] and "-1.000" in f2[0] and "5.000" in f2[0] and "4.000" in f2[0]
    assert len(f4) == 1 and "FLAT" in f4[0] and "+0.000" in f4[0]
    assert len(f2_all) == 1 and "FALLS" in f2_all[0] and "7.000" in f2_all[0] and "6.700" in f2_all[0]
    assert len(f1) == 2                                                             # a form with too few clean lessons
    assert any(" clean " in ln and "too few" in ln for ln in f1)                    # is not readable clean
    assert any(" all " in ln and "FALLS" in ln and "5.000" in ln and "4.000" in ln for ln in f1)   # but readable over all its lessons
    assert any(ln.startswith("lang c ") and "too few" in ln for ln in lines)             # never a number without cells
    assert "Counts agree across kinds: yes" in page and "damaged 0" in page
    assert all(len(ln) <= 100 for ln in lines)
    assert P.main([str(run), "--kinds", "--json"]) == 0
    got = json.loads(capsys.readouterr().out)
    kind = got["kinds"]["form F2"]
    assert kind["verdict"] == "FALLS" and abs(kind["change"] + 1.0) < 1e-9 and kind["first"] == 5.0 and kind["last"] == 4.0
    assert got["kinds"]["form F4"]["verdict"] == "FLAT" and got["pooled"] == pytest.approx([6.3738, 6.6824], abs=1e-4)
    assert got["kinds"]["form F2"]["change"] == pytest.approx(-1.0) and got["kinds"]["flag d4"]["verdict"] == "TOO FEW"
    assert got["kinds"]["flag surprise"]["verdict"] == "FALLS" and got["kinds"]["form F2"]["cells"] == 1
    assert got["kinds"]["form F1"]["verdict"] == "TOO FEW" and got["kinds"]["form F1"]["first"] is None
    f1_all = got["kinds"]["form F1 all"]
    assert f1_all["verdict"] == "FALLS" and f1_all["first"] == 5.0 and f1_all["last"] == 4.0 and f1_all["cells"] == 1
    f2_all = got["kinds"]["form F2 all"]
    assert f2_all["first"] == pytest.approx(7.0) and f2_all["last"] == pytest.approx(6.7) and f2_all["cells"] == 2
    assert "every lesson, mixed: 6.374 -> 6.682" in page                               # and the page says so in one line


def test_the_kinds_page_names_the_damaged_rows_a_short_run_and_a_lie(tmp_path, capsys):
    run = kinds_run(tmp_path, damage=2)
    assert P.main([str(run), "--kinds"]) == 0
    assert "damaged 2" in capsys.readouterr().out
    run = kinds_run(tmp_path / "short")
    (run / "kinds.jsonl").write_text(json.dumps({"step": 800, "mode": {}, "lessons": 2, "rejected": 0,
                                                 "cells": {"form=F1|lang=c|clean|L32": [2, 4.0, 8.0]}}) + "\n")
    assert P.main([str(run), "--kinds"]) == 0
    page = capsys.readouterr().out
    assert "too short" in page and "FALLS" not in page and "RISES" not in page and "FLAT" not in page
    run = kinds_run(tmp_path / "lie", lessons=199)
    assert P.main([str(run), "--kinds"]) == 0
    page = capsys.readouterr().out
    assert "Counts agree across kinds: NO" in page and "step 500: form counts 503 against 199 lessons" in page
    with pytest.raises(SystemExit) as stopped:
        P.main([str(run), "--kinds", "0"])
    assert stopped.value.code == 2


def nesting(source: str) -> dict:
    """Loops inside loops and branches inside branches, counted on the syntax tree."""
    counts = {"for": 0, "if": 0}

    def walk(node, in_for=False, in_if=False):
        for child in ast.iter_child_nodes(node):
            for_now, if_now = in_for, in_if
            if isinstance(child, (ast.For, ast.AsyncFor)):
                counts["for"] += int(in_for)
                for_now = True
            if isinstance(child, ast.If):
                counts["if"] += int(in_if)
                if_now = True
            walk(child, for_now, if_now)

    walk(ast.parse(source))
    return counts


def write_e2e(tmp_path):
    """A B run as scripts/writer_exp/e2e_train.py writes it: rows every 50 steps with the loss 10.0, 8.0, 6.0; an
    exam before the first lesson and one at step 300 (the judge holes 0.33, then 1.5 of 100; 0 of 48 exact); a
    final exam at step 900 (3.0 and 2.5 of 100, 1 of 48 exact). No summary.json: the run is still going."""
    def side(tokens, exact, judged):
        return {"answer": {"holes_exact": exact, "judged": judged, "p_right": 0.0,
                           "tokens_right": {"n": judged, "mean": tokens, "min": 0.0, "max": 100.0},
                           "by_form": {"F2": {"holes_exact": 0, "judged": 20, "tokens_right": 1.0}, "F3": {"holes_exact": 0, "judged": 30, "tokens_right": 2.0}},
                           "by_lang": {"c": {"holes_exact": 0, "judged": 16, "tokens_right": 0.5}, "rust": {"holes_exact": 0, "judged": 20, "tokens_right": 1.5}},
                           "hole_len": {"min": 4, "median": 64, "max": 161}},
                "lines": {"ceiling": {"n": judged, "mean": 98.26}, "codebook_own": {"n": judged, "mean": 99.13},
                          "blind_guess": {"n": judged, "mean": 0.03}, "blind_holes_exact": 0, "blind_is_blind": True,
                          "writer_of_record_given_1_to_27": {"gain": 0.774, "level32": 50.89, "free": 21.19}},
                "watched": {"levels": [1, 25], "codes_right_pct": [0.0, 50.0], "floor_pct": [0.0, 1.5], "units": [1, 88],
                            "judged": judged, "read_after_pct": [0, 0]},
                "floor": 0.0, "verdict": ["answer above the blind guess"]}

    def exam(step, a, b, a_exact, b_exact):
        return {"step": step, "taken_at": step, "seconds": 100.0, "A": side(a, a_exact, 54), "B": side(b, b_exact, 48)}

    run = tmp_path / "b2"
    run.mkdir()
    (run / "args.json").write_text(json.dumps({"steps": 3600, "budget_minutes": 52.0, "row_every": 50, "judge_every": 300, "mlflow": False}))
    rows = [{"step": s, "level": 40 - i, "loss": loss, "step_loss": loss + 1.0, "loss_steps": 50, "right_pct": 3.0, "s_per_step": 3.1,
             "lr": 1e-4, "moved": 0.1 * (i + 1)} for i, (s, loss) in enumerate(((50, 10.0), (100, 8.0), (150, 6.0)))]
    (run / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (run / "exams.jsonl").write_text("".join(json.dumps(e) + "\n" for e in (exam(0, 0.41, 0.33, 0, 0), exam(300, 1.9, 1.5, 0, 0))))
    (run / "exam_final.json").write_text(json.dumps(exam(900, 3.0, 2.5, 0, 1)))
    return run


def test_the_e2e_page_reads_a_b_run_its_final_exam_and_its_best_reading(tmp_path):
    """A B run has no results.jsonl: its rows, its exams and its final exam are three files. The final exam is
    read from exam_final.json and is never taken for the last line of exams.jsonl: a run stopped between two
    exams still has its last reading there."""
    s = P.e2e_summary(write_e2e(tmp_path), exams=8)
    assert s["state"] == "running" and s["steps"] == {"planned": None, "run": 150}
    assert s["loss"] == {"first": 10.0, "last": 6.0, "fell": True}
    assert s["before"]["B"] == {"holes_exact": 0, "judged": 48, "tokens_right": 0.33, "p_right": 0.0, "ceiling": 98.26,
                                "blind": 0.03, "verdict": ["answer above the blind guess"],
                                "by_form": {"F2": 1.0, "F3": 2.0}, "by_lang": {"c": 0.5, "rust": 1.5},
                                "own_codes_right": {1: 0.0, 25: 50.0}}
    assert s["last"]["step"] == 900 and s["last"]["B"]["tokens_right"] == 2.5 and s["last"]["B"]["holes_exact"] == 1
    assert s["last"]["A"]["tokens_right"] == 3.0 and s["last"]["A"]["judged"] == 54
    assert s["last"]["B"]["own_codes_right"] == {1: 0.0, 25: 50.0} and s["last"]["A"]["by_form"] == {"F2": 1.0, "F3": 2.0}
    assert s["best_B"] == {"step": 900, "A": 3.0, "B": 2.5, "A_exact": 0, "B_exact": 1}
    assert [t["step"] for t in s["exams"]] == [0, 300, 900] and s["n_exams"] == 2
    assert s["yard"] == {"writer_of_record": 21.19, "codebook_own": 99.13} and s["end"] is None


def test_a_finished_b_run_takes_its_end_from_summary_json(tmp_path):
    run = write_e2e(tmp_path)
    (run / "args.json").unlink()                       # a folder without args.json is still read
    (run / "summary.json").write_text(json.dumps({"steps_planned": 1040, "steps_run": 1040, "seconds": 3300.0, "taught_s": 3100.0,
                                                  "pace_s_per_step": 3.1, "peak_gb": 9.9, "parameters": 80347136, "dropped_cost": 0.68,
                                                  "last_train_loss": 5.8}))
    s = P.e2e_summary(run)
    assert s["state"] == "finished" and s["steps"] == {"planned": 1040, "run": 1040} and s["args"] == {}
    assert s["end"]["seconds"] == 3300.0 and s["end"]["parameters"] == 80347136 and s["end"]["dropped_cost"] == 0.68


def test_the_e2e_flag_prints_the_final_exam_the_best_reading_and_the_last_two_exams(tmp_path, capsys):
    run = write_e2e(tmp_path)
    assert P.main(["--e2e", str(run), "--exams", "2"]) == 0
    page = capsys.readouterr().out
    assert "final exam, step 900" in page and "judge holes: 2.5 of 100 tokens right, 1 of 48 exact (blind 0.03)" in page
    assert "best on the judge holes: 2.5 of 100 at step 900" in page
    assert "exam lessons by form: F2 1.0, F3 2.0 of 100" in page and "judge holes by language: c 0.5, rust 1.5 of 100" in page
    assert "own codes right by level, the judge holes: 1: 0.0, 25: 50.0" in page
    assert "step 300:" in page and "step 0:" not in page, "--exams 2 lists the last two exams"
    assert P.main(["--e2e", str(run), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["best_B"]["step"] == 900


def test_e2e_page_lists_the_final_exam_once_when_exams_jsonl_already_holds_it(tmp_path, capsys):
    """The run writes its final exam into exams.jsonl as well as into exam_final.json. Catches: the same exam
    listed twice on the page (seen 12 Dec 16:02 on b2: step 1046 twice)."""
    run = write_e2e(tmp_path)
    final = json.loads((run / "exam_final.json").read_text())
    with (run / "exams.jsonl").open("a") as f:
        f.write(json.dumps(final) + "\n")
    s = P.e2e_summary(run)
    assert [t["step"] for t in s["exams"]] == [0, 300, 900] and s["last"]["step"] == 900
    assert P.main(["--e2e", str(run)]) == 0
    assert capsys.readouterr().out.count("step 900:") == 1


def test_the_tool_s_nesting_is_what_it_was_before_the_kind_log():
    """The kind reading added no loop inside a loop and no branch inside a branch: 2 and 6, as on 11 December
    before it (commit 5c46779)."""
    assert nesting((ROOT / "scripts" / "codec_v2_progress.py").read_text()) == {"for": 2, "if": 6}


PRINTER_GYM = """[[phases]]
name = "sketch-clean"
why = "one day"
max_steps = 42500
[phases.set]
"signals.ce_codes.top_level" = 32
[[phases]]
name = "sketch-paper"
why = "two days"
max_steps = 84500
[phases.set]
"signals.ce_codes.top_level" = 32
[[phases]]
name = "whole-paper"
why = "four days"
max_steps = 51500
[phases.set]
"signals.ce_codes.top_level" = 48
"""


def write_printer(tmp_path, needles=None):
    """A printer run as scripts/writer_exp/printer_train.py writes it: a row at birth (no pace), then one every 100
    steps, the needle 1.25, 1.5, ... of 100 unless needles are given; the trainer's own stamped line in run.log
    for every window, 189 s apart (176.4 s of training, the exam and the checkpoint after it). The gym file holds
    the week's three phases: 42,500 steps on levels 1 to 32, 84,500 on 1 to 32, 51,500 on 1 to 48."""
    run = tmp_path / "week"
    run.mkdir(parents=True)
    (run / "gym.toml").write_text(PRINTER_GYM)
    (run / "args.json").write_text(json.dumps({"steps": 181500, "pages": 8, "window": 100, "exam_every": 100, "save_every": 5,
                                               "gym_config": str(run / "gym.toml")}))
    vals = needles or [1.0 + 0.25 * i for i in range(1, 13)]
    rows = [{"step": 0, "gym_phase_index": 0, "asked_top_level": 32, "sketch_codes_right_percent": 0.45, "hole_tokens_right_percent": 1.278}]
    t0 = datetime.strptime("2026-12-13 00:42:13", "%Y-%m-%d %H:%M:%S")
    lines = []
    for i, v in enumerate(vals, 1):
        rows.append({"step": 100 * i, "gym_phase_index": 0, "asked_top_level": 32, "sketch_codes_right_percent": v,
                     "hole_tokens_right_percent": 2.0 + 0.1 * i, "pages_a_second": 4.5, "window_seconds": 176.4,
                     "train_loss_codes_nats": 6.5 - 0.01 * i, "level_32_codes_right_percent": 2.0, "level_48_codes_right_percent": 50.0})
        at = t0 + timedelta(seconds=189 * (i - 1))
        lines.append(f"=== [{at:%Y-%m-%d %H:%M:%S} IST] GATEWAY run=week: step {100 * i}: 4.5 pages a second, phase 0, the needle {v}")
    (run / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (run / "run.log").write_text("".join(line + "\n" for line in lines))
    (run / "gym_changes.jsonl").write_text(json.dumps({"step": 0, "origin": "phase:sketch-clean", "accepted": True, "reasons": [],
                                                       "changes": ["corruption.hi: 0.9 -> 0.1"]}) + "\n")
    return run


def test_the_printer_page_reads_the_papers_judge_when_the_rows_carry_it_and_none_when_they_do_not(tmp_path):
    """The paper's judge on the printer page (14 December 2026): ROUGE-L of the spelled hole with its best and where,
    the spelled text's perplexity and the true text's own, from the exam rows. A run that never measured them reads
    none, never a zero."""
    run = write_printer(tmp_path)
    assert P.printer_summary(run)["judge"] == {"rouge_l": None, "rouge_l_best": None, "rouge_l_best_step": None,
                                               "text_ppl": None, "truth_ppl": None}
    rows = P.read_jsonl(run / "rows.jsonl")
    k = 0
    for r in rows:
        if r.get("sketch_codes_right_percent") is not None:
            r["hole_rouge_l_percent"], r["hole_text_ppl"], r["truth_text_ppl"] = 2.0 + 0.5 * k, 9.0 - 0.5 * k, 5.5
            k += 1
    (run / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert P.printer_summary(run)["judge"] == {"rouge_l": 8.0, "rouge_l_best": 8.0, "rouge_l_best_step": 1200,
                                               "text_ppl": 3.0, "truth_ppl": 5.5}


def test_the_printer_page_reads_the_models_grade_and_none_before_the_first_one(tmp_path):
    """The model's grade on the printer page (15 December 2026, the owner's "do it like that"): from grades.jsonl, a
    hole a line; the last exam graded whole, its best and where, the truth's own grade, the dollars over every line,
    the incomplete ones included. An unreadable answer is not a zero in the mean. No grades: none, never a zero."""
    run = write_printer(tmp_path)
    none = {"step": None, "score": None, "valid": None, "fits": None, "holes": None, "best": None, "best_step": None,
            "truth_score": None, "dollars": 0.0, "n_exams": 0}
    assert P.printer_summary(run)["model_grade"] == none

    def hole(step, score, valid, fits, read=True, cal=False, done=True, dollars=0.001):
        return {"step": step, "hole": 0, "calibration": cal, "scored": read, "valid_code": valid, "fits": fits, "score": score,
                "why": "", "tokens_in": 1600, "tokens_out": 80, "dollars": dollars, "complete": done}
    rows = [hole(0, 9, 1, 1, cal=True), hole(50, 8, 1, 1), hole(50, 4, 0, 0), hole(50, 0, 0, 0, read=False),
            hole(100, 2, 0, 1), hole(100, 2, 0, 0), hole(150, 5, 1, 0, done=False, dollars=0.01)]
    (run / "grades.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert P.printer_summary(run)["model_grade"] == {"step": 100, "score": 2.0, "valid": 0, "fits": 1, "holes": 2, "read": 2,
                                                     "best": 6.0, "best_step": 50, "truth_score": 9.0, "dollars": 0.016, "n_exams": 2}
    rows = rows[:1]                                                 # only the calibration: spelled still none
    (run / "grades.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert P.printer_summary(run)["model_grade"] == {**none, "truth_score": 9.0, "dollars": 0.001}


def test_the_printer_page_reads_a_live_run_its_plan_its_needle_and_its_road(tmp_path):
    """Every number against what the fake run holds: the plan ends at 178,500 (42,500 + 84,500 + 51,500), the run
    is 1,200 steps into the first phase; the needle rose 2.5 over the last ten exams and sits on the floor; the
    pace is 1.89 s a step, the exam's seconds included (the rows alone would say 1.76)."""
    s = P.printer_summary(write_printer(tmp_path), exams=3)
    assert s["kind"] == "printer" and s["state"] == "running" and s["stop"] is None and s["end"] is None
    assert s["steps"] == {"ceiling": 181500, "planned": 178500, "run": 1200, "percent": 0.67}
    assert s["phase"] == {"index": 0, "name": "sketch-clean", "of": 3, "budget": 42500, "step_in_phase": 1200, "left": 41300,
                          "top_level": 32}
    assert s["lesson_top_level"] == 32 and s["levels"] == 48
    n = s["needle"]
    assert (n["last"], n["at_step"], n["best"], n["best_step"], n["moved"]) == (4.0, 1200, 4.0, 1200, 2.5)
    assert n["flat"] is False and n["on_floor"] is True and n["bar"] == 80.0
    assert s["hole_tokens"] == pytest.approx(3.2) and s["loss"] == pytest.approx(6.38)
    assert s["by_level"] == {"coarse_1_32": 2.0, "fine_33_48": 50.0}
    assert s["pace"]["seconds_a_step"] == pytest.approx(1.89) and s["pace"]["window_seconds"] == pytest.approx(189.0)
    assert s["pace"]["pages_a_second"] == 4.5 and s["pace"]["windows"] == 12
    assert s["road"] == {"phase_left": 41300, "phase_hours": 21.68, "steps_after": 136000, "days_at_this_pace": 3.88}
    assert s["stale_hours"] is None and s["beams"] == [] and s["changes"] == {"accepted": 1, "refused": 0}
    assert [e["step"] for e in s["exams"]] == [1000, 1100, 1200] and s["n_exams"] == 13
    assert len(s["flags"]) == 1 and "on the floor" in s["flags"][0]


def test_a_printer_page_reads_the_clock_from_the_trainer_s_own_lines_and_the_later_launch_wins(tmp_path):
    """A row carries no clock, and its window_seconds is training alone (176.4 of the window's 189): the pace is
    read from the stamped lines in run.log, the exam's and the checkpoint's seconds included; and after a
    relaunch the later line for a step is the one that counts."""
    run = write_printer(tmp_path)
    with (run / "run.log").open("a") as f:
        f.write("=== [2026-12-13 01:13:53 IST] GATEWAY run=week: step 1200: 4.4 pages a second\n")
    s = P.printer_summary(run)
    assert s["pace"]["seconds_a_step"] == pytest.approx((1900 - 378) / 900)      # 01:13:53 is 1,900 s after the first stamp
    assert s["pace"]["window_seconds"] == pytest.approx((1900 - 378) / 9)


def test_a_relaunch_s_dead_minutes_are_never_read_as_training_time(tmp_path):
    """The night of 13 Dec, as it happened: the run was cut just after step 600 and came back 25 minutes later.
    The clock counts only the lines after the last launch banner, so the pace is that of the windows the
    relaunched run wrote (1.9 s a step) and never the gap; with one stamped window after the banner the pace is
    not read, and the hours ahead with it."""
    run = write_printer(tmp_path, needles=[1.0 + 0.25 * i for i in range(1, 7)])            # steps 100 to 600
    rows = [json.loads(x) for x in (run / "rows.jsonl").read_text().splitlines()]
    rows.append(dict(rows[-1], step=700, sketch_codes_right_percent=1.39))
    rows.append(dict(rows[-1], step=800, sketch_codes_right_percent=0.97))
    (run / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    banner = "=== 2026-12-13 01:22:56 launch\n"
    resumed = "=== [2026-12-13 01:23:05 IST] GATEWAY run=week: resumed from /x/checkpoint.pt: step 600, phase 0\n"
    seven = "=== [2026-12-13 01:26:47 IST] GATEWAY run=week: step 700: 4.3 pages a second, phase 0, the needle 1.39\n"
    eight = "=== [2026-12-13 01:29:53 IST] GATEWAY run=week: step 800: 4.6 pages a second, phase 0, the needle 0.97\n"
    with (run / "run.log").open("a") as f:
        f.write(banner + resumed + seven + eight)
    s = P.printer_summary(run)
    assert s["pace"]["seconds_a_step"] == pytest.approx(1.86) and s["pace"]["windows"] == 2
    assert s["road"]["phase_hours"] == pytest.approx(round(41700 * 1.86 / 3600, 2))
    (run / "run.log").write_text(banner + resumed + seven)                                   # one window after the relaunch
    s = P.printer_summary(run)
    assert s["pace"] == {"seconds_a_step": None, "window_seconds": None, "windows": 1, "pages_a_second": 4.5}
    assert s["road"]["phase_hours"] is None and s["road"]["days_at_this_pace"] is None


def test_a_flat_needle_and_a_stuck_run_are_flagged_and_a_rising_one_is_not(tmp_path):
    flat = P.printer_summary(write_printer(tmp_path, needles=[12.0] * 12))
    assert flat["needle"]["flat"] is True and flat["needle"]["moved"] == 0.0 and flat["needle"]["on_floor"] is False
    assert flat["flags"] == ["the needle has not moved over the last 10 exams"]
    rising = P.printer_summary(write_printer(tmp_path / "rising", needles=[10 + 0.25 * i for i in range(1, 13)]))
    assert rising["flags"] == [] and rising["stale_hours"] is None
    stuck = write_printer(tmp_path / "stuck", needles=[10 + 0.25 * i for i in range(1, 13)])
    old = time.time() - 7200
    os.utime(stuck / "rows.jsonl", (old, old))
    s = P.printer_summary(stuck)
    assert s["stale_hours"] == pytest.approx(2.0, abs=0.02)
    assert s["flags"] == [f"the last row is {s['stale_hours']} hours old: the run is stopped or stuck"]


def test_a_printer_run_that_stopped_itself_is_read_as_stopped_with_its_reason_first(tmp_path):
    run = write_printer(tmp_path, needles=[12.0] * 12)
    (run / "STOP_REASON.txt").write_text("beam sketch_not_rising: The sketch is not learning\n")
    s = P.printer_summary(run)
    assert s["state"] == "stopped" and s["stop"] == "beam sketch_not_rising: The sketch is not learning"
    assert s["flags"][0] == "stopped by itself: beam sketch_not_rising: The sketch is not learning"


def test_a_finished_printer_run_takes_its_end_from_summary_json(tmp_path):
    run = write_printer(tmp_path, needles=[10 + 0.25 * i for i in range(1, 13)])
    (run / "summary.json").write_text(json.dumps({"steps_run": 1200, "examples_seen": 9600, "pages_a_second": 4.4, "seconds": 2400.0,
                                                  "phase": "sketch-clean", "parameters": 85581360, "compiled": "on"}))
    s = P.printer_summary(run)
    assert s["state"] == "finished" and s["flags"] == []
    assert s["end"] == {"steps_run": 1200, "examples_seen": 9600, "pages_a_second": 4.4, "seconds": 2400.0, "phase": "sketch-clean",
                        "parameters": 85581360, "compiled": "on"}


def test_a_printer_run_whose_plan_and_log_cannot_be_read_shows_none_never_a_zero(tmp_path, capsys):
    run = write_printer(tmp_path)
    (run / "gym.toml").unlink()
    (run / "run.log").unlink()
    s = P.printer_summary(run)
    assert s["state"] == "running" and s["phase"]["name"] is None and s["phase"]["budget"] is None
    assert s["steps"] == {"ceiling": 181500, "planned": None, "run": 1200, "percent": None}
    assert s["pace"] == {"pages_a_second": 4.5, "seconds_a_step": None, "window_seconds": None, "windows": 0}
    assert s["road"] == {"phase_left": None, "phase_hours": None, "steps_after": None, "days_at_this_pace": None}
    assert P.main(["--printer", str(run)]) == 0 and "not read" in capsys.readouterr().out


def test_the_printer_flag_prints_the_page_and_the_json(tmp_path, capsys):
    run = write_printer(tmp_path)
    assert P.main(["--printer", str(run), "--exams", "3"]) == 0
    page = capsys.readouterr().out
    assert "PRINTER RUN week: running" in page
    assert "now: step 1,200 of 178,500 planned (0.67 percent; the ceiling 181,500)" in page
    assert "phase 1 of 3 (sketch-clean): 1,200 steps into its 42,500" in page
    assert "the lesson asks levels 1 to 32 of 48: B, the sketch alone" in page
    assert "the needle: 4.0 of 100 coarse codes right at step 1,200" in page and "the bar is 80" in page
    assert "over the last 10 exams it moved 2.5" in page
    assert "1.89 s a step" in page and "a window of 100 updates 189.0 s" in page
    assert "this phase has 41,300 steps left, about 21.68 hours at this pace; 136,000 steps stand after it" in page
    assert "  step 1,000: needle 3.5, the hole's tokens 3.0" in page and "step 900:" not in page
    assert P.main(["--printer", str(run), "--json"]) == 0
    j = json.loads(capsys.readouterr().out)
    assert j["needle"]["last"] == 4.0 and j["pace"]["seconds_a_step"] == pytest.approx(1.89)
    rows = [json.loads(line) for line in (run / "rows.jsonl").read_text().splitlines()]
    rows[-1]["asked_top_level"] = 48                         # A, switched by the plan: the page says which
    (run / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert P.main(["--printer", str(run)]) == 0
    assert "the lesson asks levels 1 to 48 of 48: A, every level" in capsys.readouterr().out


def level_rows(series: dict) -> list:
    """Exam rows 100 steps apart: the needle 2.5 throughout and one line a level."""
    return [{"step": 100 * i, "sketch_codes_right_percent": 2.5, "hole_tokens_right_percent": 2.0,
             **{f"level_{k}_codes_right_percent": v[i] for k, v in series.items()}} for i in range(12)]


def test_a_level_moves_only_when_its_change_beats_what_its_own_wandering_would_drift():
    """The owner, 13 Dec: some levels up, some middle ones down: progress or noise? Level 1 rises a point an
    exam (up); level 2 wanders two points either way and ends on a jump of four (flat: the change of its typical
    value is half a point, under its bar); level 3 falls a point an exam (down); level 4 never
    changes (flat, and nothing divides by zero)."""
    wander = [10, 12, 10, 12, 10, 12, 10, 12, 10, 12, 10, 14]
    t = P.level_trends(level_rows({1: [10 + i for i in range(12)], 2: wander, 3: [20 - i for i in range(12)], 4: [7.0] * 12}), exams=12)
    assert t["exams"] == 12 and (t["from_step"], t["to_step"]) == (0, 1100)
    assert [t["levels"][k]["verdict"] for k in (1, 2, 3, 4)] == ["up", "flat", "down", "flat"]
    assert (t["up"], t["down"], t["flat"]) == ([1], [3], [2, 4])
    assert t["levels"][1]["change"] == 11.0 and t["levels"][1]["net"] == 8.0 and t["levels"][1]["first"] == 10.0
    assert t["levels"][1]["last"] == 21.0 and t["levels"][1]["bar"] == 1.5
    assert t["levels"][2]["change"] == 4.0 and t["levels"][2]["net"] == 0.5 and t["levels"][2]["wobble"] == pytest.approx(1.595, abs=0.001)
    assert t["levels"][4]["change"] == 0.0 and t["levels"][4]["net"] == 0.0 and t["levels"][4]["wobble"] == 0.0 and t["levels"][4]["bar"] == 0.0


def test_a_level_that_walks_is_held_to_a_wider_bar_than_one_that_merely_jitters():
    """The persistence of a level is read from what a straight line through it leaves over: a slow wave keeps most
    of it (a wide bar); an alternation keeps none, and the reading is never negative and never above 0.9. How many
    codes a level rests on is read from the smallest step its reading ever took: 6.25 points is one code in 16; a
    step too fine to tell from the rounding (under a fifth of a point) is not read."""
    assert P._persist([0, 1, 2, 1, 0, -1, -2, -1, 0, 1, 2, 1]) > 0.3
    assert P._persist([1, -1, 1, -1, 1, -1, 1, -1]) == 0.0
    assert P._persist([0, 0, 0, 0, 0, 0]) == 0.0
    assert P._level_codes([18.75, 12.5, 25.0, 6.25, 18.75]) == 16
    assert P._level_codes([50.0, 50.0]) is None and P._level_codes([2.0, 2.47, 2.53, 3.1]) is None


def test_an_arch_is_flat_where_the_same_shift_in_a_jittering_level_would_be_a_move():
    """An arch: up fast, then walking slowly back. Its typical value moved 2.5, which is over the bar a merely
    jittering level would get (three times its wobble by the square root of two over four); but a level that walks
    is held to a wider bar, and under that bar the arch is flat."""
    arch = [10, 12, 14, 16, 18, 20, 19, 18, 17, 16, 15, 14]
    v = P._level_verdict(arch, arch)
    assert v["net"] == 2.5 and v["wobble"] == pytest.approx(1.087, abs=0.001)
    assert v["bar"] > 3.0 * v["wobble"] * (2.0 / 4) ** 0.5 and v["verdict"] == "flat"


def test_a_level_with_too_few_exams_is_not_read_and_the_window_says_how_many_it_got():
    """Four exams are the least a level can be judged on. Fewer: not read, and in no list. No exam rows at all:
    an empty reading whose count says zero, never a guess."""
    rows = level_rows({5: [10 + i for i in range(12)]})
    short = P.level_trends(rows, exams=3)
    assert short["exams"] == 3 and short["levels"][5]["verdict"] == "not read"
    assert (short["up"], short["down"], short["flat"]) == ([], [], [])
    assert P.level_trends([], exams=12) == {"exams": 0, "from_step": None, "to_step": None, "levels": {}, "up": [], "down": [], "flat": []}
    assert P.level_trends(rows, exams=0)["exams"] == 0


def test_the_levels_flag_prints_each_level_s_verdict_on_the_page_and_in_the_json(tmp_path, capsys):
    """--levels N on the printer page: the two levels the fake run carries never move, so both are flat; the page
    says over how many exams it read them; without --printer the flag is refused."""
    run = write_printer(tmp_path)
    assert P.main(["--printer", str(run), "--exams", "2", "--levels", "5"]) == 0
    page = capsys.readouterr().out
    assert "levels over the last 5 exams (step 800 to 1,200): 2 read, 0 up, 0 down, 2 flat" in page
    assert "  flat: levels 32, 48" in page
    assert P.main(["--printer", str(run), "--levels", "5", "--json"]) == 0
    j = json.loads(capsys.readouterr().out)
    assert j["levels_trend"]["flat"] == [32, 48] and j["levels_trend"]["exams"] == 5
    with pytest.raises(SystemExit) as refused:
        P.main(["--levels", "5"])
    assert refused.value.code == 2 and "--levels goes with --printer" in capsys.readouterr().err


def test_the_levels_as_a_picture_is_one_drawing_with_a_panel_a_level(tmp_path, capsys):
    """--levels-plot writes one drawing: a panel a level, each stamped with its verdict and, where it is known, how
    many codes the level rests on; two marks show the typical value at each end of the window. The page says where
    it wrote. Without --levels the flag is refused."""
    rows = level_rows({1: [10 + i for i in range(12)], 2: [7.0] * 12})
    drawing = P.levels_svg(P.level_trends(rows, exams=12, keep=True))
    assert drawing.startswith("<svg") and drawing.rstrip().endswith("</svg>") and drawing.count('class="panel"') == 2
    assert drawing.count(">UP<") == 1 and drawing.count(">FLAT<") == 1 and ">DOWN<" not in drawing
    run = write_printer(tmp_path)
    out = tmp_path / "levels.svg"
    assert P.main(["--printer", str(run), "--levels", "5", "--levels-plot", str(out)]) == 0
    assert out.read_text().count('class="panel"') == 2
    assert f"the levels as a picture: {out}" in capsys.readouterr().err
    with pytest.raises(SystemExit) as refused:
        P.main(["--printer", str(run), "--levels-plot", str(out)])
    assert refused.value.code == 2 and "--levels-plot goes with --levels" in capsys.readouterr().err
