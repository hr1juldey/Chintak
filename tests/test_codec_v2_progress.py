"""The progress reader (owner's standing tool, 6 December 2026). A fake run with a known trend is written to disk and
every number is checked against what was written, so each test can fail. The mutation run (the trend comparing a
bucket with itself) fails the third test; a segment splitter that ignores the uptime clock fails the fourth."""
import json

from scripts import codec_v2_progress as P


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
