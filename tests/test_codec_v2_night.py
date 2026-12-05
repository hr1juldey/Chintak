"""Tests for scripts/codec_v2_night.py, the unattended night supervisor. The pure decisions only: the stages
themselves touch the card and the live run and are exercised by the real night."""
import json
from datetime import datetime

from scripts import codec_v2_night as N
from scripts import codec_v2_train as T


def test_the_deadline_is_always_the_next_0515():
    assert N.seconds_to_deadline(datetime(2026, 12, 5, 23, 0)) == 6.25 * 3600
    assert N.seconds_to_deadline(datetime(2026, 12, 6, 4, 0)) == 1.25 * 3600
    assert N.seconds_to_deadline(datetime(2026, 12, 6, 5, 14)) == 60
    assert N.seconds_to_deadline(datetime(2026, 12, 6, 5, 16)) == 24 * 3600 - 60, "past it, the next day's deadline"


def _write(base, arm, updates=130):
    exam = {"eval/token_acc_python": 86.0, "eval/token_acc_c": 84.0, "eval/token_acc_rust": 89.0}
    probe = {l: {"vq_like": 0.82, "cosine": 0.87, "phantom_gap": 4.0} for l in N.LANGS}
    (base / arm).mkdir(parents=True)
    (base / arm / "summary.json").write_text(json.dumps(
        {"arm": arm, "updates": updates, "commit_value": 8.0, "exam_before": exam, "exam_after": exam,
         "probe_before": probe, "probe_after": probe}))


def test_an_arm_counts_as_done_only_with_a_real_summary(tmp_path):
    _write(tmp_path, "control")
    _write(tmp_path, "freeze", updates=0)
    (tmp_path / "commit").mkdir()
    (tmp_path / "commit" / "summary.json").write_text("{not json")
    assert N.arm_summary("control", tmp_path)["updates"] == 130
    assert N.arm_summary("freeze", tmp_path) is None, "zero updates is not an arm"
    assert N.arm_summary("commit", tmp_path) is None, "a broken file is not an arm"
    assert N.arm_summary("nothing", tmp_path) is None


def test_the_winner_becomes_a_file_the_trainer_accepts(tmp_path):
    assert N.overrides_for({"winner": "none"}, None) is None
    assert N.overrides_for({"winner": "freeze"}, None) == {"freeze_upstream": True}
    assert N.overrides_for({"winner": "commit"}, {"commit_value": 8.0}) == {"commit": 8.0}
    assert N.overrides_for({"winner": "commit"}, None) == {"commit": 8.0}, "no summary: the pre-registered value"
    for winner in ("commit", "freeze"):
        p = tmp_path / "overrides.json"
        p.write_text(json.dumps(N.overrides_for({"winner": winner}, None)))
        assert T.load_overrides(p) == json.loads(p.read_text()), "the trainer must accept what the supervisor writes"


def test_decision_and_file_from_real_summary_files(tmp_path):
    _write(tmp_path, "control")
    from scripts import codec_v2_ab as AB
    d = AB.decide({arm: s for arm in N.ARMS if (s := N.arm_summary(arm, tmp_path))})
    assert d["winner"] == "none", "a control with no drift reproduces nothing: nothing is applied"
    assert N.overrides_for(d, N.arm_summary("commit", tmp_path)) is None


def test_the_watchdog_starts_the_supervisor_whenever_the_night_is_on_and_it_is_down():
    assert N.watchdog_starts(True, False) is True
    assert N.watchdog_starts(True, True) is False
    assert N.watchdog_starts(False, False) is False
    assert N.watchdog_starts(False, True) is False


def test_the_report_names_the_winner_the_arms_and_the_live_state(tmp_path):
    _write(tmp_path, "control")
    _write(tmp_path, "freeze")
    s = {arm: v for arm in N.ARMS if (v := N.arm_summary(arm, tmp_path))}
    decision = {"winner": "commit", "reason": "commit cut the drift and kept the exam", "arms": {"control": {"dE": 0.1, "dV": 0.008}}}
    text = N.report_text(decision, s, {"commit": 8.0}, {"unit": "active", "stop": False, "step": 106705, "update": 3334, "t": "x"},
                         [], ["commit: too close to the deadline"], "03:00:00")
    lines = text.splitlines()
    assert "Winner: commit" in text and decision["reason"] in text
    assert any(l.startswith("   control") and "130 updates" in l and "86.00->86.00" in l for l in lines)
    assert any(l.startswith("   commit ") and "not run (too close to the deadline)" in l for l in lines)
    assert any("overrides.json:" in l and "8.0" in l for l in lines)
    assert any("unit active   STOP file: no" in l and "step 106705" in l for l in lines)
    assert "   nothing" in lines
    assert all(len(l) < 150 for l in lines), "the owner cannot read wide lines"
    text2 = N.report_text(None, {}, None, {"unit": "inactive", "stop": True}, ["the control ended without a summary"], [], "01:00:00")
    assert "No decision was made" in text2 and "the control ended without a summary" in text2
    assert all("not run" in l for l in text2.splitlines() if l.startswith("   ") and l.split()[0] in N.ARMS)


def test_skipped_reason_is_found_by_arm():
    assert N.skipped_reason("commit", ["freeze: x", "commit: too close to the deadline"]) == "too close to the deadline"
    assert N.skipped_reason("control", ["commit: too close to the deadline"]) == ""
