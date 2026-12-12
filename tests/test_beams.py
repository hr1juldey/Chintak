"""The beams: each fires on its rule, walks the owner's ladder, and says what to fix."""
from scripts.writer_exp.beams import judge

CFG = {"beams": {
    "sketch_not_rising": {"rule": "flat", "metric": "sketch_codes_right_percent", "windows": 3,
                          "tolerance": 0.5, "message": "The sketch is not learning."},
    "late_signal_flat": {"rule": "flat", "metric": "train_loss_reward_nats", "windows": 2,
                         "tolerance": 10.0, "percent": True, "message": "A late signal is not being learned."},
    "old_writer_gate": {"rule": "below", "metric": "sketch_codes_right_percent", "bar": 5.0,
                        "after_step": 1000, "then": "stop", "tell_for": 0, "tell_again": 0,
                        "message": "It did not pass the old writer."},
    "loss_nan": {"rule": "nan", "then": "stop", "tell_for": 0, "tell_again": 0,
                 "message": "A reading is not a number."},
}}

LADDER = {"beams": {"b": {"rule": "flat", "metric": "m", "windows": 2, "tolerance": 0.5, "then": "stop",
                          "tell_for": 2, "watch_after": 1, "tell_again": 2, "message": "x",
                          "cascade": [{"set": "optim.lr_scale", "to": 2.0, "note": "double"},
                                       {"set": "signals.ce_codes.weight", "to": 2.0, "note": "heavier"}]}}}


def rows(sketch, reward=None):
    reward = reward or [9.0] * len(sketch)
    return [{"step": 100 * (i + 1), "sketch_codes_right_percent": s, "train_loss_reward_nats": r}
            for i, (s, r) in enumerate(zip(sketch, reward))]


def fired(cfg, rs):
    return [e["beam"] for e in judge(cfg, rs)]


def test_flat_fires_only_when_the_needle_stands_still():
    assert "sketch_not_rising" in fired(CFG, rows([5.0, 5.2, 5.1]))
    assert "sketch_not_rising" not in fired(CFG, rows([5.0, 6.0, 7.0]))
    assert "sketch_not_rising" not in fired(CFG, rows([5.0, 5.1]))       # two windows are not three


def test_a_late_signal_is_judged_in_percent():
    assert "late_signal_flat" in fired(CFG, rows([5.0, 6.0], reward=[10.0, 9.5]))
    assert "late_signal_flat" not in fired(CFG, rows([5.0, 6.0], reward=[10.0, 8.0]))


def test_a_gate_waits_for_its_step_and_stops_at_once():
    assert "old_writer_gate" not in fired(CFG, rows([4.0] * 9))
    hits = [e for e in judge(CFG, rows([4.0] * 11)) if e["beam"] == "old_writer_gate"]
    assert hits and hits[0]["then"] == "stop" and hits[0]["step"] == 1100


def test_a_number_that_is_not_a_number_stops():
    bad = rows([5.0])
    bad[0]["train_loss_reward_nats"] = float("nan")
    assert [e["then"] for e in judge(CFG, bad) if e["beam"] == "loss_nan"] == ["stop"]


def test_every_event_says_what_to_fix():
    for e in judge(CFG, rows([5.0, 5.1, 5.05])):
        assert e["message"] and e["reading"] and e["step"] == 300


def test_no_rows_no_events():
    assert judge(CFG, []) == []


def test_the_ladder_tells_then_fixes_then_tells_again_then_stops():
    state, seen, fixes, hist = {}, [], [], []
    for w in range(1, 11):
        hist.append({"step": w, "m": 5.0})
        for ev in judge(LADDER, hist, state):
            seen.append(ev["then"])
            if ev["then"] == "apply":
                fixes.append(ev["fix"]["set"])
    assert seen == ["notify", "notify", "apply", "notify", "apply", "notify", "notify", "notify", "stop"]
    assert fixes == ["optim.lr_scale", "signals.ce_codes.weight"]


def test_a_beam_that_may_not_stop_never_stops():
    cfg = {"beams": {"t": {"rule": "nan", "then": "notify", "message": "x", "tell_for": 0, "tell_again": 0}}}
    assert {e["then"] for e in judge(cfg, [{"step": 1, "a": float("nan")}])} == {"notify"}


def test_a_quiet_window_starts_the_ladder_over():
    state, hist = {}, []
    for w in range(1, 5):
        hist.append({"step": w, "m": 5.0})
        judge(LADDER, hist, state)                                    # f reaches 3: fix 1 was applied
    hist.append({"step": 5, "m": 9.0})
    judge(LADDER, hist, state)                                        # it moved: quiet
    hist.append({"step": 6, "m": 9.0})
    ev = judge(LADDER, hist, state)
    assert ev[0]["then"] == "notify" and ev[0]["note"] == "telling, window 1 of 2"
