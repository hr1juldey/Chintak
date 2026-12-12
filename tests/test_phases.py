"""The phases of the training (the owner, 12 Dec): each a harder form of the same lesson, each with a gate
written before it runs, entering through the same door as a hand edit."""
import math
from pathlib import Path

from scripts.writer_exp import live_config as LC
from scripts.writer_exp import phases as PH

ROOT = Path(__file__).resolve().parents[1]
_TEXT = (ROOT / "configs" / "gym.example.toml").read_text()
_HEAD, _PLAIN_BLOCK, _REST = _TEXT.split("[[phases]]\n")           # the example's own two phases are taken out:
BASE = _HEAD + _REST[_REST.index("[optim]"):]                      # these tests bring their own
METRIC = "sketch_codes_right_percent"
PHASE = {"name": "plain", "max_steps": 500,
         "gate": {"metric": METRIC, "windows": 4, "tolerance": 0.5, "above": 6.0, "min_steps": 400}}
PLAIN = """
[[phases]]
name = "plain"
max_steps = 10
[phases.set]
"corruption.hi" = 0.1
[phases.gate]
metric = "sketch_codes_right_percent"
windows = 2
"""
NEAR = """
[[phases]]
name = "near-miss"
max_steps = 10
[phases.set]
"corruption.hi" = 0.9
"signals.ce_codes.weight" = 0.5
[phases.gate]
metric = "sketch_codes_right_percent"
windows = 2
"""


def rows(values, start=1000):
    return [{"step": start + 100 * i, METRIC: v} for i, v in enumerate(values)]


def write(tmp_path, text):
    p = tmp_path / "gym.toml"
    p.write_text(text)
    return p


def test_a_phase_waits_for_its_least_steps_and_its_windows():
    due = PH.due
    assert due(PHASE, rows([7, 9, 12, 15]), step=1000, phase_start=1000) == ("wait", "the phase has run 0 of its least 400 steps")
    assert due(PHASE, rows([7, 9, 12, 15, 15])[-3:], step=1400, phase_start=1000) == ("wait", "3 windows of 4 with a reading")
    assert due(PHASE, rows([7, 9, 12, 15]), step=1400, phase_start=1000) == ("wait", "the needle is still rising: 15, moved 8 in 4 windows")


def test_a_phase_ends_when_the_needle_stood_still_above_its_floor():
    assert PH.due(PHASE, rows([12.02, 12.0, 12.01, 12.0]), step=1400, phase_start=1000) == (
        "flat", "the needle stood still: 12, moved 0.02 in 4 windows, above 6")


def test_a_needle_on_its_floor_is_never_a_pass():
    why = PH.due(PHASE, rows([5.1, 5.0, 5.05, 5.0]), step=1400, phase_start=1000)
    assert why == ("floor", "the needle sits on its floor: 5, the gate asks above 6. The alarms' business, not a pass")


def test_the_budget_ends_a_phase_and_a_number_that_is_not_one_holds_it():
    assert PH.due(PHASE, rows([7, 9, 12, 15]), step=1500, phase_start=1000) == ("budget", "the phase's budget is spent: 500 steps")
    assert PH.due(PHASE, rows([7, math.nan, 3, 4]), step=1400, phase_start=1000) == ("wait", "a reading is not a number")


def test_a_phase_enters_through_the_same_door_and_keeps_the_file_as_its_truth(tmp_path):
    p = write(tmp_path, BASE + PLAIN + NEAR)
    gym = LC.Gym(p, run_dir=tmp_path)
    ch = gym.enter_phase("plain")
    assert ch.accepted and ch.diff == ["corruption.hi: 0.9 -> 0.1"] and gym.cfg["corruption"]["hi"] == 0.1
    ch = gym.enter_phase("near-miss")
    assert ch.accepted and gym.cfg["corruption"]["hi"] == 0.9 and gym.cfg["signals"]["ce_codes"]["weight"] == 0.5
    assert gym.enter_phase("plain").diff == [] and [e["phase"] for e in gym.overlay] == ["plain", "near-miss"]
    again = LC.Gym(p, run_dir=tmp_path)                                # a resume keeps what was entered
    assert again.cfg["corruption"]["hi"] == 0.9 and again.overlay == [{"phase": "plain"}, {"phase": "near-miss"}]
    write(tmp_path, (BASE + PLAIN + NEAR).replace('"corruption.hi" = 0.9', '"corruption.hi" = 0.95'))
    ch = again.tick(100, {"step": 100})
    assert ch.accepted and again.cfg["corruption"]["hi"] == 0.95       # the phase's own table, edited, is live


def test_a_hand_edit_an_entered_phase_would_undo_is_refused_and_said(tmp_path):
    p = write(tmp_path, BASE + PLAIN + NEAR)
    gym = LC.Gym(p, run_dir=tmp_path)
    gym.enter_phase("near-miss")
    p.write_text(p.read_text().replace("hi = 0.9", "hi = 0.3", 1))                     # a hand edit of the plain value
    ch = gym.tick(200, {"step": 200})
    assert not ch.accepted
    assert ch.reasons == ["corruption.hi: the file was just edited to 0.3 (before: 0.9), but the entered "
                          "phase 'near-miss' sets it to 0.9: the edit would do nothing. Edit it in the phase's table"]
    assert gym.cfg["corruption"]["hi"] == 0.9                           # the last good one stays


def test_a_phase_taken_out_of_the_file_takes_its_settings_with_it(tmp_path):
    p = write(tmp_path, BASE + PLAIN + NEAR)
    gym = LC.Gym(p, run_dir=tmp_path)
    gym.enter_phase("plain")
    gym.enter_phase("near-miss")
    write(tmp_path, BASE + NEAR)
    ch = gym.tick(300, {"step": 300})
    assert ch.accepted and gym.overlay == [{"phase": "near-miss"}] and gym.cfg["corruption"]["hi"] == 0.9


def test_a_gate_with_an_unknown_key_and_a_phase_that_is_not_there_are_refused(tmp_path):
    cfg, _ = LC.load(write(tmp_path, BASE + PLAIN.replace("windows = 2", "windows = 2\nspeedy = true")))
    assert LC.validate(cfg) == ["phase 1: unknown gate key speedy"]
    gym = LC.Gym(write(tmp_path, BASE + PLAIN), run_dir=tmp_path)
    ch = gym.enter_phase("the job")
    assert not ch.accepted and ch.reasons == ["phase 'the job' is not in the file"]
