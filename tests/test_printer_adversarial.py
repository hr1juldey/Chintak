"""THE CAMPAIGN, ADVERSARIAL. It tries to break a run that nobody is watching: a file broken while the run
trains, a reading that is no number, a knob that would do nothing, an alarm that could never ring, a folder
removed under the run (the plan's Task P11). The rule for every case: the run refuses, or stops, with the
reason in plain words, and the last good settings stay. It never goes on silently, and it never dies in a
traceback a tired hand could have caused."""
import json
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

from scripts.writer_exp import beams as BM
from scripts.writer_exp import live_config as LC
from scripts.writer_exp import phases as PH
from scripts.writer_exp import printer_train as PT
from scripts.writer_exp.metrics_registry import Registry

from tests.test_printer_integration import ENV, PY, ROOT

BASE = """\
[run]
window_steps = 4

[optim]
clip = 1.0

[corruption]
hi = 0.9
lo = 0.1

[data.sources.our_pages]
kind = "local_pages"
enabled = true
weight = 1.0

[beams.sketch_not_rising]
rule = "flat"
metric = "sketch_codes_right_percent"
windows = 6
tolerance = 2.0
percent = true
then = "notify"
message = "the sketch is not rising"
tell_for = 2
watch_after = 1
tell_again = 2
cascade = [
  { set = "optim.lr_scale", to = 2.0, note = "twice the rate" },
  { set = "optim.lr_scale", to = 0.5, note = "half the rate" },
]

[beams.on_the_floor]
rule = "nan"
then = "stop"
message = "the loss is not a number"

[[phases]]
name = "plain"
max_steps = 4

[phases.set]
"corruption.hi" = 0.1
"corruption.lo" = 0.0

[phases.gate]
metric = "sketch_codes_right_percent"
windows = 3
tolerance = 1.0
above = 80.0

[[phases]]
name = "near-miss"
max_steps = 8

[phases.set]
"corruption.hi" = 0.9
"corruption.lo" = 0.1

[phases.gate]
metric = "sketch_codes_right_percent"
windows = 4
tolerance = 2.0
above = 85.0

[walk]
mode = "soft"
"""


def edited(*pairs: tuple[str, str]) -> str:
    """The base file with lines replaced. A line that is not there exactly once edits nothing, and a test
    that edits nothing proves nothing: so it is refused here."""
    text = BASE
    for old, new in pairs:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    return text


def reasons(text: str) -> list[str]:
    """The door's verdict on a file: the config's own reasons and, when it has none, what its plan would do."""
    cfg = tomllib.loads(text)
    return LC.validate(cfg) or LC.plan_problems(cfg)


def gym_at(tmp_path: Path, text: str) -> tuple[Path, Path]:
    run = tmp_path / "run"
    run.mkdir(exist_ok=True)
    path = run / "gym.toml"
    path.write_text(text)
    return path, run


def live(tmp_path: Path, text: str = BASE):
    path, run = gym_at(tmp_path, text)
    return LC.Gym(path, run_dir=run), path, run


def door(tmp_path: Path, text: str, **what) -> str:
    """Why no run may start on this file, in the door's own words."""
    path, run = gym_at(tmp_path, text)
    with pytest.raises(SystemExit) as e:
        LC.Gym(path, run_dir=run, **what)
    return str(e.value)


# ---- the precondition -------------------------------------------------------------------------------------

def test_the_base_file_passes_every_door():
    """Every attack below is the base file with one thing broken. So the base must be clean, or an attack
    would be refused for a reason nobody aimed at."""
    cfg = tomllib.loads(BASE)
    assert LC.validate(cfg) == [] and LC.plan_problems(cfg) == []
    assert PT.unread(cfg) + PT.unread_plan(cfg) == []
    assert PT.unwritten(cfg, PT.example_row(cfg, 48)) == []


# ---- the door at launch -----------------------------------------------------------------------------------

def test_a_window_of_no_steps_and_a_corruption_out_of_its_range_are_refused():
    assert reasons(edited(("window_steps = 4", "window_steps = 0"))) == ["run.window_steps: one or more steps in a window"]
    assert reasons(edited(("hi = 0.9", "hi = 1.2"))) == ["corruption.hi and corruption.lo: each 0 to 1, lo not above hi"]
    assert reasons(edited(("hi = 0.9", "hi = 0.2"), ("lo = 0.1", "lo = 0.8"))) == [
        "corruption.hi and corruption.lo: each 0 to 1, lo not above hi"]


def test_a_word_where_a_number_belongs_is_refused_never_a_crash():
    """A tired hand writes a word where a number belongs. The door must say so. Before this test the door
    itself crashed on most of these, and under a run that crash would have killed the run."""
    for old, new, what in [
        ("window_steps = 4", 'window_steps = "four"', "run.window_steps"),
        ("hi = 0.9", 'hi = "lots"', "corruption.hi"),
        ("clip = 1.0", 'clip = "none"', "optim.clip"),
        ("clip = 1.0", "clip = [1.0]", "optim.clip"),
        ("weight = 1.0", 'weight = "more"', "source our_pages"),
        ("windows = 6", 'windows = "six"', "beam sketch_not_rising"),
        ("windows = 6\ntolerance = 2.0", 'windows = 6\ntolerance = "some"', "beam sketch_not_rising"),
        ("tell_for = 2", 'tell_for = "a while"', "beam sketch_not_rising"),
        ('to = 2.0, note = "twice the rate"', 'to = "fast", note = "twice the rate"', "beam sketch_not_rising: fix 1"),
    ]:
        verdict = reasons(edited((old, new)))
        assert verdict and any(what in x for x in verdict), (what, verdict)


def test_an_optimizer_setting_out_of_its_range_is_refused():
    """A learning rate of zero teaches nothing (it was taken in silence and then ignored); a clip of zero
    zeroes every gradient; a negative scale pushes the wrong way; a temperature of zero killed the exam."""
    for old, new, what in [
        ("clip = 1.0", "clip = 0", "optim.clip"),
        ("clip = 1.0", "clip = -1", "optim.clip"),
        ("clip = 1.0\n", "clip = 1.0\nlr = 0\n", "optim.lr"),
        ("clip = 1.0\n", "clip = 1.0\nlr_scale = -1\n", "optim.lr_scale"),
        ("clip = 1.0\n", "clip = 1.0\nweight_decay = -0.1\n", "optim.weight_decay"),
        ("clip = 1.0\n", "clip = 1.0\nwarmup = -5\n", "optim.warmup"),
        ("clip = 1.0\n", "clip = 1.0\nwarmup = 2.5\n", "optim.warmup"),
        ('mode = "soft"', 'mode = "soft"\ntemperature = 0', "walk.temperature"),
        ("window_steps = 4", "window_steps = -1", "run.window_steps"),
    ]:
        verdict = reasons(edited((old, new)))
        assert verdict and any(what in x for x in verdict), (what, verdict)


def test_a_fix_or_a_phase_may_only_touch_what_can_change_while_the_run_trains():
    twice = '{ set = "optim.lr_scale", to = 2.0, note = "twice the rate" }'
    half = '{ set = "optim.lr_scale", to = 0.5, note = "half the rate" }'
    assert reasons(edited((twice, '{ set = "model.width", to = 1024, note = "a bigger model" }'))) == [
        "beam sketch_not_rising: fix 1: model.width is not a setting of this config"]
    assert reasons(edited((half, '{ set = "frozen.seed", to = 7, note = "other luck" }'))) == [
        "beam sketch_not_rising: fix 2: frozen.seed is not a setting of this config"]
    assert reasons(edited((half, '{ set = "nova.luck", to = 7 }'))) == [
        "beam sketch_not_rising: fix 2: nova.luck is not a setting of this config"]
    assert reasons(edited((half, '{ note = "no set at all" }'))) == [
        "beam sketch_not_rising: fix 2 has no set (the setting it changes)"]
    assert reasons(edited((half, '{ set = "optim.lr_scale", note = "no value" }'))) == [
        "beam sketch_not_rising: fix 2 has no to (its value)"]


def test_what_has_not_happened_yet_is_checked_on_paper_before_the_run(tmp_path):
    """Every fix and every phase, applied to the file on paper, must leave a config the door would take.
    A phase that sets a corruption above one is refused at launch, not on the day it is time to enter it."""
    bad_phase = edited(('"corruption.hi" = 0.1', '"corruption.hi" = 1.5'))
    assert reasons(bad_phase) == ["phase plain, its settings applied: corruption.hi and corruption.lo: each 0 to 1, lo not above hi"]
    assert "phase plain, its settings applied: corruption.hi" in door(tmp_path, bad_phase)
    bad_fix = edited(('to = 2.0, note = "twice the rate"', 'to = -1, note = "the wrong way"'))
    assert reasons(bad_fix) == ["beam sketch_not_rising: fix 1, applied: optim.lr_scale: not negative"]
    new_beam = edited(('"corruption.hi" = 0.1', '"corruption.hi" = 0.1\n"beams.other.message" = "a beam with no rule"'))
    assert reasons(new_beam) == ["phase plain, its settings applied: beam other: rule None is not one of ('flat', 'below', 'above', 'nan', 'missing')",
                                 "phase plain, its settings applied: beam other: no metric to read"]


def test_a_hole_size_that_is_no_hole_is_refused_at_the_door():
    for bad in ("hole_sizes = [0, 64]", "hole_sizes = [64, 4096]", "hole_sizes = []", 'hole_sizes = ["big"]', "hole_sizes = 64"):
        verdict = reasons(edited(("window_steps = 4", "window_steps = 4\n[data.mix]\n" + bad)))
        assert verdict and all("hole_sizes" in x for x in verdict), (bad, verdict)


# ---- the door under the run -------------------------------------------------------------------------------

def test_a_file_broken_while_the_run_trains_is_refused_and_the_last_good_one_stays(tmp_path):
    gym, path, run = live(tmp_path)
    before = json.dumps(gym.cfg, sort_keys=True)
    attacks = [("a table that never closes", lambda p: p.write_text("[optim\n")),
               ("a byte that is no text", lambda p: p.write_bytes(b"clip = 1.0\n\xff\xfe")),
               ("no file at all", lambda p: p.unlink())]
    for name, attack in attacks:
        attack(path)
        change = gym.tick(1, {"step": 1})
        assert change is not None and not change.accepted, name
        assert change.reasons and change.reasons[0].startswith("the file cannot be read: "), (name, change.reasons)
        assert json.dumps(gym.cfg, sort_keys=True) == before and gym.version == 0, name
    path.write_text(edited(("clip = 1.0", "clip = 0.5")))              # mended, and changed: taken
    change = gym.tick(2, {"step": 2})
    assert change.accepted and change.diff == ["optim.clip: 1.0 -> 0.5"] and gym.version == 1


def test_an_edit_the_door_refuses_is_recorded_and_the_run_keeps_its_settings(tmp_path):
    path, run = gym_at(tmp_path, BASE)
    gym = LC.Gym(path, frozen={"seed": 42}, run_dir=run)
    path.write_text(BASE + '\n[frozen]\nseed = 7\n')                  # a restart-only key under a running run
    change = gym.tick(4, {"step": 4})
    assert not change.accepted and change.reasons == ["frozen.seed may not change while the run trains: restart-only"]
    gym.record(change, 4, run, origin="hand")
    line = json.loads((run / "gym_changes.jsonl").read_text().splitlines()[-1])
    assert (line["step"], line["origin"], line["accepted"]) == (4, "hand", False) and "restart-only" in line["reasons"][0]
    assert gym.version == 0 and "frozen" not in gym.cfg
    path.write_text(edited(('message = "the loss is not a number"', "")))
    change = gym.tick(8, {"step": 8})
    assert not change.accepted and change.reasons == ["beam on_the_floor: no message, so it cannot say what to fix"]
    path.write_text(edited(("clip = 1.0", 'clip = "none"')))           # a word for a number, under the run
    change = gym.tick(12, {"step": 12})
    assert not change.accepted and "optim.clip: a number, not 'none'" in change.reasons
    assert gym.version == 0 and gym.cfg["optim"]["clip"] == 1.0


def test_a_comment_is_no_edit_at_all(tmp_path):
    gym, path, run = live(tmp_path)
    text = path.read_text()
    assert gym.tick(1, {"step": 1}) is None
    path.write_text(text + "\n# a note the run must not feel\n")
    assert gym.tick(2, {"step": 2}) is None and gym.version == 0
    block = "[corruption]\nhi = 0.9\nlo = 0.1\n\n"
    assert text.count(block) == 1
    path.write_text(text.replace(block, "") + block)                     # the corruption table moved to the end
    assert gym.tick(3, {"step": 3}) is None and gym.version == 0          # the same settings, wherever they sit


# ---- the alarms on readings that are not what they should be ---------------------------------------------

def test_an_alarm_on_a_window_without_an_exam_does_not_break_and_does_not_ring():
    """A reading's key is there with no value. Two readers died on this in the dry runs; this is the third."""
    cfg = {"beams": {"low": {"rule": "below", "metric": "sketch_codes_right_percent", "bar": 5.0, "message": "under the floor"},
                     "high": {"rule": "above", "metric": "hole_tokens_right_percent", "bar": 60.0, "message": "over the bar"}}}
    blank = {"step": 1, "sketch_codes_right_percent": None, "hole_tokens_right_percent": None}
    assert BM.judge(cfg, [blank], {}) == []
    assert BM.judge(cfg, [blank, dict(blank, step=2)], {}) == []
    fired = BM.judge(cfg, [dict(blank, step=3, sketch_codes_right_percent=3.0, hole_tokens_right_percent=61.0)], {})
    assert [e["beam"] for e in fired] == ["low", "high"]                 # the rules are alive when there is a reading


def test_an_alarm_on_a_missing_reading_rings_only_when_it_is_missing():
    lost = {"beams": {"lost": {"rule": "missing", "metric": "train_loss_codes_nats", "windows": 2, "message": "the loss is gone"}}}
    rows = [{"step": 1, "train_loss_codes_nats": 4.1}, {"step": 2, "train_loss_codes_nats": 4.0}]
    assert BM.judge(lost, rows, {}) == []
    blank = [{**rows[0], "train_loss_codes_nats": None}, {**rows[1], "train_loss_codes_nats": None}]
    assert [e["beam"] for e in BM.judge(lost, blank, {})] == ["lost"]          # no reading in two windows: it rings
    assert BM.judge(lost, [blank[0], rows[1]], {}) == []                       # one window blank and one with a reading: not missing


def test_a_reading_that_is_no_number_rings_its_alarm_and_breaks_no_other():
    cfg = {"beams": {"nan": {"rule": "nan", "then": "stop", "message": "a reading is not a number"},
                     "flat": {"rule": "flat", "metric": "sketch_codes_right_percent", "windows": 2, "tolerance": 1.0,
                              "message": "stuck"},
                     "low": {"rule": "below", "metric": "sketch_codes_right_percent", "bar": 5.0, "message": "on the floor"}}}

    def fired(*rows):
        return {e["beam"] for e in BM.judge(cfg, list(rows), {})}

    assert "nan" in fired({"step": 1, "train_loss_codes_nats": float("nan")})
    assert "nan" in fired({"step": 1, "train_loss_codes_nats": float("inf")})        # an infinite loss is no number either
    assert "nan" in fired({"step": 1, "sketch_codes_right_percent": "oops"})         # nor is a word
    assert fired({"step": 1, "train_loss_codes_nats": 4.0}) == set()                 # a clean row: nothing rings
    assert fired({"step": 1, "sketch_codes_right_percent": 5.0},
                 {"step": 2, "sketch_codes_right_percent": "oops"}) == {"nan"}       # a word is skipped, not a crash
    assert "flat" in fired({"step": 1, "sketch_codes_right_percent": 5.0}, {"step": 2, "sketch_codes_right_percent": 5.0})
    assert "low" in fired({"step": 1, "sketch_codes_right_percent": 3.0})


# ---- the phases' gates ------------------------------------------------------------------------------------

def test_a_gate_that_could_never_see_the_needle_stand_still_is_refused():
    verdict = reasons(edited(("windows = 3", "windows = 1")))
    assert verdict == ["phase 1: its gate needs two windows or more: one window cannot say the needle stood still"]
    verdict = reasons(edited(("tolerance = 1.0", 'tolerance = "some"')))
    assert verdict == ["phase 1: its gate's tolerance: a number, not 'some'"]
    assert reasons(edited(("above = 80.0", "above = -1"), ("windows = 4", 'windows = "four"'))) == [
        "phase 2: its gate's windows: a number, not 'four'"]


def test_a_gate_reads_only_windows_that_have_a_reading_and_never_passes_a_needle_on_its_floor():
    phase = {"name": "p", "max_steps": 100, "gate": {"metric": "needle", "windows": 3, "tolerance": 1.0, "above": 80.0}}

    def rows(vals):
        return [{"step": i + 1, "needle": v} for i, v in enumerate(vals)]

    word = lambda *vals: PH.due(phase, rows(vals), len(vals), 0)[0]
    assert word(82.0, None, 82.1, None, 81.9) == PH.WAIT         # three readings somewhere is not three windows in a row
    assert word(82.0, 82.1, 81.9) == PH.FLAT                      # still, and above its floor
    assert word(70.0, 70.1, 69.9) == PH.FLOOR                     # still, but on its floor: never a pass
    assert word(70.0, 70.1, 75.0) == PH.WAIT                     # rising
    assert word(82.0, float("nan"), 81.9) == PH.WAIT             # a reading that is no number: no verdict to pass on
    assert word(82.0, "oops", 81.9) == PH.WAIT
    assert word(82.0, float("inf"), 81.9) == PH.WAIT
    assert PH.due(phase, [], 3, 0)[0] == PH.WAIT                 # no row at all
    assert PH.due(phase, rows([70.0, 70.1, 69.9]), 100, 0) == (PH.BUDGET, "the phase's budget is spent: 100 steps")
    stale = PH.due(phase, rows([82.0, 82.1, 81.9]), 3, 5)[0]     # a start ahead of the step (a muddled resume)
    assert stale == PH.WAIT


# ---- the trainer's own hands ------------------------------------------------------------------------------

def test_no_source_of_lessons_is_a_stop_in_plain_words():
    for cfg in ({}, {"data": {"sources": {"a": {"enabled": False}, "b": {"weight": 0.0}}}}):
        with pytest.raises(SystemExit, match="no source of lessons is enabled with a weight above zero"):
            PT.mix_shares(cfg)
    assert PT.mix_shares({"data": {"sources": {"a": {"weight": 0.0}, "b": {"weight": 2.0}, "c": {"weight": 2.0, "enabled": False}}}}) == {
        "a": 0.0, "b": 100.0}                     # a source at weight zero shows zero and keeps its key: a switched-off one is gone


def test_a_lesson_that_cannot_be_served_or_a_batch_that_is_no_number_stops_in_plain_words():
    with pytest.raises(PT.StopRun, match="nothing to serve"):
        PT.lesson_plan(0, 0, 0, 8)
    with pytest.raises(PT.StopRun, match="nothing to serve"):
        PT.lesson_plan(0, 0, 100, 0)
    plan = PT.lesson_plan(0, 3, 5000, 8)
    assert len(plan) == 8 and all(0 <= p < 5000 for p, _ in plan) and plan[0][1] is PT.JUDGE_HOLE
    assert plan == PT.lesson_plan(0, 3, 5000, 8) and plan != PT.lesson_plan(0, 4, 5000, 8)
    again = PT.lesson_plan(0, 3, 3, 8)                              # more pages asked than there are: drawn again, never outside
    assert len(again) == 8 and all(0 <= p < 3 for p, _ in again)
    with pytest.raises(PT.StopRun, match="no unit was asked"):
        PT.guard_batch({}, 1)
    for ce in (float("nan"), float("inf"), "oops"):
        with pytest.raises(PT.StopRun, match="not a number"):
            PT.guard_batch({"units": 5, "ce": ce}, 1)
    PT.guard_batch({"units": 5, "ce": 0.0}, 1)                     # a loss of exactly zero is a number
    for pace in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError, match="not a pace"):
            PT.days(pace, 1000)
    assert PT.days(1.0, 86400) == pytest.approx(1.0)


def test_a_setting_this_build_does_not_read_stops_the_run_and_is_named():
    def names(text: str) -> list[str]:
        cfg = tomllib.loads(text)
        return PT.unread(cfg) + PT.unread_plan(cfg)

    assert names(edited(("clip = 1.0", "clip = 1.0\nmomentum = 0.9"))) == ["optim.momentum"]
    assert names(edited(("weight = 1.0", 'weight = 1.0\npath = "/nowhere"'))) == ["data.sources.our_pages.path"]
    assert names(edited(("window_steps = 4", "window_steps = 4\n[data.mix]\nseed = 3"))) == ["data.mix.seed"]
    assert names(edited(("clip = 1.0", 'clip = 1.0\n[signals.my_plugin]\nkind = "plugin"\npath = "/nowhere/s.py"'))) == [
        "signals.my_plugin"]
    assert names(edited(("clip = 1.0", "clip = 1.0\n[pull_up]\nhand_through_level = 16"))) == ["pull_up.hand_through_level"]
    assert names(edited(("clip = 1.0", "clip = 1.0\n[plasticity]\nperturb_scale = 0.1"))) == ["plasticity.perturb_scale"]
    assert names(edited(('"corruption.lo" = 0.0', '"corruption.lo" = 0.0\n"walk.stride" = 2'))) == [
        "phase plain: walk.stride"]
    assert names(edited(('{ set = "optim.lr_scale", to = 2.0, note = "twice the rate" }', '{ set = "data", to = 1 }'))) == [
        "beam sketch_not_rising: fix 1: data"]                    # a path too short to name anything: said, not a crash


def test_the_warm_up_the_file_names_is_the_warm_up_the_run_uses():
    """`optim.warmup` passed every door as a setting this build reads. Nothing read it: the run kept the
    launch flag's warm-up, and an edit of it did nothing, in silence."""
    assert PT.Readings.from_config(tomllib.loads(BASE)).warmup is None
    assert PT.Readings.from_config(tomllib.loads(edited(("clip = 1.0", "clip = 1.0\nwarmup = 200")))).warmup == 200
    short = PT.step_rates(PT.Readings(warmup=0), 10, 3e-4, 500, 40000)[0]
    long = PT.step_rates(PT.Readings(), 10, 3e-4, 500, 40000)[0]
    assert short > long and long > 0                                      # no warm-up: the whole rate at once
    assert PT.step_rates(PT.Readings(warmup=0), 1000, 3e-4, 500, 40000) == pytest.approx(
        PT.step_rates(PT.Readings(), 1000, 3e-4, 500, 40000), rel=0.01)   # far past both: near enough (the decay counts from the warm-up's end)
    assert PT.step_rates(PT.Readings(lr_scale=2.0), 10, 3e-4, 500, 40000) == pytest.approx([2.0 * long])


def test_an_alarm_or_a_gate_on_a_name_the_run_never_writes_is_refused_by_name():
    """A typo in a metric's name is an alarm that can never ring. It must be said at the door."""
    cfg = tomllib.loads(edited(('metric = "sketch_codes_right_percent"\nwindows = 6', 'metric = "sketch_codes_right_precent"\nwindows = 6')))
    assert PT.unwritten(cfg, PT.example_row(cfg, 48)) == [
        "beam sketch_not_rising: its metric 'sketch_codes_right_precent' is not a name this run writes"]
    cfg = tomllib.loads(edited(('metric = "sketch_codes_right_percent"\nwindows = 3', 'metric = "hole_tokens_right_precent"\nwindows = 3')))
    assert PT.unwritten(cfg, PT.example_row(cfg, 48)) == [
        "phase plain: its gate reads 'hole_tokens_right_precent', which this run does not write"]
    row = PT.example_row(tomllib.loads(BASE), 48)
    assert PT.unwritten(tomllib.loads(BASE), row) == [] and "beam_sketch_not_rising_fired" in row


# ---- the run's own body -----------------------------------------------------------------------------------

def test_the_folder_removed_under_the_run_comes_back_for_the_record_and_a_row_that_cannot_be_written_stops_the_run(tmp_path):
    gym, path, run = live(tmp_path)
    shutil.rmtree(run)
    gym.record(LC.Change(True, [], ["optim.clip: 1.0 -> 0.5"], "a" * 12, "b" * 12), 1, run, origin="hand")
    assert json.loads((run / "gym_changes.jsonl").read_text().splitlines()[0])["accepted"] is True

    class Hand:
        out, registry = tmp_path / "gone", Registry()

    hand = Hand()
    with pytest.raises(PT.StopRun, match="cannot be written"):
        PT.Run.write_row(hand, {"step": 1, "train_loss_codes_nats": 4.0}, None)
    hand.out = run
    with pytest.raises(PT.StopRun, match="not declared"):
        PT.Run.write_row(hand, {"step": 1, "a_name_nobody_declared": 4.0}, None)
    assert not (run / "rows.jsonl").exists()                           # a refused row leaves nothing behind
    PT.Run.write_row(hand, {"step": 1, "train_loss_codes_nats": 4.0}, None)
    assert (run / "rows.jsonl").read_text().count("\n") == 1


def test_a_fix_whose_cascade_was_edited_drops_off_and_its_alarm_starts_over(tmp_path):
    gym, path, run = live(tmp_path)
    fix = {"set": "optim.lr_scale", "to": 2.0, "note": "twice the rate"}
    assert gym.take_fix("sketch_not_rising", fix).accepted
    assert gym.cfg["optim"]["lr_scale"] == 2.0 and gym.version == 1
    state = {"sketch_not_rising": {"cascade": [fix, {"set": "optim.lr_scale", "to": 0.5}], "fired": 3}}
    path.write_text(edited(('to = 2.0, note = "twice the rate"', 'to = 3.0, note = "three times the rate"')))
    change = gym.tick(4, {"step": 4})
    assert change.accepted and change.diff == [
        "beams.sketch_not_rising.cascade: changed", "optim.lr_scale: removed"]   # the plan changed: its old fix is owed no more
    assert gym.overlay == [] and "lr_scale" not in gym.cfg["optim"] and gym.version == 2
    BM.judge(gym.cfg, [{"step": 4, "sketch_codes_right_percent": 5.0}], state)
    assert state["sketch_not_rising"]["fired"] == 0                          # and its alarm begins its ladder again


def test_a_beam_that_says_stop_stops_the_run_at_the_window_s_end_with_its_message(tmp_path):
    stopper = edited(('rule = "nan"\nthen = "stop"', 'rule = "below"\nmetric = "sketch_codes_right_percent"\nbar = 1.0\ntell_for = 0\ntell_again = 0\nthen = "stop"'),
                     ('message = "the loss is not a number"', 'message = "the sketch sits on the floor"'))
    gym, path, run = live(tmp_path, stopper)
    said, state = [], {"phase": 0, "phase_start": 0, "beams": {}}
    assert PT.end_of_window(gym, state, {"step": 1, "sketch_codes_right_percent": 3.0}, run, said.append) == []
    assert said == [] and state["phase"] == 0
    with pytest.raises(PT.StopRun, match="on_the_floor: the sketch sits on the floor"):
        PT.end_of_window(gym, state, {"step": 4, "sketch_codes_right_percent": 0.5}, run, said.append)
    assert any("ALARM on_the_floor" in s for s in said) and state["phase"] == 1       # the phase entered first, as ordered


def test_a_window_without_an_exam_does_not_send_an_alarm_back_to_the_first_rung():
    """Nine windows in ten have no exam. If each of them reset the ladder, an alarm would never get past
    its first rungs of telling, and no pre-planned fix would ever be applied."""
    cfg = {"beams": {"low": {"rule": "below", "metric": "sketch", "bar": 5.0, "message": "on the floor", "tell_for": 2}}}
    state = {}
    BM.judge(cfg, [{"step": 1, "sketch": 3.0}], state)                       # it fires: the first rung
    assert BM.judge(cfg, [{"step": 2, "sketch": None}], state) == []         # a window without an exam: no verdict
    ev = BM.judge(cfg, [{"step": 3, "sketch": 3.0}], state)
    assert state["low"]["fired"] == 2 and [e["note"] for e in ev] == ["telling, window 2 of 2"]
    BM.judge(cfg, [{"step": 4, "sketch": 3.0}], state)
    assert state["low"]["fired"] == 3                                     # past telling: a ladder that climbs
    assert BM.judge(cfg, [{"step": 5, "sketch": 9.0}], state) == []        # a reading over the bar: the first rung again
    assert state["low"]["fired"] == 0


def test_a_phase_whose_entry_is_refused_is_not_entered_and_it_is_said(tmp_path):
    """To go on as if the harder lesson were live, when its settings were refused, would be to go on in
    silence under the wrong lesson."""
    gym, path, run = live(tmp_path)
    assert gym.enter_phase("plain").accepted and gym.cfg["corruption"]["hi"] == 0.1    # as the run does at launch
    gym.enter_phase = lambda name: LC.Change(False, ["corruption.hi and corruption.lo: each 0 to 1, lo not above hi"], [],
                                             gym.hash, gym.hash)
    said, state = [], {"phase": 0, "phase_start": 0, "beams": {}}
    PT.end_of_window(gym, state, {"step": 4, "sketch_codes_right_percent": 5.0}, run, said.append)
    assert state["phase"] == 0 and state["phase_start"] == 0 and not (run / "phase.json").exists()
    assert any("could NOT be entered" in s and "stays in 'plain'" in s for s in said), said
    assert gym.cfg["corruption"]["hi"] == 0.1                                   # the lesson it does run is the one that is live


# ---- the program's own door -------------------------------------------------------------------------------

def test_a_last_level_the_codebook_does_not_have_is_refused_by_name_at_every_door(tmp_path):
    """The file's door reads a file, not a codebook: 64 is a whole number to it. The trainer's doors know the
    codebook's count (the card reads it from the release's own small config), and each says the level and the count."""
    added = edited(('[walk]\nmode = "soft"', '[signals.ce_codes]\nkind = "ce_codes"\ntop_level = 64\n\n[walk]\nmode = "soft"'))
    assert LC.validate(tomllib.loads(added)) == []                       # the file's door cannot know the codebook
    assert PT.level_problem(tomllib.loads(added), 48) == ["signal ce_codes: top_level 64: this codebook has 48 levels"]
    assert PT.level_problem(tomllib.loads(added.replace("top_level = 64", "top_level = 32")), 48) == []
    d = tmp_path / "doors"
    d.mkdir()
    for extra in (["--gym-card"], ["--device", "cpu", "--width", "16", "--layers", "1", "--heads", "2", "--compile", "off", "--steps", "1"]):
        (d / "gym.toml").write_text(added)
        r = subprocess.run([PY, "scripts/writer_exp/printer_train.py", "--out", str(d), "--gym-config", str(d / "gym.toml"), *extra],
                           cwd=ROOT, env=ENV, capture_output=True, text=True, timeout=600)
        said = r.stdout + r.stderr
        assert r.returncode != 0 and "top_level 64: this codebook has 48 levels" in said, (extra, said[-900:])
        assert "Traceback" not in r.stderr, (extra, r.stderr[-900:])


def test_an_edit_to_a_level_the_codebook_does_not_have_is_refused_and_the_run_keeps_its_lesson(tmp_path):
    """A tired hand types 64 on a codebook of 48 at three in the morning. The file's door cannot know the count:
    the trainer hands the count to the door. The edit is refused like any other, said and recorded, and the
    run goes on under its last good lesson. The same check reads the plan on paper before the run."""
    on = '[walk]\nmode = "soft"'
    with32 = edited((on, '[signals.ce_codes]\nkind = "ce_codes"\ntop_level = 32\n\n' + on))
    count = lambda cfg: PT.level_problem(cfg, 48)
    path, run = gym_at(tmp_path, with32)
    gym = LC.Gym(path, run_dir=run, check=count)
    path.write_text(with32.replace("top_level = 32", "top_level = 64"))       # by hand, under a run
    change = gym.tick(4, {"step": 4})
    assert change is not None and not change.accepted
    assert change.reasons == ["signal ce_codes: top_level 64: this codebook has 48 levels"]
    assert gym.cfg["signals"]["ce_codes"]["top_level"] == 32                     # the last good lesson stays
    path.write_text(with32.replace("top_level = 32", "top_level = 48"))         # the switch the week is for
    change = gym.tick(8, {"step": 8})
    assert change.accepted and change.diff == ["signals.ce_codes.top_level: 32 -> 48"]
    planned = edited((on, '[signals.ce_codes]\nkind = "ce_codes"\ntop_level = 32\n\n' + on),
                     ('{ set = "optim.lr_scale", to = 2.0, note = "twice the rate" }',
                      '{ set = "signals.ce_codes.top_level", to = 64, note = "every level" }'))
    cfg = tomllib.loads(planned)
    assert LC.validate(cfg) == [] and LC.plan_problems(cfg) == []                # the file's own door cannot see it
    assert LC.plan_problems(cfg, None, count) == [
        "beam sketch_not_rising: fix 1, applied: signal ce_codes: top_level 64: this codebook has 48 levels"]


def test_a_run_whose_file_asks_fewer_levels_may_not_fit_its_batch_under_that_lesson(tmp_path):
    """--micro 0 fits the batch under the lesson as it stands. A run that may be switched to more levels under
    itself could then die on memory at the switch. It is refused at launch, in plain words."""
    d = tmp_path / "fit"
    d.mkdir()
    (d / "gym.toml").write_text(edited(('[walk]\nmode = "soft"', '[signals.ce_codes]\nkind = "ce_codes"\ntop_level = 32\n\n[walk]\nmode = "soft"')))
    r = subprocess.run([PY, "scripts/writer_exp/printer_train.py", "--out", str(d), "--gym-config", str(d / "gym.toml"),
                        "--device", "cpu", "--width", "16", "--layers", "1", "--heads", "2", "--compile", "off",
                        "--steps", "1", "--micro", "0"], cwd=ROOT, env=ENV, capture_output=True, text=True, timeout=600)
    said = r.stdout + r.stderr
    assert r.returncode != 0 and "Name --micro" in said, said[-900:]
    assert "Traceback" not in r.stderr, r.stderr[-900:]


def test_the_program_refuses_at_its_own_door_and_says_why(tmp_path):
    d = tmp_path / "card"
    d.mkdir()
    attacks = {
        "a typo in a metric": edited(('metric = "sketch_codes_right_percent"\nwindows = 6', 'metric = "sketch_codes_right_precent"\nwindows = 6')),
        "a word for a number": edited(("clip = 1.0", 'clip = "none"')),
        "a knob nothing reads": edited(("weight = 1.0", 'weight = 1.0\npath = "/nowhere"')),
        "a phase that could not be entered": edited(('"corruption.hi" = 0.1', '"corruption.hi" = 1.5')),
        "an alarm that could never ring": edited(("windows = 6", "windows = 0")),
    }
    for name, text in attacks.items():
        (d / "gym.toml").write_text(text)
        r = subprocess.run([PY, "scripts/writer_exp/printer_train.py", "--out", str(d), "--gym-config", str(d / "gym.toml"),
                            "--gym-card"], cwd=ROOT, env=ENV, capture_output=True, text=True, timeout=300)
        assert r.returncode != 0, (name, r.stdout[-600:], r.stderr[-600:])
        assert "refused:" in r.stdout + r.stderr and "Traceback" not in r.stderr, (name, r.stdout[-600:], r.stderr[-600:])
    (d / "gym.toml").write_text(BASE)
    r = subprocess.run([PY, "scripts/writer_exp/printer_train.py", "--out", str(d), "--gym-config", str(d / "gym.toml"),
                        "--gym-card"], cwd=ROOT, env=ENV, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and "refused: nothing" in r.stdout, r.stdout[-600:] + r.stderr[-600:]
    r = subprocess.run([PY, "scripts/writer_exp/printer_train.py", "--out", str(d), "--gym-config", str(d / "nowhere.toml"),
                        "--gym-card"], cwd=ROOT, env=ENV, capture_output=True, text=True, timeout=300)
    assert r.returncode != 0 and "there is no file at" in r.stdout + r.stderr and "Traceback" not in r.stderr, r.stderr[-600:]
