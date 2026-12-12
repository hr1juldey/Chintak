"""The printer trainer's hands, each on its own with no card (the plan's Task P8)."""
import pytest
import torch

from scripts.writer_exp import printer as PR
from scripts.writer_exp import printer_train as PT
from scripts.writer_exp.metrics_registry import Registry

from tests.test_printer import _inp, _teachers, _tiny

CFG = {"signals": {"ce_codes": {"enabled": True, "weight": 2.0, "alpha": 1.0, "asked": "all"}},
       "corruption": {"hi": 0.5, "lo": 0.5}, "optim": {"clip": 0.5, "lr_scale": 2.0}, "walk": {"mode": "hard"}}


def test_without_a_gym_every_signal_weighs_one_and_the_paper_stands():
    assert PT.signal_weight({}, "ce_codes") == 1.0
    r = PT.Readings.from_config({})
    assert (r.weight, r.corrupt_hi, r.corrupt_lo, r.alpha, r.asked, r.clip, r.walk, r.temperature) == (
        1.0, 0.9, 0.1, 0.0, "hole", 1.0, "soft", 1.0)


def test_the_gym_file_is_read_once_a_window():
    r = PT.Readings.from_config(CFG)
    assert (r.weight, r.corrupt_hi, r.corrupt_lo, r.alpha, r.asked, r.clip, r.walk) == (2.0, 0.5, 0.5, 1.0, "all", 0.5, "hard")
    assert PT.level_weights(r, [1, 2, 4]) == pytest.approx([2.0 / 3, 2.0 / 6, 2.0 / 12])   # alpha 1: one over the length over the levels, x the signal's weight
    CFG["signals"]["ce_codes"]["weight"] = 9.0
    assert r.weight == 2.0 and PT.level_weights(r, [1, 2, 4]) == pytest.approx([2.0 / 3, 2.0 / 6, 2.0 / 12])   # what was read is what the window uses
    CFG["signals"]["ce_codes"]["weight"] = 2.0


def test_a_signal_switched_off_leaves_no_gradient():
    m, tabs = _tiny()
    inp, teacher = _inp(), _teachers()
    off = PT.Readings.from_config({"signals": {"ce_codes": {"enabled": False}}})
    weights = PT.level_weights(off, [1, 2, 3])
    assert weights == [0.0, 0.0, 0.0]
    loss = PR.printer_loss(m, inp, teacher, weights, [1, 2, 3])
    assert not loss.requires_grad and all(p.grad is None for p in m.parameters())


def test_the_learning_rate_scale_reaches_every_group():
    assert PT.live_lrs([3e-4, 1e-4], 2.0, None, 3e-4) == pytest.approx([6e-4, 2e-4])
    assert PT.live_lrs([3e-4], 1.0, 1.5e-4, 3e-4) == pytest.approx([1.5e-4])         # the file's own number
    assert PT.live_lrs([3e-4], 1.0, 0.0, 3e-4) == pytest.approx([3e-4])             # none in the file: the launch rate


def test_every_row_name_is_declared():
    reg = Registry()
    cfg = {"data": {"sources": {"our_pages": {"enabled": True}, "edits": {"enabled": False}}}, "beams": {"flat_x": {}}}
    row = PT.example_row(cfg, n_levels=3)
    assert row["level_3_codes_right_percent"] is None and row["beam_flat_x_fired"] is None
    assert row["mix_edits_served_percent"] is None and "level_4_codes_right_percent" not in row
    assert PT.undeclared(row, reg) == []
    assert PT.undeclared({"step": 1, "train_loss": 1.0, "sketch_codes_right_percent": 3.0}, reg) == ["train_loss"]


def test_a_checkpoint_comes_by_the_clock_once_an_hour_at_most_and_never_leaves_more_than_an_hour_at_risk():
    """The owner, 13 Dec: one write an hour at most, the drive is not to be worn out, and a cut of the power costs
    at most one hour of training. With the clock on, the window count no longer decides; with it off, the old rule
    by windows stands; a count of zero never divides by zero."""
    assert PT.save_due(19, 0, 55 * 60, 55) is True                      # the minutes have passed: due, whatever the window
    assert PT.save_due(1, 0, 55 * 60, 55) is True
    assert PT.save_due(400, 5, 54 * 60 + 59, 55) is False               # inside the hour: never a second write
    assert PT.save_due(40, 5, 0, 0) is True and PT.save_due(41, 5, 0, 0) is False      # no clock: by windows, as before
    assert PT.save_due(7, 0, 0, 0) is False                             # no clock and no count: never, and no division


def test_by_the_clock_no_cut_costs_more_than_an_hour_in_a_fast_phase_or_a_slow_one():
    """Walk the window ends of both phases at the measured paces (B: 195 s a window, A: 677 s) and find the
    longest a run goes without a checkpoint, and how many writes a day: under the hour, about one an hour."""
    for name, sec in (("B", 195.0), ("A", 195.0 * 4.2318 / 1.2187)):
        at, last, longest, saves = 0.0, 0.0, 0.0, 0
        for w in range(1, 2000):
            at += sec
            if PT.save_due(w, 0, at - last, 55):
                longest, saves = max(longest, at - last), saves + 1
                last = at
        assert longest < 3600 and saves / (at / 86400) <= 27, (name, longest, saves / (at / 86400))


def test_the_checkpoint_carries_the_config_hash(tmp_path):
    pay = PT.checkpoint_payload({"w": torch.zeros(1)}, {"state": {}}, step=12, examples=96, gym_hash="abc123def456",
                                gym_version=3, phase={"phase": 1, "phase_start": 8}, args={"lr": 3e-4})
    PT.save_checkpoint(tmp_path / "checkpoint.pt", pay)
    back = torch.load(tmp_path / "checkpoint.pt", map_location="cpu", weights_only=True)
    assert back["gym_config_hash"] == "abc123def456" and back["gym_config_version"] == 3
    assert back["step"] == 12 and back["examples_seen"] == 96 and back["phase"] == {"phase": 1, "phase_start": 8}
    assert torch.equal(back["model"]["w"], torch.zeros(1))


def test_a_setting_this_build_does_not_read_is_named():
    cfg = {"pull_up": {"hand_through_level": 32}, "plasticity": {"perturb_scale": 0.1},
           "signals": {"ce_codes": {"weight": 1.0}, "tests": {"kind": "table", "enabled": True}},
           "data": {"mix": {"hole_sizes": [64], "surprise": 0.05}},
           "phases": [{"name": "p", "set": {"pull_up.corrupt_share": 0.2}}]}
    assert PT.unread(cfg) == ["pull_up.hand_through_level", "plasticity.perturb_scale", "signals.tests", "data.mix.surprise"]
    assert PT.unread({"phases": [{"name": "p", "set": {"corruption.hi": 0.2}}]}) == []
    assert PT.unread_phase({"name": "p", "set": {"pull_up.corrupt_share": 0.2}}) == ["phase p: pull_up.corrupt_share"]


def test_what_a_pace_means_in_days():
    assert PT.days(2.0, 172800) == pytest.approx(1.0) and PT.days(0.5, 10240000) == pytest.approx(237.037, rel=1e-3)
    with pytest.raises(ValueError):
        PT.days(0.0, 1000)


def test_the_mix_adds_up_to_a_hundred_or_says_there_is_nothing_to_serve():
    shares = PT.mix_shares({"data": {"sources": {"a": {"weight": 1.0}, "b": {"weight": 3.0}, "c": {"enabled": False, "weight": 9}}}})
    assert shares == {"a": 25.0, "b": 75.0}
    with pytest.raises(SystemExit, match="no source of lessons"):
        PT.mix_shares({"data": {"sources": {"a": {"enabled": False}}}})


def test_the_last_level_the_lesson_asks_for_is_a_setting_and_not_written_is_the_papers():
    """B, then A, by one line of the gym's file: 32 asks for the sketch alone, and a file that does not say asks
    for every level, as the paper does. A level this codebook does not have stops the run by name."""
    assert PT.asked_levels(PT.Readings(), 48) == list(range(1, 49))
    assert PT.asked_levels(PT.Readings(top_level=32), 48) == list(range(1, 33))
    assert PT.asked_levels(PT.Readings(top_level=1), 48) == [1]
    assert PT.asked_levels(PT.Readings(top_level=49), 64) == list(range(1, 50))     # another codebook's count is its own
    assert PT.Readings.from_config({}).top_level is None
    assert PT.Readings.from_config({"signals": {"ce_codes": {"top_level": 32}}}).top_level == 32
    assert "every level" in PT.Readings().in_words() and "levels 1 to 32" in PT.Readings(top_level=32).in_words()
    for wrong in (0, -3, 49, 64):
        with pytest.raises(PT.StopRun, match="top_level -?\\d+: this codebook has 48 levels"):
            PT.asked_levels(PT.Readings(top_level=wrong), 48)
    assert PT.level_problem({"signals": {"ce_codes": {"top_level": 64}}}, 48) == [
        "signal ce_codes: top_level 64: this codebook has 48 levels"]
    assert PT.level_problem({"signals": {"ce_codes": {"top_level": 32}}}, 48) == [] and PT.level_problem({}, 48) == []


def test_the_lesson_asks_the_loss_for_the_file_s_levels_and_no_more(monkeypatch):
    """The seam between the trainer and the loss: what one micro-batch asks of it is read from the file, so an
    edit of the last level asked lands at the next window like every other setting."""
    seen = []
    monkeypatch.setattr(PR, "printer_loss", lambda model, inp, teacher, weights, which, **kw: seen.append(list(which)))
    PT.lesson_call(None, {}, [], PT.Readings(), [1] * 48, 48, 1.0, {})
    PT.lesson_call(None, {}, [], PT.Readings(top_level=32), [1] * 48, 48, 1.0, {})
    assert seen == [list(range(1, 49)), list(range(1, 33))]
    with pytest.raises(PT.StopRun, match="this codebook has 48 levels"):
        PT.lesson_call(None, {}, [], PT.Readings(top_level=64), [1] * 48, 48, 1.0, {})


def test_a_checkpoint_is_put_in_place_whole_and_a_failed_write_keeps_the_last_good_one(tmp_path, monkeypatch):
    """A week's run meets power cuts. At any moment the file under the checkpoint's name is the last good one
    or a complete new one, never a half one; and a write that fails takes its half away and says so."""
    path = tmp_path / "checkpoint.pt"
    PT.save_checkpoint(path, {"step": 1})
    assert torch.load(path, weights_only=True) == {"step": 1} and not path.with_suffix(".tmp").exists()

    def half(payload, f, *a, **k):                      # dies half way through the write, as a cut of the power would
        f.write(b"half")
        raise OSError("no space left")

    monkeypatch.setattr(torch, "save", half)
    with pytest.raises(OSError, match="no space left"):
        PT.save_checkpoint(path, {"step": 2})
    assert torch.load(path, weights_only=True) == {"step": 1}      # the last good one, whole
    assert not path.with_suffix(".tmp").exists()                   # and no half file left beside it
