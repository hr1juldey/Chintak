"""The gym on a loop with no model: a good edit lands, a broken one is refused, a fix is applied, a stop stops."""
import json

from scripts.writer_exp.beams import judge
from scripts.writer_exp.live_config import Gym

BASE = """
[run]
window_steps = 10

[signals.ce_codes]
kind = "ce_codes"
weight = 1.0

[beams.sketch_flat]
rule = "flat"
metric = "sketch_codes_right_percent"
windows = 2
tolerance = 0.5
then = "notify"
tell_for = 1
watch_after = 5
tell_again = 5
cascade = [ { set = "signals.ce_codes.weight", to = 3.0, note = "the codes count triple" } ]
message = "The sketch is not learning."

[beams.loss_nan]
rule = "nan"
then = "stop"
tell_for = 0
tell_again = 0
message = "A reading is not a number."
"""


def test_take_refuse_fix_stop(tmp_path):
    p, used, state, applied = tmp_path / "gym.toml", [], {}, []
    p.write_text(BASE)
    gym = Gym(p, run_dir=tmp_path)
    edits = {1: BASE.replace("weight = 1.0", "weight = 2.0"),       # a good hand edit
             2: BASE.replace("weight = 1.0", "weight = -1.0")}      # a broken one
    stopped = False
    for window in range(1, 7):
        used.append(float(gym.cfg["signals"]["ce_codes"]["weight"]))          # what this window trains with
        row = {"sketch_codes_right_percent": 5.0, "train_loss_codes_nats": 2.0 if window < 5 else float("nan")}
        change = gym.tick(window * 10, row)                                   # the end of the window
        if change is not None:
            gym.record(change, window * 10, tmp_path)
        for ev in judge(gym.cfg, gym.history, state):
            if ev["then"] == "apply":
                fix = gym.take_fix(ev["beam"], ev["fix"])                      # through the same door
                gym.record(fix, window * 10, tmp_path, origin=f"cascade:{ev['beam']}")
                applied.append(fix.accepted)
            if ev["then"] == "stop":
                stopped = True
        if stopped:
            break
        if window in edits:
            p.write_text(edits[window])                                       # an edit, between two windows
    assert used == [1.0, 1.0, 2.0, 3.0, 3.0]       # the hand edit from window 3, the beam's fix from window 4
    assert applied == [True] and gym.cfg["signals"]["ce_codes"]["weight"] == 3.0
    assert stopped                                       # the bad number stopped the run at once
    lines = [json.loads(l) for l in (tmp_path / "gym_changes.jsonl").read_text().splitlines()]
    assert [(l["origin"], l["accepted"]) for l in lines] == [
        ("hand", True), ("hand", False), ("cascade:sketch_flat", True)]
