"""Stage S4, `scripts/writer_exp/feed_state.py`: the one checkpoint file (plan v2: A24 torn checkpoint,
A25 held-out leak, the resume gate)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.writer_exp import feed_state as ST    # noqa: E402


def a_state(step: int) -> dict:
    return {"step": step, "lessons": 10 * step, "adapters": {"w": torch.arange(6.0).reshape(2, 3)},
            "head": {"b": torch.ones(4)}, "opt": {"moment": torch.zeros(2, 3)}, "rng": np.random.default_rng(1).bit_generator.state,
            "feed": {"readers": [{"file_idx": 0, "pos": 7, "pass_no": 1, "dry": False}], "served": {"python|pages": 3},
                     "seen": np.array([11, 12, 13], dtype=np.int64)}, "d": {"d": 0.4, "hold": False}, "mlflow": "abc123"}


def test_round_trip_keeps_tensors_arrays_and_counters(tmp_path):
    path = tmp_path / "ckpt" / "state.pt"
    back = ST.save(path, a_state(5))
    again = ST.load(path)
    assert again["step"] == 5 and again["lessons"] == 50 and back["step"] == 5
    assert torch.equal(again["adapters"]["w"], torch.arange(6.0).reshape(2, 3))
    assert again["feed"]["seen"].tolist() == [11, 12, 13] and again["feed"]["readers"][0]["pos"] == 7
    assert again["rng"]["state"]["state"] == a_state(1)["rng"]["state"]["state"] and again["mlflow"] == "abc123"
    assert not path.with_name("state.pt.part").exists()
    ST.save(path, a_state(6))                                           # a second save replaces the first
    assert ST.load(path)["step"] == 6 and not path.with_name("state.pt.part").exists()


def test_no_checkpoint_is_a_fresh_start_and_a_leftover_part_is_dropped(tmp_path):
    path = tmp_path / "state.pt"
    assert ST.load(path) is None
    path.with_name("state.pt.part").write_bytes(b"half")
    assert ST.load(path) is None and not path.with_name("state.pt.part").exists()


def test_a_kill_during_a_save_leaves_the_last_complete_file(tmp_path, monkeypatch):
    """A24: the save dies after writing a part file; the old checkpoint is still there, whole."""
    path = tmp_path / "state.pt"
    ST.save(path, a_state(10))

    class PowerCut(Exception):
        pass

    def dying_save(obj, part, **kw):
        Path(part).write_bytes(b"a part file that never became a checkpoint")
        raise PowerCut("the machine went off here")

    monkeypatch.setattr(ST.torch, "save", dying_save)
    with pytest.raises(PowerCut):
        ST.save(path, a_state(20))
    again = ST.load(path)
    assert again["step"] == 10 and again["lessons"] == 100            # the last complete one, not a mixture
    monkeypatch.undo()
    ST.save(path, a_state(20))                                          # the next save cleans the part file itself
    assert ST.load(path)["step"] == 20 and not path.with_name("state.pt.part").exists()


def test_a_checkpoint_that_cannot_be_read_is_an_error_never_a_fresh_start(tmp_path):
    """The resume gate: a torn main file must stop the run, not restart it from zero."""
    path = tmp_path / "state.pt"
    ST.save(path, a_state(3))
    whole = path.read_bytes()
    path.write_bytes(whole[: len(whole) // 2])
    with pytest.raises(RuntimeError, match="cannot be read"):
        ST.load(path)
    path.write_bytes(b"not a torch file at all")
    with pytest.raises(RuntimeError, match="cannot be read"):
        ST.load(path)
    path.write_bytes(whole)
    assert ST.load(path)["step"] == 3                                   # restored by hand: the gate opens again


def test_a_foreign_file_is_refused_by_name(tmp_path):
    path = tmp_path / "state.pt"
    torch.save({"schema": 0, "state": {"x": 1}}, path)
    with pytest.raises(RuntimeError, match="not a writer checkpoint"):
        ST.load(path)


def test_a_read_back_that_disagrees_never_replaces_the_old_file(tmp_path, monkeypatch):
    path = tmp_path / "state.pt"
    ST.save(path, a_state(1))
    monkeypatch.setattr(ST, "load", lambda p: {"step": 999})           # a disk that answers something else
    with pytest.raises(RuntimeError, match="read back step 999"):
        ST.save(path, a_state(2))
    monkeypatch.undo()
    assert ST.load(path)["step"] == 1


def test_a_judge_page_in_the_served_set_stops_the_run(tmp_path):
    """A25: a held-out page that was taught makes the judges worthless."""
    state = a_state(1)
    ST.assert_no_judge_page(state, never=[99, 98])
    with pytest.raises(RuntimeError, match="A25"):
        ST.assert_no_judge_page(state, never=[12, 98])
