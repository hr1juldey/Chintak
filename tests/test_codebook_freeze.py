"""Tests for scripts/codebook_freeze.py, on tiny fakes. Each test must be able to fail."""
import json
import time

import pytest
import torch

from scripts import codebook_freeze as CF


def _state():
    return {"model": {"a": torch.arange(6.0).reshape(2, 3), "b": torch.tensor([1, 2])},
            "opt": {"m": torch.ones(1)}, "step": 20, "update": 3, "tokens": 123, "time": time.time()}


def _run_dir(tmp_path, step=20):
    run = tmp_path / "run"
    run.mkdir()
    torch.save(_state(), run / "ckpt_a.pt")
    (run / "LATEST.json").write_text(json.dumps({"slot": "a", "step": step, "update": 3, "tokens": 123, "time": time.time()}))
    (run / "config.json").write_text(json.dumps(
        {"model": {"vocab": 10, "ctx": 4, "K": 2, "E": 3, "heads": 1, "dec": 1, "codes": 5, "tokenizer": "fake"},
         "levels": [1, 3], "cfg_hash": "abc123", "mixture": {"python": 0.5, "c": 0.35, "rust": 0.15}}))
    rows = [{"kind": "train", "step": s, "ce_python": 1.0} for s in (10, 20, 30)]
    rows += [{"kind": "eval", "t": f"2026-12-05 0{h}:43:00", "step": s,
              "eval/token_acc_python": 50.0 + s, "eval/token_acc_c": 40.0 + s, "eval/token_acc_rust": 60.0 + s,
              "eval/window_exact_python": 1.0, "eval/window_exact_c": 2.0, "eval/window_exact_rust": 0.0}
             for h, s in ((1, 10), (2, 20), (3, 30))]
    (run / "results.jsonl").write_text("\n".join([json.dumps(r) for r in rows[:2]] + ["{not json"] + [json.dumps(r) for r in rows[2:]]) + "\n")
    return run


def test_strip_keeps_only_the_model_tensors_and_clones_them():
    state = _state()
    s = CF.strip(state)
    assert set(s) == {"a", "b"}
    assert all(torch.equal(s[k], state["model"][k]) for k in s)
    assert s["a"].data_ptr() != state["model"]["a"].data_ptr(), "the release must not share storage with the checkpoint"
    s["a"][0, 0] = 99.0
    assert state["model"]["a"][0, 0].item() == 0.0, "editing the release edited the source"


def test_strip_refuses_a_non_tensor_entry():
    with pytest.raises(TypeError):
        CF.strip({"model": {"a": torch.ones(1), "bad": [1, 2, 3]}})


def test_same_weights_sees_every_kind_of_difference():
    a = {"x": torch.ones(3)}
    assert CF.same_weights(a, {"x": torch.ones(3)})
    assert not CF.same_weights(a, {"x": torch.tensor([1.0, 1.0, 1.5])}), "a changed value must be seen"
    assert not CF.same_weights(a, {"x": torch.ones(3, dtype=torch.float64)}), "a changed dtype must be seen"
    assert not CF.same_weights(a, {"x": torch.ones(3), "y": torch.zeros(1)}), "an extra tensor must be seen"


def test_exam_at_step_is_the_last_one_not_after_the_step(tmp_path):
    run = _run_dir(tmp_path)
    assert CF.exam_at_step(run / "results.jsonl", 20)["step"] == 20
    assert CF.exam_at_step(run / "results.jsonl", 25)["step"] == 20, "the exam at step 30 is after the checkpoint"
    assert CF.exam_at_step(run / "results.jsonl", 30)["token_acc"]["rust"] == 90.0
    assert CF.exam_at_step(run / "results.jsonl", 5) is None


def test_release_roundtrip_is_bit_identical_with_a_true_manifest(tmp_path):
    run = _run_dir(tmp_path)
    out = tmp_path / "exports" / "preview"
    m = CF.write_release(run, out, "preview", git_sha="abc1234")
    assert (out / "weights.pt").exists() and (out / "config.json").exists() and (out / "manifest.json").exists()
    assert m["verified_bit_identical_after_reload"] is True
    assert m["not_for_results"] is True and m["name"] == "preview"
    assert m["weights"]["sha256"] == CF.sha256_of(out / "weights.pt")
    assert m["weights"]["values_in_all_tensors"] == 8 and m["weights"]["float_values"] == 6 and m["weights"]["tensors"] == 2
    assert m["source"]["slot_file_step"] == 20 and m["source"]["tokens"] == 123
    assert m["exam_at_or_before_step"]["step"] == 20 and m["config_hash"] == "abc123" and m["git_commit"] == "abc1234"
    assert m["contract"]["codes"] == 5 and m["contract"]["mixture"]["rust"] == 0.15
    back = torch.load(out / "weights.pt", map_location="cpu", weights_only=False)
    assert back["name"] == "preview"
    assert CF.same_weights(back["model"], CF.strip(_state()))
    assert json.loads((out / "config.json").read_text()) == json.loads((run / "config.json").read_text())
    m2 = CF.write_release(run, tmp_path / "exports" / "v2.0", "v2.0")
    assert m2["not_for_results"] is False, "a versioned release is meant for results"


def test_main_runs_end_to_end_and_reports_the_release(tmp_path, monkeypatch, capsys):
    run = _run_dir(tmp_path)
    out = tmp_path / "exports" / "preview"
    monkeypatch.setattr("sys.argv", ["codebook_freeze.py", "--name", "preview", "--run", str(run), "--out", str(out)])
    assert CF.main() == 0
    text = capsys.readouterr().out
    assert "verified True" in text and "step 20" in text and "2 tensors" in text, text
    assert "rust': 80.0" in text, "the exam line must carry the three languages"
    monkeypatch.setattr("sys.argv", ["codebook_freeze.py", "--name", "best", "--run", str(run), "--out", str(out)])
    with pytest.raises(SystemExit):
        CF.main()


def test_refuses_to_write_inside_the_run_folder(tmp_path):
    run = _run_dir(tmp_path)
    with pytest.raises(SystemExit):
        CF.write_release(run, run / "release", "preview")
    with pytest.raises(SystemExit):
        CF.write_release(run, run, "preview")
    assert not (run / "release").exists()


def test_refuses_a_name_that_is_neither_preview_nor_a_version(tmp_path):
    run = _run_dir(tmp_path)
    with pytest.raises(SystemExit):
        CF.write_release(run, tmp_path / "exports" / "x", "best")
    with pytest.raises(SystemExit):
        CF.write_release(run, tmp_path / "exports" / "x", "v2")
    assert CF.write_release(run, tmp_path / "exports" / "x", "v2.1")["name"] == "v2.1"
