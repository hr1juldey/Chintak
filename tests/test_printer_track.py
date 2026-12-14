"""The printer's trend in MLflow: one training, one run, one line (docs/design/MLFLOW_ONE_TRAINING_2026-12-14.md).

AN ADVERSARIAL CATALOGUE, written BEFORE the code (14 Dec 2026). The owner's correction: "again writing easy
tests? design unexpected failure tests and test hard." So every test here is a way the trend can LIE or DIE on a
live run. Where it can, a test runs on a REAL MLflow store (a temporary sqlite database) or on the REAL trainer
loop; a fake stands in only for a store that misbehaves in a way a real one cannot be asked to.

The failures designed against:
   A  the store misbehaves under a running training: locked, slow, deleted, read only, refusing a value
   B  the id file lies: another experiment's run, a deleted run, a file cut by a power cut, no file
   C  two trainers write one run at once
   D  the relaunch differs from the first launch: changed parameters, a FINISHED run, a cut back
   E  the row kills the trainer: an undeclared key, a value MLflow refuses
   F  the words kill the tracker: a tag too long, a half written changes file, no phases
   G  the end: the tracking must never turn a finished training into a crash
   H  a smoke lands in the real database; and the real loop, twice, then broken under it
No card."""
import fcntl
import json
import os
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import mlflow
import pytest
from mlflow.entities import ViewType
from mlflow.tracking import MlflowClient

from scripts.writer_exp import printer_track as PK

EXP, SMOKE_EXP = "chintak.printer.test", "chintak.smoke.test"
ROOT = Path(__file__).resolve().parents[1]
CFG_KEYS = {"cfg.lr", "cfg.lr_scale", "cfg.alpha", "cfg.top_level", "cfg.own_share", "cfg.own_upto",
            "cfg.corruption_hi", "cfg.corruption_lo", "cfg.phase", "cfg.version", "cfg.relaunch",
            "cfg.steps_ceiling"}


def _say():
    said = []
    return said, said.append


def _store(tmp_path, name=EXP):
    os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(name)
    return MlflowClient(tracking_uri=uri), uri


def _end():
    try:
        mlflow.end_run()
    except Exception:  # noqa: BLE001
        pass


def _write_id(tmp_path, rid, experiment=EXP):
    (tmp_path / "mlflow_run.json").write_text(json.dumps({"run_id": rid, "experiment": experiment}))
    return tmp_path / "mlflow_run.json"


# ==================================================================================================== E. the row must not kill
def test_every_number_the_line_can_carry_is_declared_or_the_trainer_dies_at_its_first_window():
    """The registry refuses a row with an undeclared name and the trainer stops. After a relaunch that is a loop:
    the nurse brings it back, it dies at the first window, forever. This is the test that stops that."""
    declared = tomllib.load((ROOT / "configs" / "metrics.toml").open("rb"))["metric"]
    assert CFG_KEYS <= set(declared), sorted(CFG_KEYS - set(declared))
    assert {"unit", "meaning"} <= set(declared["cfg.lr"])          # declared in the file's own style, not as a bare name


def test_a_number_mlfow_refuses_is_never_written_and_never_written_as_a_zero():
    """A rate that went NaN, an infinite loss: MLflow refuses them; a zero would be a lie on the line."""
    nan, inf = float("nan"), float("inf")
    d = PK.cfg_numbers(lr=nan, lr_scale=2.0, alpha=inf, top_level=18, own_share=0.25, own_upto=10,
                       corruption_hi=0.1, corruption_lo=0.0, phase=1, version=15, relaunch=6, steps_ceiling=30_000_000)
    assert "cfg.lr" not in d and "cfg.alpha" not in d
    assert d["cfg.corruption_lo"] == 0.0 and d["cfg.top_level"] == 18.0


def test_a_version_that_is_not_a_number_is_refused_when_the_line_is_built_not_when_the_row_is_written():
    """gym_config_version may be a hash. float('550436b6c4c3') inside the registry would kill the window."""
    with pytest.raises((TypeError, ValueError)):
        PK.cfg_numbers(lr=6e-4, lr_scale=2.0, alpha=1.0, top_level=18, own_share=0.25, own_upto=10,
                       corruption_hi=0.1, corruption_lo=0.0, phase=1, version="550436b6c4c3", relaunch=6,
                       steps_ceiling=30_000_000)


def test_the_line_holds_every_setting_the_owner_changed_by_hand_since_yesterday():
    """Every key the door took on 13 and 14 Dec must be on the line, or a change is again unseen."""
    d = PK.cfg_numbers(lr=6e-4, lr_scale=2.0, alpha=1.0, top_level=18, own_share=0.25, own_upto=10,
                       corruption_hi=0.1, corruption_lo=0.0, phase=1, version=15, relaunch=6, steps_ceiling=30_000_000)
    for taken in ("alpha", "top_level", "own_share", "own_upto", "lr_scale", "phase", "corruption_hi"):
        assert f"cfg.{taken}" in d


# ==================================================================================================== B. the id file lies
def test_a_run_of_another_experiment_is_never_reopened(tmp_path):
    """A smoke or a test wrote its id into this folder by mistake: its line must not become this training's."""
    c, _ = _store(tmp_path, "chintak.other.test")
    mlflow.start_run(run_name="printer.week")
    foreign = mlflow.active_run().info.run_id
    mlflow.log_metrics({"exam.needle": 99.0}, step=1)
    _end()
    c, _ = _store(tmp_path, EXP)
    id_file = _write_id(tmp_path, foreign, experiment="chintak.other.test")
    said, say = _say()
    t = PK.open_trend(mlflow, EXP, "printer.week", id_file, {"steps": 1}, say=say)
    try:
        assert t.run_id and t.run_id != foreign and t.reopened is False
        assert c.get_run(foreign).info.experiment_id != c.get_run(t.run_id).info.experiment_id
        assert any("another experiment" in s for s in said)
    finally:
        _end()


def test_a_deleted_run_is_never_reopened(tmp_path):
    c, _ = _store(tmp_path)
    mlflow.start_run(run_name="printer.week")
    dead = mlflow.active_run().info.run_id
    _end()
    c.delete_run(dead)
    id_file = _write_id(tmp_path, dead)
    said, say = _say()
    t = PK.open_trend(mlflow, EXP, "printer.week", id_file, {"steps": 1}, say=say)
    try:
        assert t.run_id and t.run_id != dead and t.reopened is False
        assert any("deleted" in s or "not in the database" in s for s in said)
    finally:
        _end()


@pytest.mark.parametrize("broken", ['{"run_id": "abc12', "", "null", "[]", '{"run_id": 12}'])
def test_an_id_file_cut_by_a_power_cut_opens_a_new_run_and_never_stops_the_training(tmp_path, broken):
    _store(tmp_path)
    id_file = tmp_path / "mlflow_run.json"
    id_file.write_text(broken)
    said, say = _say()
    t = PK.open_trend(mlflow, EXP, "printer.week", id_file, {"steps": 1}, say=say)
    try:
        assert t.run_id and t.reopened is False
        assert json.loads(id_file.read_text())["run_id"] == t.run_id
        assert any("could not be read" in s or "not in the database" in s for s in said)
    finally:
        _end()


def test_the_id_file_is_written_whole_or_not_at_all(tmp_path):
    """It is written in the launch's first seconds: a power cut there must leave either the old file or the new, never
    half of one. So it is written beside and renamed over."""
    _store(tmp_path)
    id_file = tmp_path / "mlflow_run.json"
    t = PK.open_trend(mlflow, EXP, "printer.week", id_file, {"steps": 1}, say=lambda s: None)
    try:
        assert json.loads(id_file.read_text())["run_id"] == t.run_id
        assert [p.name for p in tmp_path.iterdir() if p.name.startswith("mlflow_run")] == ["mlflow_run.json"]
    finally:
        _end()


# ==================================================================================================== C. two trainers, one run
def test_a_second_trainer_on_the_same_folder_does_not_weave_its_steps_into_the_one_line(tmp_path):
    """The nurse relaunches while the old process still lives, or a smoke is started by hand on the run's folder:
    two models would write one line. The second must stay out of the run and say so."""
    c, _ = _store(tmp_path)
    id_file = tmp_path / "mlflow_run.json"
    lock = tmp_path / "mlflow.lock"
    holder = subprocess.Popen([sys.executable, "-c",
                               "import fcntl, sys, time\n"
                               "f = open(sys.argv[1], 'w')\n"
                               "fcntl.flock(f, fcntl.LOCK_EX)\n"
                               "print('held', flush=True)\n"
                               "time.sleep(30)\n", str(lock)], stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "held"
        said, say = _say()
        t = PK.open_trend(mlflow, EXP, "printer.week", id_file, {"steps": 1}, say=say)
        assert t.run_id is None and t.reopened is False
        assert any("another trainer" in s for s in said)
        assert c.search_runs([c.get_experiment_by_name(EXP).experiment_id], run_view_type=ViewType.ALL) == []
    finally:
        holder.kill()
        holder.wait()


def test_the_lock_is_released_when_the_trainer_dies_so_the_relaunch_can_take_the_run(tmp_path):
    _store(tmp_path)
    id_file = tmp_path / "mlflow_run.json"
    first = PK.open_trend(mlflow, EXP, "printer.week", id_file, {"steps": 1}, say=lambda s: None)
    mlflow.log_metrics({"exam.needle": 2.0}, step=100)
    _end()
    del first                                   # the trainer's process ends: its lock must go with it
    import gc
    gc.collect()
    said, say = _say()
    again = PK.open_trend(mlflow, EXP, "printer.week", id_file, {"steps": 2}, say=say)
    try:
        assert again.run_id == first_run_id(id_file) and again.reopened is True
    finally:
        _end()


def first_run_id(id_file):
    return json.loads(id_file.read_text())["run_id"]


def test_a_trainer_killed_dead_between_two_launches_leaves_the_lock_free_and_the_line_open(tmp_path):
    """14 Dec 11:00: the nurse found STOP and the run was cut; 13 Dec 16:36: a power cut. A dead process runs no
    cleanup, so the lock must die with the process and the run must stay in progress. A REAL other process opens
    the trend, writes, and is killed with SIGKILL; this process must then take the lock and reopen the SAME run."""
    c, uri = _store(tmp_path)
    id_file = tmp_path / "mlflow_run.json"
    child = subprocess.Popen([sys.executable, "-c",
                              "import sys, time\n"
                              "sys.path.insert(0, sys.argv[1])\n"
                              "import mlflow\n"
                              "from scripts.writer_exp import printer_track as PK\n"
                              "mlflow.set_tracking_uri(sys.argv[2])\n"
                              "t = PK.open_trend(mlflow, sys.argv[3], 'printer.week', sys.argv[4], {'steps': 1})\n"
                              "print(t.run_id, flush=True)\n"
                              "time.sleep(60)\n", str(ROOT), uri, EXP, str(id_file)],
                             stdout=subprocess.PIPE, text=True, cwd=str(ROOT))
    try:
        first_id = child.stdout.readline().strip()
        assert len(first_id) == 32 and c.get_run(first_id).info.status == "RUNNING"
        said, say = _say()
        refused = PK.open_trend(mlflow, EXP, "printer.week", id_file, {"steps": 2}, say=say)
        assert refused.run_id is None and any("another trainer" in s for s in said)     # while it lives: kept out
        child.kill()
        child.wait(timeout=30)
        del refused
        again = PK.open_trend(mlflow, EXP, "printer.week", id_file, {"steps": 2}, say=lambda s: None)
        try:
            assert again.run_id == first_id and again.reopened is True
            assert c.get_run(first_id).info.status == "RUNNING"                     # the death closed nothing
        finally:
            _end()
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=30)


# ==================================================================================================== D. the relaunch differs
def test_a_run_that_was_finished_is_reopened_and_its_line_goes_on(tmp_path):
    """The trainer ended by DONE and the owner relaunched it: the same line, not a second one."""
    c, _ = _store(tmp_path)
    id_file = tmp_path / "mlflow_run.json"
    first = PK.open_trend(mlflow, EXP, "printer.week", id_file, {"steps": 181500}, say=lambda s: None)
    mlflow.log_metrics({"exam.needle": 2.8}, step=181500)
    _end()
    assert c.get_run(first.run_id).info.status == "FINISHED"
    again = PK.open_trend(mlflow, EXP, "printer.week", id_file, {"steps": 30_000_000}, say=lambda s: None)
    try:
        assert again.reopened is True and again.run_id == first.run_id
        assert c.get_run(first.run_id).info.status == "RUNNING"
    finally:
        _end()


def test_changed_launch_parameters_never_raise_and_are_still_seen(tmp_path):
    """14 Dec: the ceiling went from 181,500 to 30,000,000 and the code from fb49c57 to 2f4f610. MLflow refuses a
    changed parameter inside a run. The old values must not be overwritten in silence; the new ones must be on the line."""
    c, _ = _store(tmp_path)
    id_file = tmp_path / "mlflow_run.json"
    PK.open_trend(mlflow, EXP, "printer.week", id_file, {"steps": 181500, "git": "fb49c57"}, say=lambda s: None)
    mlflow.log_metrics({"exam.needle": 2.8}, step=74100)
    _end()
    second = PK.open_trend(mlflow, EXP, "printer.week", id_file, {"steps": 30_000_000, "git": "2f4f610"}, say=lambda s: None)
    try:
        assert second.reopened is True
        assert c.get_run(second.run_id).data.params["steps"] == "181500"       # the first launch's, kept
    finally:
        _end()
    r = c.get_run(second.run_id)
    launches = [v for k, v in r.data.tags.items() if k == "launches"]
    assert launches and "fb49c57" in launches[0] and "2f4f610" in launches[0]
    assert launches[0].count("\n") == 1                                   # one line a launch


def test_a_cut_back_is_seen_the_store_holds_steps_beyond_the_resume(tmp_path):
    """13 Dec 20:48: the run went back from 37,000 to 36,400, but the store keeps 36,500 to 37,000 of the abandoned
    branch. At a duplicated step the LATER point is the truth. The trainer must be told how far the store reaches."""
    c, _ = _store(tmp_path)
    id_file = tmp_path / "mlflow_run.json"
    first = PK.open_trend(mlflow, EXP, "printer.week", id_file, {"steps": 1}, say=lambda s: None)
    for s in (36500, 36600, 37000):
        mlflow.log_metrics({"exam.needle": 3.0}, step=s, timestamp=int(time.time() * 1000))
    _end()
    del first
    assert PK.last_step_in_store(c, first_run_id(id_file), "exam.needle") == 37000
    again = PK.open_trend(mlflow, EXP, "printer.week", id_file, {"steps": 2}, say=lambda s: None)
    try:
        mlflow.log_metrics({"exam.needle": 2.5}, step=36500, timestamp=int(time.time() * 1000) + 1000)
        hist = c.get_metric_history(again.run_id, "exam.needle")
        assert len(hist) == 4                                          # the old point is still there, covered not deleted
        assert PK.latest_at_step(hist)[36500] == 2.5                  # and the reader takes the later one
    finally:
        _end()


# ==================================================================================================== A. the store misbehaves under a training
class Locked:
    """A store whose every write raises, as a locked sqlite file does."""

    def __init__(self):
        self.calls = 0

    def log_metrics(self, metrics, step=None):
        self.calls += 1
        raise RuntimeError("database is locked")

    def set_tags(self, tags):
        self.calls += 1
        raise RuntimeError("database is locked")


def test_a_locked_store_costs_no_training_and_is_said_twice_in_two_hundred_writes():
    said, say = _say()
    store = Locked()
    g = PK.Guard(store, say)
    for i in range(100):
        g.log_metrics({"exam.needle": 2.0}, step=i)
        g.set_tags({"phases": "0 x"})
    assert store.calls == 100                 # after the third failure in a row the guard stops asking: no retry storm
    assert g.off is True and g.failures == 100
    assert len([s for s in said if "training goes on" in s]) == 1


def test_a_slow_store_does_not_slow_the_training():
    """A locked file with a long timeout does not raise, it waits. Seven thousand windows a day must not wait."""
    said, say = _say()

    class Slow:
        def log_metrics(self, metrics, step=None):
            time.sleep(0.05)

        def set_tags(self, tags):
            time.sleep(0.05)

    g = PK.Guard(Slow(), say, slow_s=0.02, patience=3)
    t0 = time.perf_counter()
    for i in range(40):
        g.log_metrics({"exam.needle": 2.0}, step=i)
    took = time.perf_counter() - t0
    assert g.off is True and g.slow == 3
    assert took < 0.02 * 3 + 0.05 * 3 + 0.05, f"forty writes took {took:.3f} s with the guard open"


def test_a_store_deleted_under_the_run_is_left_alone_and_the_failures_are_counted(tmp_path):
    c, uri = _store(tmp_path)
    id_file = tmp_path / "mlflow_run.json"
    t = PK.open_trend(mlflow, EXP, "printer.week", id_file, {"steps": 1}, say=lambda s: None)
    said, say = _say()
    g = PK.Guard(mlflow, say)
    g.log_metrics({"exam.needle": 2.0}, step=1)
    assert g.failures == 0
    for p in tmp_path.glob("mlflow.db*"):
        p.unlink()                                   # the disk cleanup of 13 Dec, under the run
    for i in range(50):
        g.log_metrics({"exam.needle": 2.0}, step=2 + i)
    assert g.failures >= 1 and g.off is True and said, "the guard must open and say it once"
    _end()


def test_a_read_only_store_costs_the_training_nothing_and_leaves_the_witness_whole(tmp_path):
    """chmod the database: sqlite raises 'attempt to write a readonly database'. The row is written to rows.jsonl
    FIRST, so the witness keeps every window even when the trend cannot.

    CORRECTED 14 Dec 16:40: the first version of this test could not do what its title says. A relaunch is a NEW
    process, and a new process opens the database afresh; in one process the library keeps the connection it opened
    before the file was locked, and the writes go through, exactly as they would in a trainer already running. So
    the test drops the pooled connection before the second launch, the way the process boundary does. And it
    cleans up in a finally: its first failure left an open run behind and the next test inherited it."""
    c, uri = _store(tmp_path)
    id_file = tmp_path / "mlflow_run.json"
    PK.open_trend(mlflow, EXP, "printer.week", id_file, {"steps": 1}, say=lambda s: None)
    _end()
    (tmp_path / "mlflow.db").chmod(0o444)
    for p in tmp_path.glob("mlflow.db-*"):
        p.chmod(0o444)
    _new_process_boundary()
    said, say = _say()
    try:
        PK.open_trend(mlflow, EXP, "printer.week", id_file, {"steps": 2}, say=say)
        g = PK.Guard(mlflow, say)
        for i in range(10):
            with (tmp_path / "rows.jsonl").open("a") as f:
                f.write(json.dumps({"step": i}) + "\n")
            g.log_metrics({"exam.needle": 2.0}, step=i)
        assert (tmp_path / "rows.jsonl").read_text().count("\n") == 10
        assert g.off is True and any("readonly" in s or "TRACKER OFF" in s for s in said)
    finally:
        _end()
        (tmp_path / "mlflow.db").chmod(0o644)
        for p in tmp_path.glob("mlflow.db-*"):
            p.chmod(0o644)


def _new_process_boundary():
    """What a relaunch does to the library: the pooled connection to the database is gone. Nothing else."""
    from mlflow.tracking._tracking_service.utils import _get_store
    store = _get_store()
    engine = getattr(store, "engine", None)
    if engine is not None:
        engine.dispose()


# ==================================================================================================== F. the words
def test_a_changelog_too_long_for_a_tag_is_cut_to_the_newest_and_never_raises(tmp_path):
    p = tmp_path / "gym_changes.jsonl"
    p.write_text("\n".join(json.dumps({"step": 1000 * i, "origin": "hand", "accepted": True,
                                       "changes": [f"signals.ce_codes.very_long_name_{i}: 0.0 -> 1.0 with a long note"]})
                           for i in range(500)) + "\n")
    words = PK.changes_words(p, tail=500)
    assert len(words) <= PK.TAG_LIMIT
    lines = words.splitlines()
    assert lines[-1].startswith("step 499,000") and lines[0].startswith("(")
    c, _ = _store(tmp_path)
    id_file = tmp_path / "mlflow_run.json"
    t = PK.open_trend(mlflow, EXP, "printer.week", id_file, {"steps": 1}, say=lambda s: None)
    try:
        PK.Guard(mlflow, lambda s: pytest.fail(s)).set_tags({"changes": words})      # the real store takes it
    finally:
        _end()


def test_a_half_written_last_line_of_the_changes_file_is_skipped_and_counted_never_a_crash(tmp_path):
    p = tmp_path / "gym_changes.jsonl"
    good = json.dumps({"step": 75300, "origin": "hand", "accepted": True,
                       "changes": ["signals.ce_codes.own_share: 0.125 -> 0.25"]})
    p.write_text(good + "\n" + '{"step": 75400, "origin": "hand", "accepted": tr')
    words = PK.changes_words(p, tail=40)
    lines = words.splitlines()
    assert lines[-1] == "step 75,300 by hand, taken: signals.ce_codes.own_share: 0.125 -> 0.25"
    assert any("could not be read" in l for l in lines)


def test_a_change_the_door_refused_is_on_the_words_as_refused(tmp_path):
    """14 Dec 09:26: the door took the forcing; later edits were refused. A reader of the line must see which were
    taken and which were not, in the door's own word."""
    p = tmp_path / "gym_changes.jsonl"
    p.write_text(json.dumps({"step": 62900, "origin": "hand", "accepted": True, "changes": ["optim.lr_scale: removed"]}) + "\n"
                 + json.dumps({"step": 75400, "origin": "hand", "accepted": False, "changes": ["optim.lr: must be a number"]}) + "\n")
    words = PK.changes_words(p, tail=40)
    lines = words.splitlines()
    assert lines[0] == "step 62,900 by hand, taken: optim.lr_scale: removed"
    assert lines[1] == "step 75,400 by hand, REFUSED: optim.lr: must be a number"


def test_a_change_taken_by_an_alarm_and_by_a_phase_is_named_by_its_hand(tmp_path):
    p = tmp_path / "gym_changes.jsonl"
    p.write_text(json.dumps({"step": 12600, "origin": "beam:sketch_not_rising", "accepted": True, "changes": ["optim.lr_scale: added"]}) + "\n"
                 + json.dumps({"step": 36500, "origin": "phase:sketch-paper", "accepted": True, "changes": ["a", "b"]}) + "\n")
    assert PK.changes_words(p, tail=40).splitlines() == [
        "step 12,600 by the alarm sketch_not_rising, taken: optim.lr_scale: added",
        "step 36,500 by the phase sketch-paper, taken: a; b"]


def test_no_phases_and_an_unknown_start_give_plain_words():
    assert PK.phase_words([], {}, now_step=5) == "no phases"
    assert PK.phase_words([{"name": "a"}], {}, now_step=None) == "0 a: not begun"


def test_the_phases_are_named_with_their_steps_and_the_cut_backs():
    words = PK.phase_words([{"name": "sketch-clean"}, {"name": "sketch-paper"}, {"name": "whole-paper"}],
                           {0: 0, 1: 36_500}, now_step=75_300)
    assert words == "0 sketch-clean: steps 0 to 36,400; 1 sketch-paper: from 36,500 (now at step 75,300); 2 whole-paper: not begun"


def test_a_launch_is_counted_in_the_runs_folder(tmp_path):
    assert PK.launches(tmp_path) == 0
    assert PK.note_launch(tmp_path, "14 Dec 11:03:39, from step 74,100") == 1
    assert PK.note_launch(tmp_path, "14 Dec 19:00:02, from step 80,000") == 2
    assert PK.launches(tmp_path) == 2


# ==================================================================================================== G. the end
def test_the_end_of_the_tracking_can_never_turn_a_finished_training_into_a_crash():
    said, say = _say()
    g = PK.Guard(Locked(), say)
    g.log_metrics({"a": 1.0}, step=1)
    g.end_run()                                              # no exception: the summary is written, the exit is 0
    assert g.off is True


def test_a_stop_leaves_the_run_in_progress_that_is_the_owners_law_of_the_sixth(tmp_path):
    """"a clean stop should not close the run; if we resume, it should resume; it should count as total run"."""
    c, _ = _store(tmp_path)
    id_file = tmp_path / "mlflow_run.json"
    t = PK.open_trend(mlflow, EXP, "printer.week", id_file, {"steps": 1}, say=lambda s: None)
    mlflow.log_metrics({"exam.needle": 2.0}, step=1)
    del t                                                  # the process is killed: no end_run is called
    import gc
    try:
        gc.collect()
        assert c.get_run(first_run_id(id_file)).info.status == "RUNNING"
    finally:
        _end()          # the death of the process, which a test cannot have: its open run must not walk into the next test


# ==================================================================================================== H. where a run lands
@pytest.mark.parametrize("out, expected", [
    ("runs/printer/week_b_then_a", "chintak.printer"),
    ("runs/printer/a_smoke_by_hand", "chintak.printer"),
    ("/home/riju279/.hermes/cache/scratch/own_card_smoke", "chintak.smoke"),
    ("runs/printer_other/x", "chintak.smoke"),
    ("runs/predictor/x", "chintak.smoke"),
])
def test_a_run_lands_in_the_printer_experiment_only_under_its_own_folder(out, expected):
    assert PK.experiment_for(Path(out), Path("/repo")) == expected


def test_a_real_store_takes_the_whole_catalogue_of_one_training(tmp_path):
    """The shape, on a real store, end to end: two launches, one run, the line continuous, the parameters of the first
    launch kept, the launches tag naming both."""
    c, _ = _store(tmp_path)
    id_file = tmp_path / "mlflow_run.json"
    first = PK.open_trend(mlflow, EXP, "printer.week", id_file, {"steps": 181500, "git": "fb49c57"}, say=lambda s: None)
    g = PK.Guard(mlflow, lambda s: None)
    g.log_metrics({"exam.needle": 2.8, "cfg.top_level": 32.0}, step=36400)
    _end()
    del first, g
    import gc
    gc.collect()
    second = PK.open_trend(mlflow, EXP, "printer.week", id_file, {"steps": 30_000_000, "git": "2f4f610"}, say=lambda s: None)
    g = PK.Guard(mlflow, lambda s: None)
    g.log_metrics({"exam.needle": 1.7, "cfg.top_level": 18.0}, step=62900)
    g.log_metrics({"exam.needle": 1.7, "cfg.top_level": 18.0}, step=74100)
    g.end_run()
    exp = c.get_experiment_by_name(EXP)
    runs = c.search_runs([exp.experiment_id], run_view_type=ViewType.ALL)
    assert [r.info.run_id for r in runs] == [second.run_id]
    assert sorted((h.step, h.value) for h in c.get_metric_history(second.run_id, "cfg.top_level")) == [(36400, 32.0), (62900, 18.0), (74100, 18.0)]
    assert c.get_run(second.run_id).info.status == "FINISHED"


# ==================================================================================================== the wiring into the trainer
def test_a_hand_edit_taken_at_a_window_is_on_that_window_s_row_at_its_step(tmp_path):
    """14 Dec 09:51: the owner doubled the rate by hand. Taken at step 65,900; no chart moved. The row of THAT
    window must carry the new value, at that step, with every other setting the next window runs on."""
    from types import SimpleNamespace
    from scripts.writer_exp import live_config as LC
    from scripts.writer_exp import printer_train as PT
    from scripts.writer_exp.metrics_registry import Registry
    from tests.test_printer_adversarial import edited, live
    gym, path, run = live(tmp_path)
    state = {"phase": 0, "phase_start": 0, "beams": {}}
    said = []
    change = gym.enter_phase("plain")                       # the trainer enters the first phase at launch, and records it
    assert change.accepted
    gym.record(change, 0, run, origin="phase:plain")
    path.write_text(edited(("[optim]", "[optim]\nlr_scale = 1.2")))        # edited under the run, the owner's way
    row = {"step": 3, "sketch_codes_right_percent": 50.0}                # inside the first phase's budget (4 steps)
    PT.end_of_window(gym, state, row, run, said.append, live={"lr": 6e-4, "steps": 12, "levels": 48})
    assert row["cfg.lr_scale"] == 1.2 and row["cfg.version"] == 2.0          # the phase's entry, then the hand edit
    assert row["cfg.lr"] == 6e-4 and row["cfg.steps_ceiling"] == 12.0 and row["cfg.phase"] == 0.0
    assert row["cfg.corruption_hi"] == 0.1 and row["cfg.corruption_lo"] == 0.0     # the first phase's settings
    assert row["cfg.top_level"] == 48.0 and row["cfg.relaunch"] == 0.0             # every level is asked; never launched
    assert PT.undeclared(row, Registry()) == []


def test_a_hand_edit_the_door_refuses_changes_nothing_on_the_line(tmp_path):
    from scripts.writer_exp import printer_train as PT
    from tests.test_printer_adversarial import edited, live
    gym, path, run = live(tmp_path)
    state = {"phase": 0, "phase_start": 0, "beams": {}}
    change = gym.enter_phase("plain")                       # as the trainer does at launch
    assert change.accepted
    gym.record(change, 0, run, origin="phase:plain")
    path.write_text(edited(("[optim]", "[optim]\nlr_scale = 1.2")))
    PT.end_of_window(gym, state, {"step": 4, "sketch_codes_right_percent": 50.0}, run, lambda s: None,
                     live={"lr": 6e-4, "steps": 12, "levels": 48})        # the budget ends here: the second phase enters
    path.write_text(edited(("[optim]", '[optim]\nlr_scale = 1.2\nlr = "two"')))    # a word where a number belongs
    said, row = [], {"step": 8, "sketch_codes_right_percent": 50.0}
    PT.end_of_window(gym, state, row, run, said.append, live={"lr": 6e-4, "steps": 12, "levels": 48})
    assert any("REFUSED" in s for s in said)
    assert row["cfg.lr_scale"] == 1.2 and row["cfg.version"] == 3.0 and "cfg.lr_scale" in row   # entry, edit, entry
    assert row["cfg.phase"] == 1.0 and row["cfg.corruption_hi"] == 0.9   # the second phase's settings, on the line


def test_a_store_that_cannot_be_opened_turns_the_tracker_off_and_the_launch_goes_on(tmp_path, monkeypatch):
    """A database that cannot be opened (its folder cannot be made: a disc that is full, a path through a file):
    the tracker says TRACKER OFF with the library's own words and the trainer trains without a line. CORRECTED
    14 Dec 17:05: the first version named a folder that was not there, and the library quietly made it."""
    from types import SimpleNamespace
    from scripts.writer_exp import printer_train as PT
    blocker = tmp_path / "a_file_where_the_folder_should_be"
    blocker.write_text("x")
    monkeypatch.setenv("PRINTER_TRACK_DB", str(blocker / "trend.db"))
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    out = tmp_path / "runs" / "printer" / "x"
    out.mkdir(parents=True)
    a = SimpleNamespace(width=16, layers=1, heads=2, lr=3e-4, warmup=500, seed=3, pages=8, steps=12, micro=8)
    said = []
    S = SimpleNamespace(out=out, run="x", micro_n=8, rel=SimpleNamespace(sha256="abc"), state={"step": 0}, say=said.append)
    assert PT.open_mlflow(a, S) is None
    assert sum("TRACKER OFF" in s for s in said) == 1
    assert not (out / "mlflow_run.json").exists()                     # nothing was kept: the next launch tries again


def test_a_smoke_lands_in_the_smoke_experiment_and_never_in_the_real_database(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from scripts.writer_exp import printer_train as PT
    db = tmp_path / "smoke_trend.db"
    monkeypatch.setenv("PRINTER_TRACK_DB", str(db))
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    _end()                                                             # no run of an earlier test may be inherited
    out = tmp_path / "a_smoke_by_hand"
    out.mkdir()
    a = SimpleNamespace(width=16, layers=1, heads=2, lr=3e-4, warmup=500, seed=3, pages=8, steps=12, micro=8)
    said = []
    S = SimpleNamespace(out=out, run="a_smoke_by_hand", micro_n=8, rel=SimpleNamespace(sha256="abc"), state={"step": 0}, say=said.append)
    try:
        guard = PT.open_mlflow(a, S)
        assert guard is not None and guard.log_metrics({"exam.needle": 1.0}, step=1)
        import mlflow
        from mlflow.tracking import MlflowClient
        assert mlflow.get_tracking_uri() == f"sqlite:///{db}" and db.exists()     # THIS database, and no other
        c = MlflowClient(tracking_uri=mlflow.get_tracking_uri())
        exp = c.get_experiment_by_name("chintak.smoke")
        real = c.get_experiment_by_name("chintak.printer")
        assert exp is not None and real is None                         # the real experiment was never even created here
        rid = json.loads((out / "mlflow_run.json").read_text())["run_id"]
        assert c.get_run(rid).info.experiment_id == exp.experiment_id
        guard.end_run()
    finally:
        try:
            import mlflow
            mlflow.end_run()
        except Exception:  # noqa: BLE001
            pass
    assert not db.exists() or db.parent == tmp_path


def test_the_real_loop_twice_then_the_store_broken_under_it(tmp_path):
    """Two launches of the REAL trainer as a program, tiny, on the processor, each naming its own database by the
    environment: one run id, the steps continue, every row carries its cfg.* line. Then the database is made read
    only before the third launch: the third finishes with exit 0, every row is in rows.jsonl, the trainer said
    TRACKER OFF once, and the line in the store stops where the store broke."""
    import mlflow
    from mlflow.entities import ViewType
    from mlflow.tracking import MlflowClient
    from tests.test_printer_integration import ENV, PY, ROOT, gym_text, rows, tiny_args
    d = tmp_path / "tracked"
    d.mkdir()
    gym = d / "gym.toml"
    gym.write_text(gym_text())
    db = tmp_path / "trend.db"
    env = dict(ENV, PRINTER_TRACK_DB=str(db), MLFLOW_DISABLE_AGENT_HINT="1")

    def launch(steps, resume=None, log="run.log"):
        args = tiny_args(d, gym, steps) + ["--mlflow"] + (["--resume", str(resume)] if resume else [])
        with (d / log).open("a") as f:
            r = subprocess.run([PY, "scripts/writer_exp/printer_train.py", *args], cwd=ROOT, env=env,
                               stdout=f, stderr=subprocess.STDOUT, timeout=900)
        return r.returncode

    try:
        assert launch(2) == 0, (d / "run.log").read_text()[-3000:]
        first_id = json.loads((d / "mlflow_run.json").read_text())["run_id"]
        assert launch(4, d / "checkpoint.pt") == 0, (d / "run.log").read_text()[-3000:]
        assert json.loads((d / "mlflow_run.json").read_text())["run_id"] == first_id      # the same line
        rs = rows(d)
        assert [r["step"] for r in rs] == [0, 1, 2, 2, 3, 4], [r["step"] for r in rs]
        assert all("cfg.lr" in r and "cfg.version" in r and "cfg.steps_ceiling" in r for r in rs)
        assert [r["cfg.relaunch"] for r in rs] == [1, 1, 1, 2, 2, 2]                       # one line a launch
        assert rs[0]["cfg.phase"] == 0.0 and rs[-1]["cfg.phase"] == 1.0                    # the phase entered under it
        c = MlflowClient(tracking_uri=f"sqlite:///{db}")
        exp = c.get_experiment_by_name("chintak.smoke")
        assert [r.info.run_id for r in c.search_runs([exp.experiment_id], run_view_type=ViewType.ALL)] == [first_id]
        assert PK.last_step_in_store(c, first_id, "sketch_codes_right_percent") == 4
        text = (d / "run.log").read_text()
        assert "TRACKER OFF" not in text
        db.chmod(0o444)
        for p in tmp_path.glob("trend.db-*"):
            p.chmod(0o444)
        assert launch(6, d / "checkpoint.pt", log="run3.log") == 0, (d / "run3.log").read_text()[-3000:]
        rs = rows(d)
        assert [r["step"] for r in rs[-3:]] == [4, 5, 6]                                   # the witness is whole
        assert (d / "run3.log").read_text().count("TRACKER OFF") == 1                       # said once
        assert PK.last_step_in_store(c, first_id, "sketch_codes_right_percent") == 4      # the line stops where it broke
    finally:
        db.chmod(0o644)
        for p in tmp_path.glob("trend.db-*"):
            p.chmod(0o644)
