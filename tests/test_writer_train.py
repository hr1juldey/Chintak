"""Stage S7 and S6, `scripts/writer_exp/writer_train.py`: the red lines and the judges' readings by hand, and
the dry run of the whole pipeline without a model on a fake Hub (plan v2: A17, A18, A20, A26 at the pipeline
level; the real loop's kill-and-resume is S8 on the card)."""
from __future__ import annotations

import inspect
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.writer_exp import feed_sources as SRC    # noqa: E402
from scripts.writer_exp import feed_types as FT     # noqa: E402
from scripts.writer_exp import writer_train as W    # noqa: E402

CLEAN_LINE = {"loss": 4.0, "repeated": 0, "fatal": 0, "pace": 0.6, "lessons": 4000, "impatient": 0, "dry": {},
              "recent": {"lang": {"python": 34.0, "c": 33.0, "rust": 33.0}, "n": 2000}}


def test_judge_steps_follow_the_contract():
    assert W.judge_steps(1500) == [250, 500, 1000]
    assert W.judge_steps(3200) == [250, 500, 1000, 2000, 3000]


def test_band_gain_by_hand():
    assert W.band_gain([1.5, 2.5, 2.0], [2.0, 2.0, 2.0], 1, 3) == (0.0, 1)
    ent = [3.0] * 48
    ce = [3.0] * 48
    ce[27], ce[28], ce[29] = 1.0, 3.5, 3.2                 # level 28 gains 2, level 29 loses 0.5, level 30 loses 0.2
    assert W.band_gain(ce, ent, 28, 30) == (0.433, 1)


def test_a_short_frame_is_padded_to_a_page_and_a_long_one_refused():
    out = W.pad_frame(np.array([5, 6, 7]), 99)
    assert len(out) == 1024 and out[:3].tolist() == [5, 6, 7] and set(out[3:].tolist()) == {99}
    page = np.arange(1024)
    assert np.array_equal(W.pad_frame(page, 99), page)
    with pytest.raises(ValueError, match="over 1024"):
        W.pad_frame(np.arange(1025), 99)


def test_a_lesson_fits_when_its_context_and_hole_are_within_the_limit():
    lesson = FT.Lesson(ok=True, ctx=np.zeros(1000, dtype=np.int64), span=(300, 800))
    assert W.lesson_fits(lesson, 1792) and not W.lesson_fits(lesson, 1400)


def hist_of(*rows):
    return [{"step": s, "loss_before": l, "gain": g, "above": a} for s, l, g, a in rows]


def test_the_red_lines_by_hand():
    none = dict(ln=CLEAN_LINE, temp_run=0, gb=6.0, stock_everywhere=True, empty_minutes=0.0, gave_up_steps=0, hours=1.0)
    assert W.red_lines([], **none) is None
    assert W.red_lines(hist_of((1000, 5.0, -0.5, 2)), **none) is None                     # before the 2,000 judge: no verdict
    low = W.red_lines(hist_of((2000, 4.0, -0.2, 3)), **none)
    assert low is not None and low.startswith("RL-1: at the step-2,000 judge 3 of 13")
    assert W.red_lines(hist_of((2000, 4.0, -0.2, 4)), **none) is None                     # four levels: the line is not crossed
    memo = W.red_lines(hist_of((1000, 5.0, -0.5, 2), (2000, 4.5, -0.6, 5)), **none)       # loss down 0.5, gain not up
    assert memo is not None and memo.startswith("RL-2")
    assert W.red_lines(hist_of((1000, 5.0, -0.5, 2), (2000, 4.95, -0.6, 5)), **none) is None   # loss down 0.05 only
    settled = W.red_lines(hist_of((1000, 5.0, 0.10, 6), (2000, 4.5, 0.11, 6), (3000, 4.4, 0.12, 6), (4000, 4.3, 0.13, 6)), **none)
    assert settled is not None and settled.startswith("RL-3")
    assert W.red_lines(hist_of((1000, 5.0, 0.10, 6), (2000, 4.5, 0.11, 6), (3000, 4.4, 0.12, 6)), **none) is None   # only two after
    assert W.red_lines(hist_of((1000, 5.0, -0.1, 0), (2000, 4.5, 0.11, 6), (3000, 4.4, 0.12, 6), (4000, 4.3, 0.13, 6)), **none) is None
    gave = W.red_lines([], **{**none, "gave_up_steps": 1000})
    assert gave is not None and gave.startswith("RL-4") and W.red_lines([], **{**none, "gave_up_steps": 999}) is None
    assert W.red_lines([], **{**none, "ln": {**CLEAN_LINE, "repeated": 1}}).startswith("RL-5: 1 row")
    assert W.red_lines([], **{**none, "empty_minutes": 15.0}).startswith("RL-5: every reservoir")
    assert W.red_lines([], **{**none, "temp_run": 3}).startswith("RL-6: 83 C")
    assert W.red_lines([], **{**none, "gb": 11.0}).startswith("RL-6: 11.00 GB")
    assert W.red_lines([], **{**none, "ln": {**CLEAN_LINE, "loss": float("nan")}}).startswith("RL-6: a loss")
    assert W.red_lines([], **{**none, "hours": 14.0}).startswith("RL-7: 14 hours")
    assert W.red_lines([], **{**none, "hours": 13.99}) is None
    assert W.red_lines([], **{**none, "hours": 9.6}) is None and W.red_lines([], **{**none, "hours": 10.5}) is None   # no 09:30 clock
    # the 09:30 clock is gone: a run of 9 hours 20 minutes after a 02:30 start is not a stop
    assert W.red_lines([], **{**none, "hours": 9.33}) is None


def test_the_training_red_lines_can_be_turned_off_and_the_machine_ones_stay():
    """The switch --red-lines machine (the checks' control): RL-1 to RL-4 are not read; data, machine and clock lines are."""
    none = {"ln": CLEAN_LINE, "temp_run": 0, "gb": 6.0, "stock_everywhere": True, "empty_minutes": 0.0,
            "gave_up_steps": 0, "hours": 1.0}
    off = {**none, "training": False}
    low = hist_of((2000, 4.0, -0.2, 3))
    assert W.red_lines(low, **none).startswith("RL-1") and W.red_lines(low, **off) is None
    memo = hist_of((1000, 5.0, -0.5, 2), (2000, 4.5, -0.6, 5))
    assert W.red_lines(memo, **none).startswith("RL-2") and W.red_lines(memo, **off) is None
    assert W.red_lines(hist_of((1000, 5.0, -0.5, 2), (2000, 4.94, -0.6, 5)), **none) is None   # loss down 0.06: under the line's 0.10
    settled = hist_of((1000, 5.0, 0.10, 6), (2000, 4.5, 0.11, 6), (3000, 4.4, 0.12, 6), (4000, 4.3, 0.13, 6))
    assert W.red_lines(settled, **none).startswith("RL-3") and W.red_lines(settled, **off) is None
    assert W.red_lines([], **{**none, "gave_up_steps": 1000}).startswith("RL-4")
    assert W.red_lines([], **{**off, "gave_up_steps": 1000}) is None                  # RL-4 is a training red line
    assert W.red_lines(memo, **{**none, "training": True}).startswith("RL-2")         # off, the walk is the old one
    assert W.red_lines([], **{**off, "ln": {**CLEAN_LINE, "repeated": 1}}).startswith("RL-5: 1 row")
    assert W.red_lines([], **{**off, "empty_minutes": 15.0}).startswith("RL-5: every reservoir")
    assert W.red_lines([], **{**off, "temp_run": 3}).startswith("RL-6: 83 C")
    assert W.red_lines([], **{**off, "gb": 11.0}).startswith("RL-6: 11.00 GB")
    assert W.red_lines([], **{**off, "ln": {**CLEAN_LINE, "loss": float("nan")}}).startswith("RL-6: a loss")
    assert W.red_lines([], **{**off, "hours": 14.0}).startswith("RL-7: 14 hours")
    assert W.red_lines([], **{**off, "hours": 13.99}) is None


def test_the_red_lines_switch_is_off_unless_asked_and_is_read_where_the_loop_reads_the_red_lines():
    assert 'self.red_lines = str(getattr(a, "red_lines", "all"))' in inspect.getsource(W.Run.__init__)
    assert 'training=self.red_lines != "machine"' in inspect.getsource(W.Run.crossed)
    assert '"--red-lines", choices=("all", "machine"), default="all"' in inspect.getsource(W.main)


# ---- the dry run: the whole pipeline on a fake Hub, no model ---------------------------------------------
CODE = {
    "python": "def add(a, b):\n    return a + b\n\n\ndef mul(a, b):\n    return a * b\n\n\ndef main():\n    print(add(1, 2))\n    print(mul(3, 4))\n",
    "c": "int add(int a, int b) {\n    return a + b;\n}\n\nint mul(int a, int b) {\n    return a * b;\n}\n",
    "rust": "fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n\nfn mul(a: i32, b: i32) -> i32 {\n    a * b\n}\n",
}
FIX = {"python": "def add(a, b):\n    return a - b\n", "c": "int add(int a, int b) {\n    return a - b;\n}\n",
       "rust": "fn add(a: i32, b: i32) -> i32 {\n    a - b\n}\n"}
PINNED = {"c": "data-00000-of-00006.arrow", "python": "data-00002-of-00006.arrow", "rust": "data-00005-of-00006.arrow"}


def fake_hub(root: Path, n: int = 40, long_docs: bool = True) -> Path:
    """A small Hub in the real datasets' shapes: stack pages (whole 1,024-token pages when long_docs), NextCoder
    arrow files under their pinned names, the two real-commit parquet sets."""
    rnd = random.Random(5)
    for lang in FT.LANGS:
        docs = [f"// file {lang} {d}\n" + CODE[lang] * (40 + d % 3 if long_docs else rnd.randint(6, 9)) for d in range(60)]
        path = root / "data" / lang / "data-00000-of-00001.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table({"content": docs}), path)
    for lang in FT.LANGS:
        path = root / "microsoft--NextCoderDataset" / PINNED[lang]
        path.parent.mkdir(parents=True, exist_ok=True)
        prompt = [f"Rewrite the given {lang} program as per the following instruction.\nMake the add function subtract number {i}\n"
                  f"```{lang}\n{CODE[lang]}```\n" for i in range(n)]
        done = [f"```{lang}\n{FIX[lang]}// {i}\n```" for i in range(n)]
        table = pa.table({"prompt": prompt, "completion": done})
        with pa.OSFile(str(path), "wb") as handle:
            with ipc.new_file(handle, table.schema) as writer:
                writer.write_table(table, max_chunksize=8)
    def edits(name, lang_col, cols):
        base = root / name / "data"
        base.mkdir(parents=True, exist_ok=True)
        rows = {c: [] for c in [*cols, lang_col]}
        for lang in FT.LANGS:
            for i in range(n):
                vals = [f"{CODE[lang]}// v{i}\n", f"{FIX[lang]}// v{i}\n", f"fix the add function number {i}"]
                for c, v in zip(cols, vals):
                    rows[c].append(v)
                rows[lang_col].append(lang)
        pq.write_table(pa.table(rows), base / "a.parquet", row_group_size=16)
    edits("chargoddard--commitpack-ft-instruct-rated", "language", ["input", "output", "instruction"])
    edits("nuprl--EditPackFT-Multi", "lang", ["old_contents", "new_contents", "subject"])
    return root


@pytest.mark.skipif(not (ROOT / "data" / "stack_v2" / "eval_v2.npz").exists(), reason="the eval pages are not in this checkout")
def test_the_dry_run_teaches_from_every_source_and_language_and_serves_nothing_twice(tmp_path, monkeypatch):
    hub = fake_hub(tmp_path / "hub")
    monkeypatch.setenv("CODEC_V2_FAKE_HUB", str(hub))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(SRC, "PAGE_SKIP_DRY", 64)        # the fake Hub's files hold under 20 pages; the real bar is 8,192
    out = tmp_path / "dry"
    t0 = time.time()
    code = W.main(["--out", str(out), "--dry-run", "--max-lessons", "160", "--no-mlflow", "--data", str(ROOT / "data" / "stack_v2"),
                   "--write-data", str(tmp_path / "wd")])
    assert code == 0 and time.time() - t0 < 240
    rows = [json.loads(x) for x in (out / "train.jsonl").read_text().splitlines()]
    assert rows and all(r["repeated"] == 0 and r["fatal"] == 0 for r in rows)
    last = rows[-1]
    served = last["served"]
    assert served["n"] >= 60
    assert all(served["lang"][l] > 0 for l in FT.LANGS), served
    assert all(served["source"][s] > 0 for s in FT.SOURCES), served
    assert all(served["form"][f] > 0 for f in FT.FORMS), served
    assert last["dropped"]["too_long"] == 0                          # no lesson longer than the body reads
    assert (out / "ckpt" / "state.pt").exists() and "max-lessons" in (out / "STOP_REASON.txt").read_text()
    state = json.loads((out / "status.json").read_text())
    assert state["status"] == "stopped" and state["lessons"] == served["n"]
    # a resume goes on from the checkpoint and serves nothing the first stretch served
    first = torch_seen(out)
    W.main(["--out", str(out), "--dry-run", "--max-lessons", "60", "--no-mlflow", "--data", str(ROOT / "data" / "stack_v2"),
            "--write-data", str(tmp_path / "wd")])
    rows2 = [json.loads(x) for x in (out / "train.jsonl").read_text().splitlines()]
    assert rows2[-1]["repeated"] == 0 and rows2[-1]["served"]["n"] > served["n"]
    second = torch_seen(out)
    assert len(second) >= len(first) and first <= second              # the served set only grows: nothing twice
    # a resume by the owner's word (--ramp-restart) from a checkpoint of the first brake: given up, pushed to 0,
    # no windows (the first night's). The ramp starts over: the give-up and the offset are gone, d begins at 0
    import torch
    ck = out / "ckpt" / "state.pt"
    whole = torch.load(ck, map_location="cpu", weights_only=False)     # the file wraps the run's state under "state"
    whole["state"]["mixer"].update({"gave_up": True, "offset": -1.0, "holding": True, "hard_run": 0})
    for key in ("losses", "hard_ref", "seen_step"):
        whole["state"]["mixer"].pop(key, None)
    torch.save(whole, ck)
    was = whole["state"]["step"]
    W.main(["--out", str(out), "--dry-run", "--max-lessons", "20", "--no-mlflow", "--ramp-restart", "--data", str(ROOT / "data" / "stack_v2"),
            "--write-data", str(tmp_path / "wd")])
    rows3 = [json.loads(x) for x in (out / "train.jsonl").read_text().splitlines()]
    after = torch.load(ck, map_location="cpu", weights_only=False)["state"]["mixer"]
    assert rows3[-1]["repeated"] == 0 and rows3[-1]["ramp"] == "run" and rows3[-1]["d"] < 0.05
    assert after["gave_up"] is False and after["offset"] == 0.0 and after["holding"] is False
    assert after["held_steps"] == was - 400 and after["losses"] == []    # the clock begins at the clean steps; no line yet
    third = torch_seen(out)
    assert len(third) >= len(second) and second <= third


def test_a_trainer_pause_is_kept_out_of_the_pace():
    """A judge and a checkpoint are the trainer's own pauses: `paused` runs them and adds their seconds to the
    tally the next line leaves out of its pace."""
    r = object.__new__(W.Run)
    r.pause_s = 0.0
    r.paused(lambda: time.sleep(0.05))
    r.paused(lambda: time.sleep(0.02))
    assert 0.07 <= r.pause_s < 0.5


def torch_seen(out: Path) -> set:
    import torch
    return {int(x) for x in torch.load(out / "ckpt" / "state.pt", map_location="cpu", weights_only=False)["state"]["feed"]["seen"]}
