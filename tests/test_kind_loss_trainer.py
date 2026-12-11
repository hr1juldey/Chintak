"""The kind log's hook in the trainer (plan docs/design/KIND_LOSS_PLAN_2026-12-11.md, section 4.2).

A Run without a model: only what `note_kind` and `log_line` touch. The real `log_line` runs, with
the pieces that need a card or a feed replaced by fakes. Every test names the lie it catches.
"""
from __future__ import annotations

import ast
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from scripts.writer_exp import kind_loss as KL
from scripts.writer_exp import writer_train as W

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT / "scripts" / "writer_exp" / "writer_train.py").read_text(encoding="utf-8")


def lesson(hidden: int) -> SimpleNamespace:
    """A lesson whose hole holds `hidden` tokens: the hook reads its span and nothing else."""
    return SimpleNamespace(span=(4, 4 + hidden))


def note(run, loss, hidden=40, lang="python", source="pages", form="F1", level=32, swaps=(), surprise=False,
         d2=False, d3=False, d4=0.0):
    run.note_kind(torch.tensor(float(loss)), lesson(hidden), lang, source, form, level, swaps, surprise, d2, d3, d4)


def fake_run(tmp_path, step=100, dry=False):
    run = W.Run.__new__(W.Run)
    run.kinds, run.n_own = KL.Table(), 0
    run.out, run.step = tmp_path, step
    run.dev = None
    run.a = SimpleNamespace(dry_run=dry)
    run.one_pass, run.noise, run.own_frac = False, False, 0.125
    run.mrun, run.hist = None, []
    run.mixer = SimpleNamespace(state=dict, d_at=lambda s: 0.0, ramp="run")
    run.feed = SimpleNamespace(stats=dict)
    run.rec = SimpleNamespace(taught=4 * step, dropped={"no_row": 0})
    now = time.time()
    run.t_run, run.t_log, run.n, run.n_log, run.pause_s, run.taken = now, now, 4 * step, 4 * step, 0.0, 4 * step
    run.grad_norm, run.lr_now, run.last_loss = 1.0, 1e-4, 4.0
    run.temp_run, run.empty_since, run.slow_since = 0, None, None
    run.gb = 0.0
    run.hours = lambda: 0.0
    run.status = lambda *args, **kw: None
    return run


def line_env(monkeypatch):
    """What the real `log_line` hands to the log module, and what that module writes."""
    written, the_line = [], {"step": "the line module's own dict"}
    monkeypatch.setattr(W, "gpu_reading", lambda dev: (40, 0.0))
    monkeypatch.setattr(W, "reservoir_sizes", lambda feed: {"python_real": 1})
    monkeypatch.setattr(W, "stock_ok", lambda feed: True)
    monkeypatch.setattr(W.FL, "line", lambda *args: the_line)
    monkeypatch.setattr(W.FL, "slow_alert", lambda ln, since, now: (None, False))
    monkeypatch.setattr(W.FL, "write", lambda out, row: written.append(row))
    monkeypatch.setattr(W.FL, "alerts", lambda *args: [])
    monkeypatch.setattr(W.FL, "data_red_line", lambda ln, stock: None)
    return written, the_line


def test_t22_the_train_row_is_the_log_module_s_own_dict_and_the_kinds_row_comes_every_100_steps(monkeypatch, tmp_path):
    written, the_line = line_env(monkeypatch)
    run = fake_run(tmp_path, step=100)
    note(run, 2.0)
    run.log_line()
    rows, _ = KL.rows(tmp_path)
    assert written == [the_line] and written[0] is the_line        # no key added by the trainer
    assert len(rows) == 1 and rows[0]["step"] == 100 and rows[0]["lessons"] == 1
    assert rows[0]["mode"] == {"one_pass": False, "noise": False, "own_frac": 0.125}
    run.step = 120
    run.log_line()
    assert len(written) == 2 and len(KL.rows(tmp_path)[0]) == 1    # between the 100 steps: no kinds row
    run.step = 200
    run.log_line()
    assert [r["step"] for r in KL.rows(tmp_path)[0]] == [100, 200]


def test_t23_three_lessons_are_filed_once_each_with_their_own_loss(monkeypatch, tmp_path):
    run = fake_run(tmp_path)
    note(run, 2.0)
    note(run, 3.0, hidden=20, lang="c", source="synthetic", form="F2", level=33, d3=True)
    note(run, 4.0, hidden=68, lang="rust", source="real", form="F3", level=34, swaps=(3,))
    cells = run.kinds.row(100)["cells"]
    assert cells["form=F1|lang=python|clean|L32"] == [1, 2.0, 4.0] and cells["hole=64|clean|L32"] == [1, 2.0, 4.0]
    assert cells["form=F2|lang=c|disturbed|L33"] == [1, 3.0, 9.0] and cells["hole=32|disturbed|L33"] == [1, 3.0, 9.0]
    assert "flag=d3|L33" in cells
    assert cells["form=F3|lang=rust|disturbed|L34"] == [1, 4.0, 16.0] and cells["hole=128|disturbed|L34"] == [1, 4.0, 16.0]
    assert "flag=swap|L34" in cells
    assert sum(v[0] for k, v in cells.items() if k.startswith("form=")) == 3 == run.kinds.lessons


def test_t24_a_loss_that_is_not_a_number_files_nothing_and_counts_one_rejection(tmp_path):
    run = fake_run(tmp_path)
    note(run, float("nan"))
    note(run, float("inf"))
    assert run.kinds.cells == {} and run.kinds.lessons == 0 and run.kinds.rejected == 2


def test_t25_a_dry_run_writes_no_kinds_row_whatever_the_step(monkeypatch, tmp_path):
    written, _ = line_env(monkeypatch)
    run = fake_run(tmp_path, step=300, dry=True)
    run.log_line()
    assert len(written) == 1 and not (tmp_path / KL.FILE).exists()


def test_t26_a_resume_continues_the_sums_of_the_last_stretch_without_double_counting(tmp_path):
    def row_of(step, lessons):
        return {"step": step, "mode": {}, "lessons": lessons, "rejected": 0,
                "cells": {f"form=F1|lang=c|clean|L{step}": [lessons, 2.0 * lessons, 4.0 * lessons]}}
    for step, lessons in ((100, 10), (200, 20), (300, 30)):          # one stretch, then a crash past its checkpoint
        KL.write(tmp_path, row_of(step, lessons))
    run = fake_run(tmp_path, step=200)
    run.kinds = KL.base(tmp_path, 200)                              # the lessons after the checkpoint are replayed
    assert run.kinds.lessons == 20 and "form=F1|lang=c|clean|L200" in run.kinds.cells
    assert "form=F1|lang=c|clean|L300" not in run.kinds.cells       # never the row past the checkpoint
    note(run, 3.0, lang="c")
    assert run.kinds.lessons == 21 and run.kinds.cells["form=F1|lang=c|clean|L32"][0] == 1
    KL.write(tmp_path, row_of(250, 25))                             # the resumed run writes its own first row
    assert KL.base(tmp_path, 250).lessons == 25 and KL.base(tmp_path, 290).lessons == 25   # the last stretch only


def function_source(name: str) -> str:
    tree = ast.parse(SOURCE)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(SOURCE, node)
    raise AssertionError(f"no function {name}")


def test_t27_the_hook_stands_once_before_the_update_and_the_row_once_in_the_log_line():
    assert "--kind-loss" not in SOURCE                                     # the owner: always on, no switch
    loop = function_source("loop")
    assert SOURCE.count("self.note_kind(") == 1 and loop.count("self.note_kind(") == 1
    stop, hook, update = loop.index("RL-6: a loss that is not a number"), loop.index("self.note_kind("), loop.index("(loss / a.accum).backward()")
    assert stop < hook < update                                            # after the stop on a bad loss, before the update
    log_line = function_source("log_line")
    assert log_line.index("FL.write(self.out, self.ln)") < log_line.index("if not self.a.dry_run and self.step % KL.EVERY == 0:")
    assert log_line.count("KL.write(self.out, self.kinds.row(self.step") == 1
    assert SOURCE.count("self.kinds = KL.Table()") == 1
    assert SOURCE.count("self.kinds = KL.base(self.out, self.step)") == 1
    go = function_source("go")
    assert go.index("RESUMED from the checkpoint") < go.index("self.kinds = KL.base(self.out, self.step)") < go.index("self.loop()")


def test_t28_the_trainer_passes_the_flags_as_the_lesson_had_them(tmp_path):
    run = fake_run(tmp_path)
    note(run, 2.0, form="F1")
    note(run, 2.0, form="F1", swaps=(3,))
    note(run, 2.0, form="F1", d4=0.2)
    note(run, 2.0, form="F3", d4=0.2)
    note(run, 2.0, form="F2", d2=True, surprise=True)
    cells = run.kinds.row(1)["cells"]
    assert cells["form=F1|lang=python|clean|L32"][0] == 1              # the first lesson only
    assert cells["form=F1|lang=python|disturbed|L32"][0] == 2          # the swap, and F1's churn
    assert cells["form=F3|lang=python|clean|L32"][0] == 1              # F3 never carries the churn
    assert cells["form=F2|lang=python|disturbed|L32"][0] == 1 and "flag=surprise|L32" in cells


def test_t29_the_trainer_s_nesting_is_what_it_was():
    counts = {"for": 0, "if": 0}

    def walk(node, in_for=False, in_if=False):
        for child in ast.iter_child_nodes(node):
            for_now, if_now = in_for, in_if
            if isinstance(child, (ast.For, ast.AsyncFor)):
                counts["for"] += int(in_for)
                for_now = True
            if isinstance(child, ast.If):
                counts["if"] += int(in_if)
                if_now = True
            walk(child, for_now, if_now)

    walk(ast.parse(SOURCE))
    assert counts == {"for": 2, "if": 14}


def test_t30_an_own_lesson_is_read_from_the_counter_and_a_one_pass_lesson_sits_in_level_zero(tmp_path):
    run = fake_run(tmp_path)
    note(run, 2.0)
    run.n_own = 1
    note(run, 2.0, form="F1", level=35)
    note(run, 2.0, form="F1", level=35)
    cells = run.kinds.row(1)["cells"]
    assert "flag=own|L35" in cells and cells["flag=own|L35"][0] == 1
    run.one_pass = True
    note(run, 2.0, form="F2")
    assert "form=F2|lang=python|clean|L0" in run.kinds.row(2)["cells"]
    assert json.dumps(KL.rows(tmp_path)[0]) == "[]"                    # nothing written before a log line


def test_t31_real_lessons_from_the_real_maker_reach_the_table_with_their_true_hole(tmp_path):
    """The seam the fake lessons cannot show: the real maker builds a Lesson, and the hook reads its real span.
    A hole asked at 64 lands in the 64 bucket, one asked at 200 in the 256 bucket, F4's from-scratch hole in 16."""
    import random

    from scripts.writer_exp import data as D
    from scripts.writer_exp import feed_lessons as FLn
    from scripts.writer_exp import feed_types as FT

    class ByteTok:
        def encode(self, text):
            return [b + 1 for b in text.encode("utf-8")]

        def decode(self, ids):
            return bytes((int(i) - 1) % 256 for i in ids).decode("utf-8", "replace")

    maker = FLn.LessonMaker(ByteTok(), D.Markers(prefix=1001, suffix=1002, middle=1003, pad=1004))
    code = "def add(a, b):\n    return a + b\n\n\n" * 14          # 434 tokens: the maker refuses a longer page as too_long, before any hook sees it
    row = FT.Row(rid="synthetic|python|f|0", lang="python", source="synthetic", new_code=code, instruction="add the numbers")
    run = fake_run(tmp_path)
    for hole, form in ((64, "F1"), (200, "F1"), (16, "F4")):
        lesson = maker.make(row, 32, hole, form, random.Random(0))
        assert lesson.ok, lesson.reason
        assert lesson.span[1] - lesson.span[0] == hole                 # the maker keeps the hole it was asked for
        run.note_kind(torch.tensor(2.0 + hole / 100), lesson, "python", "synthetic", form, 32, (), False, False, False, 0.0)
    cells = run.kinds.row(1)["cells"]
    for key, value in (("hole=64|clean|L32", 2.64), ("hole=256|clean|L32", 4.0), ("hole=16|clean|L32", 2.16)):
        assert cells[key][0] == 1 and abs(cells[key][1] - value) < 1e-6 and abs(cells[key][2] - value * value) < 1e-5
    assert cells["form=F1|lang=python|clean|L32"][0] == 2 and cells["form=F4|lang=python|clean|L32"][0] == 1
    assert run.kinds.rejected == 0 and run.kinds.lessons == 3
