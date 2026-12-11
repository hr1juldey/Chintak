"""The loss of every lesson, by kind (plan docs/design/KIND_LOSS_PLAN_2026-12-11.md, section 4.1).

Every test names the lie it tries to catch. The module needs no torch: these run on any CPU.
"""
from __future__ import annotations

import ast
import json
import math
import random
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.writer_exp import kind_loss as KL

ROOT = Path(__file__).resolve().parents[1]


def two_tables(a_lessons, b_lessons):
    a, b = KL.Table(), KL.Table()
    for level, loss, n in a_lessons:
        for _ in range(n):
            a.add(loss, 40, "F1", "python", "pages", level)
    for level, loss, n in b_lessons:
        for _ in range(n):
            b.add(loss, 40, "F1", "python", "pages", level)
    return a, b


def test_t1_an_empty_table_row_has_no_cells_and_no_lessons():
    row = KL.Table().row(100)
    assert row["cells"] == {} and row["lessons"] == 0 and row["rejected"] == 0
    assert row["step"] == 100


def test_t2_one_clean_lesson_lands_in_exactly_its_three_cells():
    t = KL.Table()
    assert t.add(2.5, 40, "F3", "python", "real", 32) is True
    want = {"form=F3|lang=python|clean|L32": [1, 2.5, 6.25],
            "source=real|clean|L32": [1, 2.5, 6.25],
            "hole=64|clean|L32": [1, 2.5, 6.25]}
    assert t.cells == want and t.lessons == 1 and t.rejected == 0


def test_t3_the_mix_trick_a_changed_level_mix_must_read_flat():
    a, b = two_tables([(28, 1.0, 90), (40, 5.0, 10)], [(28, 1.0, 10), (40, 5.0, 90)])
    got = KL.compare(a.cells, b.cells, "form=F1|lang=python|clean|")
    assert got["first"] == pytest.approx(3.0) and got["last"] == pytest.approx(3.0)
    assert got["change"] == pytest.approx(0.0) and got["verdict"] == "FLAT" and got["cells"] == 2
    pooled_a = (90 * 1.0 + 10 * 5.0) / 100
    pooled_b = (10 * 1.0 + 90 * 5.0) / 100
    assert pooled_a == pytest.approx(1.4) and pooled_b == pytest.approx(4.6)     # the trap, by hand


def test_t4_a_level_that_vanishes_is_not_counted():
    a, b = two_tables([(28, 1.0, 50), (40, 5.0, 50)], [(28, 1.0, 50)])
    got = KL.compare(a.cells, b.cells, "form=F1|", "clean|")
    assert got["cells"] == 1 and got["first"] == pytest.approx(1.0) and got["last"] == pytest.approx(1.0)


def test_t5_the_verdict_follows_the_sign_and_the_error():
    a, b = KL.Table(), KL.Table()
    for i in range(200):
        a.add(5.0 + (0.02 if i % 2 else -0.02), 40, "F1", "python", "pages", 32)
    for i in range(200):
        b.add(4.0 + (0.02 if i % 2 else -0.02), 40, "F1", "python", "pages", 32)
    fall = KL.compare(a.cells, b.cells, "form=F1|", "clean|")
    assert fall["verdict"] == "FALLS" and fall["change"] == pytest.approx(-1.0)
    rise = KL.compare(b.cells, a.cells, "form=F1|", "clean|")
    assert rise["verdict"] == "RISES"
    assert fall["se1"] == pytest.approx(fall["se2"]) and fall["se1"] > 0        # the same cells, the same spread
    assert rise["se1"] == pytest.approx(fall["se2"]) and rise["se2"] == pytest.approx(fall["se1"])
    assert fall["error"] == pytest.approx(math.sqrt(2) * fall["se1"]) and fall["error"] > 0
    c = KL.Table()
    for i in range(200):
        c.add(5.0 + (0.02 if i % 2 else -0.02) - 0.001, 40, "F1", "python", "pages", 32)
    still = KL.compare(a.cells, c.cells, "form=F1|", "clean|")
    assert still["verdict"] == "FLAT" and still["change"] == pytest.approx(-0.001)


def test_t6_too_few_lessons_say_too_few_and_never_a_number():
    assert KL.MIN_N == 10                                                 # the plan's number, not whatever the module holds
    a, b = two_tables([(28, 5.0, 9), (40, 4.0, 50)], [(28, 4.0, 50), (40, 9.0, 9)])
    got = KL.compare(a.cells, b.cells, "form=F1|", "clean|")
    assert got["cells"] == 0 and got["verdict"] == "TOO FEW" and got["first"] is None and got["last"] is None
    thin, fat = two_tables([(28, 5.0, 200), (40, 5.0, 4)], [(28, 4.0, 200), (40, 1.0, 200)])
    got = KL.compare(thin.cells, fat.cells, "form=F1|", "clean|")
    assert got["cells"] == 1 and got["change"] == pytest.approx(-1.0)        # level 40 was thin in ONE window


def test_t7_a_loss_that_is_not_a_number_is_rejected_and_counted():
    t = KL.Table()
    for bad in (math.nan, math.inf, -math.inf, "oops", None):
        assert t.add(bad, 40, "F1", "python", "pages", 32) is False
    assert t.rejected == 5 and t.cells == {} and t.lessons == 0


def test_t8_a_lesson_with_nothing_hidden_is_rejected():
    t = KL.Table()
    assert t.add(2.0, 0, "F1", "python", "pages", 32) is False
    assert t.add(2.0, 2000, "F1", "python", "pages", 32) is False            # more than the frame
    assert t.rejected == 2 and t.cells == {}


@pytest.mark.parametrize("hidden, size", [(1, 16), (16, 16), (17, 32), (32, 32), (33, 64), (64, 64), (65, 128),
                                          (128, 128), (129, 256), (256, 256), (257, 512), (512, 512), (513, 1024),
                                          (1024, 1024)])
def test_t9_hole_bucket_edges(hidden, size):
    assert KL.bucket(hidden) == size


def test_t10_a_disturbed_lesson_is_never_clean_and_carries_its_flags():
    t = KL.Table()
    t.add(3.0, 40, "F1", "python", "pages", 32, swap=True, d2=True)
    assert not any("clean" in k for k in t.cells)
    assert "flag=swap|L32" in t.cells and "flag=d2|L32" in t.cells
    assert "form=F1|lang=python|disturbed|L32" in t.cells


def test_t11_d4_disturbs_an_f1_lesson_only():
    t = KL.Table()
    t.add(3.0, 40, "F1", "python", "pages", 32, d4=0.2)
    t.add(3.0, 40, "F3", "python", "real", 32, d4=0.2)
    assert "form=F1|lang=python|disturbed|L32" in t.cells and "flag=d4|L32" in t.cells
    assert "form=F3|lang=python|clean|L32" in t.cells


def test_t12_a_surprise_alone_is_clean_and_sits_under_its_flag():
    t = KL.Table()
    t.add(3.0, 40, "F2", "c", "synthetic", 35, surprise=True)
    assert "form=F2|lang=c|clean|L35" in t.cells and "flag=surprise|L35" in t.cells
    assert not any("disturbed" in k for k in t.cells)


def test_t13_rows_are_cumulative_and_every_cell_can_carry_a_variance():
    rng, t, last = random.Random(7), KL.Table(), None
    for i in range(1, 301):
        t.add(rng.uniform(0.5, 6.0), rng.choice((12, 40, 90, 300)), rng.choice(("F1", "F2", "F3", "F4")),
              rng.choice(("python", "c", "rust")), rng.choice(("pages", "real", "synthetic")), rng.randrange(28, 41))
        row = t.row(i)
        for k, (n, s, q) in row["cells"].items():
            assert q >= s * s / n - 1e-4, (k, n, s, q)      # a sum rounded to 6 decimals moves its square by a few millionths
            if last:
                ln, ls, lq = last["cells"].get(k, (0, 0.0, 0.0))
                assert n >= ln and s >= ls and q >= lq, (k, last["cells"].get(k), (n, s, q))
        last = row


def test_t14_every_lesson_is_in_exactly_one_value_of_every_axis():
    rng, t = random.Random(11), KL.Table()
    langs, sources, forms = ("python", "c", "rust"), ("pages", "real", "synthetic"), ("F1", "F2", "F3", "F4")
    for i in range(300):
        t.add(1.0 + (i % 7) * 0.3, rng.choice((10, 40, 70, 200, 400)), rng.choice(forms), rng.choice(langs),
              rng.choice(sources), rng.randrange(28, 41), swap=(i % 5 == 0), d2=(i % 3 == 0), surprise=(i % 17 == 0))
    row = t.row(300)
    tot = lambda pre: sum(v[0] for k, v in row["cells"].items() if k.startswith(pre))
    assert tot("form=") == tot("source=") == tot("hole=") == row["lessons"] == 300
    assert {k.split("|")[1] for k in row["cells"] if k.startswith("form=")} == {f"lang={x}" for x in langs}
    assert KL.lies(row) == []
    broken = json.loads(json.dumps(row))
    broken["lessons"] = 299
    assert KL.lies(broken) == ["form counts 300 against 299 lessons", "source counts 300 against 299 lessons",
                               "hidden size counts 300 against 299 lessons"]


def test_t15_the_base_is_taken_after_the_last_restart(tmp_path):
    for step, lessons in ((100, 10), (200, 20), (300, 30), (250, 25), (350, 35)):
        KL.write(tmp_path, {"step": step, "mode": {}, "lessons": lessons, "rejected": 0,
                            "cells": {f"form=F1|lang=c|clean|L{step}": [lessons, 1.0 * lessons, 1.0 * lessons]}})
    assert KL.base(tmp_path, 260).lessons == 25 and "form=F1|lang=c|clean|L250" in KL.base(tmp_path, 260).cells
    assert KL.base(tmp_path, 90).lessons == 0 and KL.base(tmp_path, 400).lessons == 35
    assert KL.base(tmp_path / "nowhere", 400).lessons == 0
    rows, skipped = KL.rows(tmp_path)
    assert [r["step"] for r in rows] == [250, 350] and skipped == 0


def test_t16_a_one_pass_lesson_sits_in_level_zero():
    t = KL.Table()
    t.add(3.0, 40, "F1", "python", "pages", 32, one_pass=True)
    assert [k for k in t.cells if k.startswith("form=")] == ["form=F1|lang=python|clean|L0"]


def test_t17_rounding_keeps_a_small_fall_visible():
    a, b = KL.Table(), KL.Table()
    for _ in range(100):
        a.add(1.0, 40, "F1", "python", "pages", 32)
        b.add(1.01, 40, "F1", "python", "pages", 32)
    got = KL.compare(a.row(1)["cells"], b.row(2)["cells"], "form=F1|", "clean|")
    assert abs(got["change"] - 0.01) < 1e-6


def test_t18_the_module_imports_with_torch_blocked():
    code = "import sys; sys.modules['torch'] = None; import scripts.writer_exp.kind_loss as K; print(K.EVERY)"
    out = subprocess.run([sys.executable, "-c", code], check=False, cwd=ROOT, capture_output=True, text=True,
                         env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin"})
    assert out.returncode == 0 and out.stdout.strip() == "100", out.stderr     # the owner's window: every 100 steps


def test_t19_the_same_lessons_give_the_same_bytes_in_any_order(tmp_path):
    lessons, r = [], random.Random(5)
    for _ in range(50):
        lessons.append((r.uniform(1, 5), r.choice((10, 40, 300)), r.choice(("F1", "F3")), r.choice(("c", "rust")),
                        r.randrange(28, 41), r.random() < 0.5))
    a, b = KL.Table(), KL.Table()
    for loss, hidden, form, lang, level, swap in lessons:
        a.add(loss, hidden, form, lang, "pages", level, swap=swap)
    for loss, hidden, form, lang, level, swap in reversed(lessons):           # the same lessons, taught the other way round
        b.add(loss, hidden, form, lang, "pages", level, swap=swap)
    assert json.dumps(a.row(9), sort_keys=True) == json.dumps(b.row(9), sort_keys=True)
    assert json.dumps(a.row(9)) == json.dumps(b.row(9))                       # and the cells come out sorted
    one, two = tmp_path / "one", tmp_path / "two"
    one.mkdir()
    two.mkdir()
    KL.write(one, a.row(9))
    KL.write(two, dict(reversed(list(b.row(9).items()))))                    # another key order in, the same bytes out
    assert (one / KL.FILE).read_text() == (two / KL.FILE).read_text()


def test_t20_the_own_flag_reads_the_counter_and_never_a_second_draw():
    t = KL.Table()
    t.add(2.0, 40, "F1", "python", "pages", 32, own_counter=0)
    t.add(2.0, 40, "F1", "python", "pages", 32, own_counter=1)
    t.add(2.0, 40, "F1", "python", "pages", 32, own_counter=1)
    assert sum(v[0] for k, v in t.cells.items() if k == "flag=own|L32") == 1
    t.add(2.0, 40, "F1", "python", "pages", 32, own_counter=0)                # a new run: the counter starts over
    assert sum(v[0] for k, v in t.cells.items() if k == "flag=own|L32") == 1 and t.own_seen == 0
    t.add(2.0, 40, "F1", "python", "pages", 32, own_counter=1)
    assert sum(v[0] for k, v in t.cells.items() if k == "flag=own|L32") == 2


def test_t21_a_window_whose_later_count_is_smaller_is_refused():
    with pytest.raises(ValueError):
        KL.window({"a": [10, 1.0, 1.0]}, {"a": [9, 1.0, 1.0]})
    assert KL.window({}, {"a": [10, 1.0, 1.0]}) == {"a": [10, 1.0, 1.0]}
    assert KL.window({"a": [10, 3.0, 1.0]}, {"a": [10, 3.0, 1.0]}) == {}


def test_t22_a_damaged_row_is_skipped_and_counted(tmp_path):
    KL.write(tmp_path, {"step": 100, "mode": {}, "lessons": 1, "rejected": 0, "cells": {"a": [1, 1.0, 1.0]}})
    (tmp_path / KL.FILE).open("a").write("not json at all\n")
    KL.write(tmp_path, {"step": 200, "mode": {}, "lessons": 2, "rejected": 0, "cells": {"a": [2, 2.0, 2.0]}})
    KL.write(tmp_path, {"step": 300, "mode": {}, "lessons": 3, "rejected": 0, "cells": {"a": "oops"}})
    rows, skipped = KL.rows(tmp_path)
    assert [r["step"] for r in rows] == [100, 200] and skipped == 2
    assert KL.at(rows, 150) == {"a": [1, 1.0, 1.0]} and KL.at(rows, 50) == {} and KL.at(rows, 999) == {"a": [2, 2.0, 2.0]}


def test_t32_needles_pick_one_kind_out_of_a_full_table():
    a, b = KL.Table(), KL.Table()
    for _ in range(100):
        for loss, form, lang in ((1.0, "F1", "python"), (5.0, "F2", "python"), (9.0, "F1", "c")):
            a.add(loss, 40, form, lang, "pages", 32)
        for loss, form, lang in ((2.0, "F1", "python"), (4.0, "F2", "python"), (3.0, "F1", "c")):
            b.add(loss, 40, form, lang, "pages", 32)
    got = KL.compare(a.cells, b.cells, "form=F1|lang=python|")
    assert got["cells"] == 1 and got["first"] == 1.0 and got["last"] == 2.0 and got["change"] == 1.0
    got = KL.compare(a.cells, b.cells, "lang=python|")
    assert got["cells"] == 2 and got["first"] == 3.0 and got["last"] == 3.0 and got["verdict"] == "FLAT"
    got = KL.compare(a.cells, b.cells, "form=F1|")
    assert got["cells"] == 2 and got["first"] == 5.0 and got["last"] == 2.5 and got["verdict"] == "FALLS"


def test_t33_the_new_module_has_no_loop_inside_a_loop_and_no_branch_inside_a_branch():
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

    walk(ast.parse((ROOT / "scripts" / "writer_exp" / "kind_loss.py").read_text()))
    assert counts == {"for": 0, "if": 0}
