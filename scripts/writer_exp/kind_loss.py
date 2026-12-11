"""The loss of every lesson, by kind (plan docs/design/KIND_LOSS_PLAN_2026-12-11.md).

Why. The trainer kept one loss a step, mixed over four lesson kinds and over disturbances whose
rate waves. A mix that changes then reads as a model that moves. This module keeps every lesson's
own loss, taken BEFORE its update, in cumulative cells. A window is a later row minus an earlier
row. Two windows of one kind are compared over the same languages and the same levels, clean
lessons against clean lessons, every cell weighing the same.

What it is. A log and nothing else. No torch, no threads, no clock, no randomness: the same
lessons give the same bytes. Nothing here changes what a model is fed.

A cell is [n, sum, sum of squares] under a key:
  form=F3|lang=python|clean|L32     the lesson's form, language, class and taught level
  source=real|clean|L32
  hole=64|clean|L32                 the hole's tokens: a bucket holds at most its name
  flag=swap|L32                     each disturbance the lesson had, and own

The class is clean when the lesson has none of swap, D2, D3, D4. A surprise alone does not
disturb: it only raises the chance of the others. D4 is cut into F1 frames alone, so it
disturbs an F1 lesson only. A one-pass lesson sits in level 0.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

FILE = "kinds.jsonl"
EVERY = 100                 # a row every 100 optimizer steps (the owner, 11 December)
MIN_N = 10                  # lessons a cell needs in BOTH windows before it is read
SIZES = (16, 32, 64, 128, 256, 512, 1024)
DISTURBING = ("swap", "d2", "d3", "d4")
ROUND = 6
FALLS, FLAT, RISES, TOO_FEW = "FALLS", "FLAT", "RISES", "TOO FEW"
EMPTY = (0, 0.0, 0.0)


def bucket(hidden) -> int | None:
    """The bucket of a hole of `hidden` tokens: the first size it fits. None when empty or over the frame."""
    for size in SIZES:
        if 1 <= int(hidden) <= size:
            return size
    return None


class Table:
    """The cumulative cells since the start of the run folder, or since its resume base."""

    def __init__(self, cells: dict | None = None, lessons: int = 0, rejected: int = 0):
        self.cells: dict = {k: list(v) for k, v in (cells or {}).items()}
        self.lessons, self.rejected, self.own_seen = int(lessons), int(rejected), 0

    def add(self, loss, hidden, form, lang, source, level, swap=False, d2=False, d3=False, d4=0.0,
            surprise=False, own_counter=None, one_pass=False) -> bool:
        """File one lesson. False when it is rejected (a loss that is not a finite number, nothing hidden):
        counted, never filed. `own_counter` is the trainer's count of own lessons: it moved, so the lesson
        was own. The chance itself is never drawn a second time."""
        try:
            value = float(loss)
        except (TypeError, ValueError):
            value = math.nan
        size = None if hidden is None else bucket(hidden)
        if not math.isfinite(value) or size is None:
            self.rejected += 1
            return False
        flags = tuple(name for name, on in (("swap", swap), ("d2", d2), ("d3", d3),
                                            ("d4", form == "F1" and float(d4 or 0.0) > 0.0), ("surprise", surprise)) if on)
        own = False
        if own_counter is not None:
            own = int(own_counter) > self.own_seen
            self.own_seen = int(own_counter)
        kind = "disturbed" if any(name in DISTURBING for name in flags) else "clean"
        lv = 0 if one_pass else int(level)
        keys = [f"form={form}|lang={lang}|{kind}|L{lv}", f"source={source}|{kind}|L{lv}", f"hole={size}|{kind}|L{lv}"]
        keys += [f"flag={name}|L{lv}" for name in flags]
        if own:
            keys.append(f"flag=own|L{lv}")
        for key in keys:
            cell = self.cells.setdefault(key, [0, 0.0, 0.0])
            cell[0] += 1
            cell[1] += value
            cell[2] += value * value
        self.lessons += 1
        return True

    def row(self, step: int, mode: dict | None = None) -> dict:
        """One line of the file: cumulative, rounded, keys sorted (the same lessons give the same bytes)."""
        return {"step": int(step), "mode": dict(mode or {}), "lessons": self.lessons, "rejected": self.rejected,
                "cells": {k: [v[0], round(v[1], ROUND), round(v[2], ROUND)] for k, v in sorted(self.cells.items())}}

    @classmethod
    def from_row(cls, row: dict) -> Table:
        return cls(row.get("cells") or {}, row.get("lessons") or 0, row.get("rejected") or 0)


def write(folder, row: dict) -> Path:
    """Append one row to the run folder's kinds.jsonl."""
    path = Path(folder) / FILE
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
    return path


def _whole(row) -> bool:
    """A row that can be read: an integer step and cells of three numbers each."""
    if not isinstance(row, dict) or not isinstance(row.get("step"), int) or isinstance(row.get("step"), bool):
        return False
    cells = row.get("cells")
    if not isinstance(cells, dict):
        return False
    return all(isinstance(v, list) and len(v) == 3 and all(isinstance(x, (int, float)) for x in v)
               for v in cells.values())


def rows(folder) -> tuple[list, int]:
    """The rows AFTER THE LAST RESTART (a resume writes smaller steps again), and the damaged rows skipped."""
    path = Path(folder) / FILE
    if not path.exists():
        return [], 0
    good, skipped = [], 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            row = None
        if _whole(row):
            good.append(row)
        else:
            skipped += 1
    start = 0
    for i in range(1, len(good)):
        if good[i]["step"] < good[i - 1]["step"]:
            start = i
    return good[start:], skipped


def base(folder, upto_step: int) -> Table:
    """Continue from the last row at or before `upto_step`. A resume replays the lessons after its checkpoint,
    so a later row would count them twice."""
    last = None
    for row in rows(folder)[0]:
        if row["step"] <= int(upto_step):
            last = row
    return Table.from_row(last) if last is not None else Table()


def at(rows: list, step: int) -> dict:
    """The cells of the last row at or before a step; none: an empty dict."""
    out: dict = {}
    for row in rows:
        if row["step"] <= int(step):
            out = row["cells"]
    return out


def window(lo: dict, hi: dict) -> dict:
    """One window's [n, sum, sumsq] a cell: the later row minus the earlier one."""
    out: dict = {}
    for key, cell in hi.items():
        before = lo.get(key, EMPTY)
        n = cell[0] - before[0]
        if n < 0:
            raise ValueError(f"cell {key}: {n} lessons in the window: the later row counts less than the earlier one")
        if n > 0:
            out[key] = [n, cell[1] - before[1], cell[2] - before[2]]
    return out


def _spread(n: float, s: float, q: float) -> tuple:
    """(mean, variance of that mean) of one cell, from its [n, sum, sumsq]."""
    mean = s / n
    return mean, (max((q - s * s / n) / (n - 1), 0.0) / n if n > 1 else 0.0)


def compare(a: dict, b: dict, *needles, min_n: int = MIN_N) -> dict:
    """Window a against window b over the cells whose key holds every needle. Only a cell with `min_n`
    lessons in BOTH windows counts, and every cell weighs the same: counts cannot dominate. The error is
    that of the plain average over independent cells."""
    out = {"cells": 0, "n1": 0, "n2": 0, "first": None, "last": None, "se1": None, "se2": None,
           "change": None, "error": None}
    means, variances = ([], []), ([], [])
    for key in sorted(a):
        if key not in b or not all(needle in key for needle in needles):
            continue
        (n1, s1, q1), (n2, s2, q2) = a[key], b[key]
        if n1 < min_n or n2 < min_n:
            continue
        m1, v1 = _spread(n1, s1, q1)
        m2, v2 = _spread(n2, s2, q2)
        means[0].append(m1)
        means[1].append(m2)
        variances[0].append(v1)
        variances[1].append(v2)
        out["cells"] += 1
        out["n1"] += n1
        out["n2"] += n2
    kept = out["cells"]
    if kept:
        out["first"], out["last"] = sum(means[0]) / kept, sum(means[1]) / kept
        out["se1"], out["se2"] = math.sqrt(sum(variances[0])) / kept, math.sqrt(sum(variances[1])) / kept
        out["change"] = out["last"] - out["first"]
        out["error"] = math.sqrt(sum(variances[0]) + sum(variances[1])) / kept
    out["verdict"] = verdict(out["change"], out["error"], kept)
    return out


def verdict(change, error, cells: int) -> str:
    """FALLS below minus two errors, RISES above plus two, FLAT between, TOO FEW with no cell."""
    if not cells:
        return TOO_FEW
    if change < -2.0 * error:
        return FALLS
    return RISES if change > 2.0 * error else FLAT


def lies(row: dict) -> list:
    """A counter that disagrees with the lessons is a lie (the owner's rule A22): the form, the source and
    the hidden-size counts of a row must each equal its lessons. The mismatches are returned."""
    out = []
    for name, prefix in (("form", "form="), ("source", "source="), ("hidden size", "hole=")):
        total = sum(int(v[0]) for k, v in (row.get("cells") or {}).items() if k.startswith(prefix))
        if total != int(row.get("lessons") or 0):
            out.append(f"{name} counts {total} against {row.get('lessons')} lessons")
    return out
