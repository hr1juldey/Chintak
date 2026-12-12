"""The phases of the training (the owner, 12 Dec, after the CLM README): each a harder form of the same
lesson, each with a gate written before it runs. Pure: rows in, a word out.

A phase ends by its gate: the needle stood still for its windows AND stands above its floor by the gate's
margin (the owner's fear: a run that sits under 70 or under 80 for a long time is not a pass). Or by its
step budget, and that is said in the log as what it is. A needle that sits ON its floor is never a pass:
that is the alarms' business, and the run does not move on in silence."""
from __future__ import annotations

import math

from scripts.writer_exp.beams import readings

WAIT, FLAT, FLOOR, BUDGET = "wait", "flat", "floor", "budget"


def settings(phase: dict) -> list[dict]:
    """The phase's settings as fixes: `set` a dotted path, `to` its value."""
    return [{"set": str(k), "to": v} for k, v in phase.get("set", {}).items()]


def due(phase: dict, rows: list[dict], step: int, phase_start: int) -> tuple[str, str]:
    """(WAIT | FLAT | FLOOR | BUDGET, the words for the log). FLAT and BUDGET end the phase."""
    g = phase.get("gate", {})
    ran = int(step) - int(phase_start)
    if ran < 0:
        return WAIT, f"the phase began at step {phase_start}, ahead of step {step}: no verdict until they agree"
    if int(phase.get("max_steps", 0)) > 0 and ran >= int(phase["max_steps"]):
        return BUDGET, f"the phase's budget is spent: {ran} steps"
    n, metric = int(g.get("windows", 1)), g.get("metric")
    vals = readings(rows, metric, n)
    least = int(g.get("min_steps", 0))
    if ran < least:
        return WAIT, f"the phase has run {ran} of its least {least} steps"
    if len(vals) < n or n < 2:
        return WAIT, f"{len(vals)} windows of {n} with a reading"
    if any(math.isnan(v) for v in vals):
        return WAIT, "a reading is not a number"
    moved = max(vals) - min(vals)
    tol = float(g.get("tolerance", 0.0))
    tol = tol * (sum(vals) / len(vals)) / 100.0 if g.get("percent") else tol
    if moved >= tol:
        return WAIT, f"the needle is still rising: {vals[-1]:g}, moved {moved:.4g} in {n} windows"
    above = g.get("above")
    if above is not None and min(vals) <= float(above):
        return FLOOR, f"the needle sits on its floor: {min(vals):g}, the gate asks above {above:g}. The alarms' business, not a pass"
    return FLAT, f"the needle stood still: {vals[-1]:g}, moved {moved:.4g} in {n} windows" + (
        "" if above is None else f", above {above:g}")
