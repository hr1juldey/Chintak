"""The beams: rules over the rows of the windows so far, and the owner's ladder of answers.
Pure: rows in, events out. `state` remembers each beam's place on its ladder; pass the same dict every window."""
from __future__ import annotations

import math


def ladder(b: dict, f: int) -> tuple[str, str, dict | None]:
    """The owner's ladder, in his order: tell for a while, then apply the pre-planned fixes one by one and
    watch after each, then tell again, and stop only as the last resort. `f` is how many windows in a row the
    beam has fired. Returns what to do, the words for the log, and the fix to apply (or None)."""
    tell_for, watch, again = int(b.get("tell_for", 10)), int(b.get("watch_after", 6)), int(b.get("tell_again", 10))
    cascade, stops = b.get("cascade", []), b.get("then", "notify") == "stop"
    if f <= tell_for:
        return "notify", f"telling, window {f} of {tell_for}", None
    if cascade:
        j, r = divmod(f - tell_for - 1, watch + 1)
        if j < len(cascade):
            if r == 0:
                return "apply", f"fix {j + 1} of {len(cascade)}: {cascade[j].get('note', cascade[j]['set'])}", cascade[j]
            return "notify", f"watching fix {j + 1} of {len(cascade)}, window {r} of {watch}", None
        spent = f - (tell_for + len(cascade) * (watch + 1))
        if stops and spent > again:
            return "stop", "every fix was tried and it told again. Stopping, the last resort", None
        return "notify", f"the fixes are spent. Telling again, window {min(spent, again)} of {again}", None
    spent = f - tell_for
    if stops and spent > again:
        return "stop", "no fix is planned and it told. Stopping, the last resort", None
    return "notify", f"telling. No fix is planned for this alarm, window {min(spent, again)} of {again}", None


def as_number(v) -> float | None:
    """A reading as a number, or None when it is none: no value, a word, any other thing."""
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def readings(rows: list[dict], metric, n: int) -> list[float]:
    """A metric's numbers in the last `n` rows that HAVE one. A key present with no value (a window without
    an exam) is not a reading, and neither is a word. The alarms and the phases' gates both read through
    this."""
    if not metric or int(n) < 1:
        return []
    out = []
    for r in rows[max(len(rows) - int(n), 0):]:
        v = as_number(r.get(metric)) if r.get(metric) is not None else None
        if v is not None:
            out.append(v)
    return out


def judge(cfg: dict, rows: list[dict], state: dict | None = None) -> list[dict]:
    """Every beam that fires on the last row. An event: beam, then (notify, apply or stop), message, reading,
    step, note, and fix when then is apply."""
    if not rows:
        return []
    state = {} if state is None else state
    last, events = rows[-1], []
    for name, b in cfg.get("beams", {}).items():
        st = state.get(name)
        if st is None or st["cascade"] != b.get("cascade", []):
            st = state[name] = {"cascade": b.get("cascade", []), "fired": 0}     # a new plan starts over
        rule, metric = b.get("rule"), b.get("metric")
        n, fired, why, judged = int(b.get("windows", 1)), False, "", True
        vals = readings(rows, metric, n)
        seen = as_number(last.get(metric))                       # None: no reading this window, so no verdict
        if rule == "flat":
            judged = len(vals) == n and n >= 2 and all(math.isfinite(v) for v in vals)
            if judged:
                tol = float(b.get("tolerance", 0.0))
                tolerance = tol * (sum(vals) / len(vals)) / 100.0 if b.get("percent") else tol
                moved = max(vals) - min(vals)
                fired, why = moved < tolerance, f"{metric} moved {moved:.4g} in {n} windows (less than {tolerance:.4g})"
        elif rule == "below" and seen is not None:
            fired, why = seen < float(b["bar"]), f"{metric} is {last[metric]}, under the bar {b['bar']}"
        elif rule == "above" and seen is not None:
            fired, why = seen > float(b["bar"]), f"{metric} is {last[metric]}, over the bar {b['bar']}"
        elif rule == "nan":
            numbers = [as_number(v) for v in last.values()]
            fired = any(v is not None and (x is None or not math.isfinite(x)) for v, x in zip(last.values(), numbers))
            why = "a reading is not a number"
        elif rule == "missing":
            fired, why = not vals, f"{metric} has no reading in {n} windows"
        else:
            judged = False
        if not fired:
            if judged:
                st["fired"] = 0                 # back to the first rung on a verdict, never on a window without one
            continue
        if int(last.get("step", 0)) < int(b.get("after_step", 0)):
            continue
        st["fired"] += 1
        action, note, fix = ladder(b, st["fired"])
        ev = {"beam": name, "then": action, "message": b.get("message", ""), "reading": why,
              "step": last.get("step"), "note": note}
        if fix is not None:
            ev["fix"] = fix
        events.append(ev)
    return events
