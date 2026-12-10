"""S5: the update line of the TEXT path (contract section 2, T5 data truth; section 3, RL-5 and the alert
lines). One JSON line every `log_every` steps in `runs/writer_v1/train.jsonl`, and the same in words in
`train.log`.

Every number in the line is counted from the lessons themselves by this module (A22: a counter that
disagrees with the lessons is a lie), over a window of the last `window` lessons and since the start.
The red-line reading (RL-5) and the alert lines are functions of the line, so the trainer and the morning
report read the same thing.
"""
from __future__ import annotations

import collections
import json
import time
from pathlib import Path

LOG = "train.log"
JSONL = "train.jsonl"
PACE = 0.55                 # seconds a lesson, P1's measured pace (8 December, 1,641.3 s for 2,160 lessons)
SLOW_PACE = PACE / 0.6      # more seconds a lesson than this = slower than 60 percent of P1's speed (the alert line)
LANGS = ("python", "c", "rust")
SOURCES = ("pages", "synthetic", "real")
FORMS = ("F1", "F2", "F3", "F4")
REASONS = ("too_long", "page_short", "no_function", "no_change", "no_hole")


class Recorder:
    """Counts the lessons as they are taught or dropped; keeps the last `window` of them for the shares."""

    def __init__(self, window: int = 2000):
        self.window = int(window)
        self.recent: collections.deque = collections.deque(maxlen=self.window)
        self.total = collections.Counter()            # lang|source|form of every taught lesson
        self.dropped = collections.Counter()          # reason of every dropped lesson
        self.taught = 0
        self.dist = collections.Counter()             # surprises, swaps, D2, D3, D4 since the start
        self.d_sum = 0.0

    def lesson(self, lang: str, source: str, form: str, reason: str = "", d: float = 0.0, surprise: bool = False,
               swap_levels: int = 0, instruction_noise: bool = False, vague: bool = False, code_noise: float = 0.0,
               from_buffer: bool = False) -> None:
        """One lesson taught (reason "") or dropped (its reason). A dropped lesson counts nowhere else."""
        if reason:
            self.dropped[reason] += 1
            self.recent.append((lang, source, form, reason, 0.0, False, 0, False, False, 0.0, False))
            return
        key = f"{lang}|{source}|{form}"
        self.total[key] += 1
        self.taught += 1
        self.d_sum += float(d)
        self.dist["surprises"] += int(surprise)
        self.dist["swaps"] += int(swap_levels > 0)
        self.dist["swap_levels"] += int(swap_levels)
        self.dist["d2"] += int(instruction_noise)
        self.dist["d3"] += int(vague)
        self.dist["d4"] += int(code_noise > 0)
        self.dist["from_buffer"] += int(from_buffer)
        self.recent.append((lang, source, form, "", float(d), bool(surprise), int(swap_levels > 0),
                            bool(instruction_noise), bool(vague), float(code_noise), bool(from_buffer)))

    def _shares(self, rows, col: int, universe) -> dict:
        """Percent of the lessons in `rows` by column `col`; every name of `universe` is present (0.0 when
        never seen), so a reader sees a zero and not a blank."""
        n = len(rows)
        c = collections.Counter(r[col] for r in rows)
        return {name: round(100.0 * c.get(name, 0) / n, 2) if n else 0.0 for name in universe}

    def shares(self, rows=None) -> dict:
        """The language, source and form shares of the TAUGHT lessons among the last `window` rows. n: the rows in
        the window, taught and dropped; taught: the taught ones. A dropped row sits in the window for n and in no
        share (the card run of S8: shares over decisions showed thirds while C had 25 percent of the lessons taught)."""
        rows = list(self.recent) if rows is None else rows
        taught = [r for r in rows if not r[3]]
        return {"lang": self._shares(taught, 0, LANGS), "source": self._shares(taught, 1, SOURCES),
                "form": self._shares(taught, 2, FORMS), "n": len(rows), "taught": len(taught)}

    def cumulative(self) -> dict:
        """The language, source and form shares of every taught lesson since the start, counted from the
        totals without expanding them into rows (A21: memory stays the size of the number of keys)."""
        n = max(1, self.taught)
        out: dict = {}
        for name, idx, universe in (("lang", 0, LANGS), ("source", 1, SOURCES), ("form", 2, FORMS)):
            out[name] = {u: round(100.0 * sum(c for k, c in self.total.items() if k.split("|")[idx] == u) / n, 2)
                         for u in universe}
        out["n"] = self.taught
        return out

    def state(self) -> dict:
        """For the checkpoint: the totals only (the window is rebuilt from zero after a resume and says so)."""
        return {"total": dict(self.total), "dropped": dict(self.dropped), "taught": self.taught,
                "dist": dict(self.dist), "d_sum": self.d_sum}

    def load(self, s: dict) -> None:
        self.total = collections.Counter({k: int(v) for k, v in s["total"].items()})
        self.dropped = collections.Counter({k: int(v) for k, v in s["dropped"].items()})
        self.taught, self.d_sum = int(s["taught"]), float(s["d_sum"])
        self.dist = collections.Counter({k: int(v) for k, v in s["dist"].items()})
        self.recent.clear()


def line(rec: Recorder, step: int, lessons: int, seconds: float, loss: float, pace: float, feed: dict, mixer: dict,
         gpu: dict, d: float, ramp: str, reservoirs: dict, extra: dict | None = None) -> dict:
    """The update line: every number from its own source, nothing rounded twice."""
    recent = rec.shares()
    out = {"at": time.strftime("%Y-%m-%d %H:%M:%S"), "step": int(step), "lessons": int(lessons),
           "seconds": round(float(seconds), 1), "pace": round(float(pace), 3), "loss": round(float(loss), 4),
           "d": round(float(d), 3), "ramp": ramp,
           "brake": {"hard_run": int(mixer.get("hard_run", 0)), "calm_run": int(mixer.get("calm_run", 0)),      # what the brake read
                     "settle_run": int(mixer.get("settle_run", 0)), "hold_left": int(mixer.get("hold_left", 0)),  # at this line
                     "offset": round(float(mixer.get("offset", 0.0)), 3), "gave_up": bool(mixer.get("gave_up", False))},
           "served": rec.cumulative(), "recent": recent,
           "dropped": {k: int(rec.dropped.get(k, 0)) for k in REASONS},
           "dist": dict(rec.dist),
           "mean_d_recent": round(sum(r[4] for r in rec.recent if not r[3]) / max(1, sum(1 for r in rec.recent if not r[3])), 3),
           "repeated": int(feed.get("repeated", 0)), "from_buffer": int(feed.get("from_buffer", 0)),
           "repeat_rows": [str(x) for x in (feed.get("repeat_rows") or [])],
           "skipped_seen": int(feed.get("c_skipped_seen", 0)), "net_fail": int(feed.get("c_net_fail", 0)),
           "fatal": int(feed.get("fatal", 0)), "reservoirs": {k: int(v) for k, v in reservoirs.items()},
           "dry": {k[len("dry_"):]: int(v) for k, v in feed.items() if k.startswith("dry_")},
           "impatient": int(mixer.get("impatient", 0)), "gpu_temp": gpu.get("temp"), "gpu_gb": round(float(gpu.get("gb", 0.0)), 2)}
    out.update(extra or {})
    return out


def data_red_line(ln: dict, stock_everywhere: bool, share_floor: float = 28.0) -> str | None:
    """RL-5's data readings on one line: a text when a red line is crossed, None otherwise. A language more
    than 5 points under its third over the last 2,000 lessons counts only while every language has stock."""
    if ln["repeated"] > 0:
        names = [str(x) for x in (ln.get("repeat_rows") or [])][:3]        # which rows: a line from before the names reads as before
        return f"RL-5: {ln['repeated']} row(s) or page(s) served twice" + (f"; first: {'; '.join(names)}" if names else "")
    if ln["fatal"]:
        return "RL-5: a reader died (its error is in the status file)"
    if stock_everywhere and ln["recent"]["n"] >= 2000:
        low = [lang for lang, share in ln["recent"]["lang"].items() if share < share_floor]
        if low:
            return "RL-5: language " + ", ".join(low) + " more than 5 points under its third (" + \
                   ", ".join(f"{lang} {ln['recent']['lang'][lang]}" for lang in low) + ")"
    return None


def pace(seconds: float, paused: float, rows: int) -> float:
    """Seconds a row took, with the trainer's own pauses left out (a judge, a checkpoint): the pipeline's speed, not
    the clock's. Before 9 December a judge's minutes were counted, and the slow-pipe alert spoke once at every judge.
    No rows: 0."""
    return max(0.0, float(seconds) - float(paused)) / int(rows) if rows > 0 else 0.0


def alerts(ln: dict, slow_since: float | None, now: float) -> list[str]:
    """The alert lines (never a stop): pace, a dry source, impatient lessons. `slow_since` is when the speed
    first fell under 60 percent of P1's in this stretch (None when it had not); 30 minutes of it alert.
    (Before S8 the test read it the other way round and flagged a FAST pace: a tautology, caught on the first
    real line, 0.795 s a row.)"""
    out = []
    if ln["pace"] > SLOW_PACE and ln["lessons"] > 200:
        out.append(f"pace {ln['pace']} s a lesson, over {SLOW_PACE:.2f} (60 percent of P1's speed)")
    dry = [k for k, v in ln["dry"].items() if v]
    if dry:
        out.append("dry: " + ", ".join(sorted(dry)))
    taught = max(1, ln["lessons"])
    if ln["impatient"] / taught > 0.05:
        out.append(f"impatient {100.0 * ln['impatient'] / taught:.1f} percent")
    return out


def slow_alert(ln: dict, slow_since: float | None, now: float) -> tuple[float | None, bool]:
    """(the new slow_since, whether the pace has been slow for 30 minutes)."""
    if ln["pace"] <= SLOW_PACE or ln["lessons"] <= 200:
        return None, False
    since = now if slow_since is None else slow_since
    return since, now - since >= 1800


def human(ln: dict) -> str:
    """The same line in words for train.log."""
    lang = ln["recent"]["lang"]
    return (f"step {ln['step']} lessons {ln['lessons']} loss {ln['loss']} d {ln['d']} ramp {ln['ramp']} "
            f"pace {ln['pace']} lang {lang['python']}/{lang['c']}/{lang['rust']} "
            f"src {ln['recent']['source']['pages']}/{ln['recent']['source']['synthetic']}/{ln['recent']['source']['real']} "
            f"repeated {ln['repeated']} buffer {ln['from_buffer']} gpu {ln['gpu_temp']}C {ln['gpu_gb']}GB")


def write(dir_: Path, ln: dict) -> None:
    """Append the line to train.jsonl and its words to train.log."""
    dir_ = Path(dir_)
    dir_.mkdir(parents=True, exist_ok=True)
    with (dir_ / JSONL).open("a") as f:
        f.write(json.dumps(ln, sort_keys=True) + "\n")
    with (dir_ / LOG).open("a") as f:
        f.write(f"[{ln['at']}] {human(ln)}\n")
