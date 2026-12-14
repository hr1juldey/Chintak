"""The printer's trend in MLflow: one training, one run, one line.

docs/design/MLFLOW_ONE_TRAINING_2026-12-14.md. Every launch of the printer used to open a NEW run of the same name,
so the week read as six runs and no whole trend, and the fifteen settings the owner changed by hand stood on no
chart. This module keeps ONE run, reopened by the id in the run folder, and carries every setting on the window's
row as a `cfg.*` metric at the exact step it changed.

The three laws it is built to keep (the tests in tests/test_printer_track.py are the catalogue of ways it can lie):

* The tracking may never stop or slow the training. A store that says no costs nothing to ask, so it is asked once
  a window and no more (no retry inside a window); a store that makes a write WAIT is not asked again at all.
* A pause is not a finish (the owner, 6 Dec). Nothing here closes a run on a stop: a dead trainer leaves the run
  in progress and its lock dies with the process, so the relaunch takes the same line.
* The row is written to rows.jsonl first, by the trainer. This line is the second witness; when it fails, the
  first one is whole and the tracker says so once.

Standard library plus mlflow. No torch, no card.
"""
from __future__ import annotations

import fcntl
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Callable

TAG_LIMIT = 5000                       # a tag is cut to this before it is written (MLflow cuts at 8000, never asks)
ID_FILE = "mlflow_run.json"
LOCK_FILE = "mlflow.lock"
LAUNCH_FILE = "launches.txt"
LAUNCH_BASE = "launches.base"           # how many launches came before the trend was kept (from run.log), written once
REAL_EXPERIMENT = "chintak.printer"    # only a run under <root>/runs/printer lands here; a smoke lands in chintak.smoke
SMOKE_EXPERIMENT = "chintak.smoke"
PRINTER_EXPERIMENTS = (REAL_EXPERIMENT, SMOKE_EXPERIMENT)

Say = Callable[[str], None]


def _quiet(*_a, **_k) -> None:
    pass


def _n(x: Any) -> str:
    return f"{x:,}"


# ==================================================================================================== the line of settings
def cfg_numbers(*, lr=None, lr_scale=None, alpha=None, top_level=None, own_share=None, own_upto=None,
                corruption_hi=None, corruption_lo=None, phase=None, version=None, relaunch=None,
                steps_ceiling=None) -> dict[str, float]:
    """The twelve `cfg.*` metrics of one window. A None or a non-finite number leaves its key out, never a zero:
    MLflow refuses NaN and infinity, and a zero on the line would be a lie. A value that is not a number at all
    raises HERE, when the line is built, so the trainer sees it before the row is written, not inside the registry.

    `version` is the gym's config version as a NUMBER rising by one at every accepted change (a hash is refused:
    the trainer keeps the count). `phase` is the phase's index. `lr` is the rate a step actually ran at.
    """
    wanted = {"lr": lr, "lr_scale": lr_scale, "alpha": alpha, "top_level": top_level, "own_share": own_share,
              "own_upto": own_upto, "corruption_hi": corruption_hi, "corruption_lo": corruption_lo, "phase": phase,
              "version": version, "relaunch": relaunch, "steps_ceiling": steps_ceiling}
    out: dict[str, float] = {}
    for key, value in wanted.items():
        if value is None:
            continue
        number = float(value)                     # TypeError for a None-like object, ValueError for a hash: both wanted
        if not math.isfinite(number):
            continue
        out[f"cfg.{key}"] = number
    return out


# ==================================================================================================== the words that ride as tags
def _who(origin: Any) -> str:
    origin = str(origin or "hand")
    if origin.startswith("phase:"):
        return f"the phase {origin[6:]}"
    if origin.startswith("beam:"):
        return f"the alarm {origin[5:]}"
    return f"{origin}" if origin == "hand" else origin


def changes_words(path: Path | str, tail: int = 500, limit: int = TAG_LIMIT) -> str:
    """The door's own words, one change a line, oldest first, newest last, cut to `limit` with the NEWEST kept and
    the cut counted. A line that cannot be read (a power cut in the middle of a write) is skipped and counted,
    never a crash. The first line, when there is one, is a note in brackets.

    Line shape: `step 75,300 by hand, taken: signals.ce_codes.own_share: 0.125 -> 0.25`
    """
    p = Path(path)
    if not p.exists():
        return "no changes yet"
    try:
        lines = p.read_text(errors="replace").splitlines()[-tail:]
    except OSError as e:
        return f"(the changes file could not be read: {type(e).__name__})"
    kept: list[str] = []
    unreadable = 0
    for raw in lines:
        if not raw.strip():
            continue
        try:
            row = json.loads(raw)
            step, origin, accepted = int(row["step"]), row.get("origin", "hand"), bool(row.get("accepted", True))
            changes = row.get("changes") or []
            if not isinstance(changes, list):
                raise ValueError("changes is not a list")
        except (ValueError, TypeError, KeyError, AttributeError):
            unreadable += 1
            continue
        said = "; ".join(str(c) for c in changes) or "nothing"
        kept.append(f"step {_n(step)} by {_who(origin)}, {'taken' if accepted else 'REFUSED'}: {said}")
    if not kept and not unreadable:
        return "no changes yet"
    # newest kept: build from the end until the limit, leaving room for the note
    newest_first: list[str] = []
    used = 0
    room = max(limit - 120, 200)
    for line in reversed(kept):
        if used + len(line) + 1 > room:
            break
        newest_first.append(line)
        used += len(line) + 1
    shown = list(reversed(newest_first))
    cut = len(kept) - len(shown)
    note_parts = []
    if unreadable:
        note_parts.append(f"{unreadable} line{'s' if unreadable != 1 else ''} could not be read")
    if cut:
        note_parts.append(f"{cut} older change{'s' if cut != 1 else ''} cut, the newest {len(shown)} shown")
    out = shown if shown else ["nothing readable"]
    if note_parts:
        out = [f"({'; '.join(note_parts)})"] + out
    text = "\n".join(out)
    return text[:limit]


def phase_words(phases: list[dict], starts: dict[int, int], now_step: int | None = None, window: int = 100) -> str:
    """The phases as words: `0 sketch-clean: steps 0 to 36,400; 1 sketch-paper: from 36,500 (now at step 75,300);
    2 whole-paper: not begun`. `starts` maps a phase's index to the step it began at. A phase changes only at a
    window's end, so the last window of a phase is the one before the next phase's first: `window` is a window's
    steps (the trainer's exam-every)."""
    if not phases:
        return "no phases"
    parts = []
    for i, phase in enumerate(phases):
        name = phase.get("name", f"phase {i}") if isinstance(phase, dict) else str(phase)
        begin = starts.get(i)
        if begin is None:
            parts.append(f"{i} {name}: not begun")
            continue
        end = None
        for j in range(i + 1, len(phases)):
            if j in starts:
                end = starts[j]
                break
        if end is not None:
            parts.append(f"{i} {name}: steps {_n(begin)} to {_n(end - window)}")
        elif now_step is not None:
            parts.append(f"{i} {name}: from {_n(begin)} (now at step {_n(now_step)})")
        else:
            parts.append(f"{i} {name}: from {_n(begin)}")
    return "; ".join(parts)


def _starts_in_log(out: Path) -> int:
    log = out / "run.log"
    if not log.exists():
        return 0
    try:
        return len([l for l in log.read_text(errors="replace").splitlines() if "starts: " in l])
    except OSError:
        return 0


def launches(out: Path | str) -> int:
    """How many times this folder's trainer was launched, THIS one included. Before the trend was kept there is
    no launches file, and the count is the trainer's own `starts:` lines in run.log (a launch writes its line
    before the tracker opens). Once kept: the launches before the trend (launches.base) plus one line a launch."""
    out = Path(out)
    file = out / LAUNCH_FILE
    if file.exists():
        base = 0
        try:
            base = int((out / LAUNCH_BASE).read_text().strip() or 0)
        except (OSError, ValueError):
            base = 0
        try:
            return base + len([l for l in file.read_text(errors="replace").splitlines() if l.strip()])
        except OSError:
            return base
    return _starts_in_log(out)


def note_launch(out: Path | str, words: str) -> int:
    """One line a launch, appended. The first time, the launches that came before the trend was kept are counted
    once from run.log (this launch's own line is already there, so it is not one of them). Returns the count of
    launches after this one, this one included."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    file = out / LAUNCH_FILE
    if not file.exists():
        before = max(0, _starts_in_log(out) - 1)
        (out / LAUNCH_BASE).write_text(f"{before}\n")
    with file.open("a") as f:
        f.write(words.rstrip("\n") + "\n")
        f.flush()
        os.fsync(f.fileno())
    return launches(out)


def launches_text(out: Path | str, limit: int = 4000) -> str:
    """The launches file as one tag, newest last."""
    file = Path(out) / LAUNCH_FILE
    if not file.exists():
        return "none kept yet"
    try:
        lines = [l for l in file.read_text(errors="replace").splitlines() if l.strip()]
    except OSError:
        return "none kept yet"
    if not lines:
        return "none kept yet"
    text = "\n".join(lines)
    if len(text) > limit:                           # keep the newest
        kept: list[str] = []
        used = 0
        for line in reversed(lines):
            if used + len(line) + 1 > limit - 40:
                break
            kept.append(line)
            used += len(line) + 1
        text = f"({len(lines) - len(kept)} earlier launches cut)\n" + "\n".join(reversed(kept))
    return text


def experiment_for(out: Path | str, root: Path | str) -> str:
    """`chintak.printer` only when the run's folder is under <root>/runs/printer; everything else, a smoke or a
    probe by hand, lands in `chintak.smoke` and never beside the real runs. A relative path is read as it stands
    (the trainer runs from the repo's root); an absolute one is resolved, symlinks followed."""
    o = Path(out)
    if o.is_absolute():
        try:
            home = (Path(root) / "runs" / "printer").resolve()
            inside = o.resolve().is_relative_to(home)
        except OSError:
            inside = False
    else:
        parts = o.parts
        inside = len(parts) >= 2 and parts[0] == "runs" and parts[1] == "printer"
    return REAL_EXPERIMENT if inside else SMOKE_EXPERIMENT


# ==================================================================================================== reading the store
def last_step_in_store(client: Any, run_id: str, key: str) -> int | None:
    """The last step the store holds for `key` in this run, or None when it holds nothing for it."""
    try:
        history = client.get_metric_history(run_id, key)
    except Exception:  # noqa: BLE001
        return None
    return max((m.step for m in history), default=None)


def latest_at_step(history: list[Any]) -> dict[int, float]:
    """A step written twice (a cut back, two lessons on one step): the LATER point is the truth. Returns step to
    value."""
    best: dict[int, Any] = {}
    for m in history:
        cur = best.get(m.step)
        if cur is None or m.timestamp >= cur.timestamp:
            best[m.step] = m
    return {step: m.value for step, m in best.items()}


# ==================================================================================================== the run, reopened by its id
class Trend:
    """What open_trend returns. It HOLDS the run's lock: when the trainer dies, this object goes with it, the
    file handle closes, and the lock is free for the relaunch. Nothing here ever closes the run."""

    __slots__ = ("run_id", "reopened", "_lock")

    def __init__(self, run_id: str | None, reopened: bool, lock=None):
        self.run_id = run_id
        self.reopened = reopened
        self._lock = lock

    def __del__(self):
        lock = getattr(self, "_lock", None)
        if lock is not None:
            try:
                lock.close()
            except Exception:  # noqa: BLE001
                pass


def _write_id_whole(id_file: Path, run_id: str, experiment: str) -> None:
    """Written beside, flushed, then renamed over: a power cut here leaves the old file or the new, never half."""
    tmp = id_file.parent / ("." + id_file.name + ".tmp")
    with tmp.open("w") as f:
        json.dump({"run_id": run_id, "experiment": experiment, "name": id_file.parent.name,
                   "kept_since": time.strftime("%Y-%m-%d %H:%M:%S")}, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, id_file)


def _read_id(id_file: Path) -> tuple[str | None, str | None]:
    """The id the file holds and the experiment it says it belongs to. (None, None) when the file is missing or
    cannot be believed."""
    if not id_file.exists():
        return None, None
    try:
        row = json.loads(id_file.read_text())
    except (OSError, ValueError):
        return None, None
    if not isinstance(row, dict):
        return None, None
    rid = row.get("run_id")
    if not isinstance(rid, str) or not rid:
        return None, None
    expt = row.get("experiment")
    return rid, (expt if isinstance(expt, str) and expt else None)


def _take_lock(id_file: Path) -> tuple[Any, str | None]:
    """The exclusive lock beside the id file. Returns (handle, None) when taken; (None, why) when another trainer
    holds it. A holder that is THIS process is a stale Trend of ours, not another trainer: taken over."""
    handle = open(id_file.parent / LOCK_FILE, "a")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        try:
            other = (id_file.parent / LOCK_FILE).read_text().strip()
        except OSError:
            other = ""
        if other and other == str(os.getpid()):
            return None, "ours"                       # the same process opened this run before: the line goes on
        return None, "another trainer"
    try:
        handle.seek(0)
        handle.truncate()
        handle.write(str(os.getpid()))
        handle.flush()
    except OSError:
        pass
    return handle, None


def _launch_words(params: dict, resume_step: int | None, reopened: bool) -> str:
    words = [time.strftime("%d %b %H:%M:%S")]
    if resume_step is not None:
        words.append(f"from step {_n(resume_step)}")
    else:
        words.append("from the start")
    if params.get("git"):
        words.append(f"code {params['git']}")
    if params.get("steps") is not None:
        words.append(f"ceiling {_n(int(params['steps']))}")
    words.append("reopened" if reopened else "a new run")
    return ", ".join(words)


def open_trend(mlflow: Any, experiment: str, name: str, id_file: Path | str, params: dict, say: Say = _quiet,
               resume_step: int | None = None, watch_key: str = "sketch_codes_right_percent") -> Trend:
    """Open the ONE run of this training: reopened by the id file when that id is alive and belongs to THIS
    experiment; a new run, written whole into the id file, when the file is missing, unreadable, lying or names a
    deleted run (and it says why). Parameters are logged only at a NEW run: MLflow refuses a changed parameter
    inside a run, so a relaunch's changed values ride in the `launches` tag, one line a launch.

    When the lock is another trainer's, the trend stays out (run_id None). When the store cannot be written at
    all, it says TRACKER OFF and the training goes on without a line (run_id None). Never raises.
    """
    id_file = Path(id_file)
    try:
        id_file.parent.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        say(f"TRACKER OFF: the run's folder could not be made: {type(e).__name__}")
        return Trend(None, False)
    lock, why = _take_lock(id_file)
    if lock is None:
        if why == "another trainer":
            say("another trainer holds this run's lock: the trend stays out of this launch, the training goes on")
            return Trend(None, False)
        lock = None                                   # our own earlier handle: the line goes on
    try:
        from mlflow.tracking import MlflowClient
        client = MlflowClient(tracking_uri=mlflow.get_tracking_uri())
        rid, said_experiment = _read_id(id_file)
        if id_file.exists() and rid is None:
            say("the id file could not be read: a new run is opened and the file is written again")
        mlflow.set_experiment(experiment)
        exp = client.get_experiment_by_name(experiment)
        exp_id = exp.experiment_id if exp is not None else None
        reopened = False
        if rid is not None:
            reason = None
            stored = None
            if said_experiment is not None and said_experiment != experiment:
                reason = "names a run of another experiment"
            else:
                try:
                    stored = client.get_run(rid)
                except Exception:  # noqa: BLE001
                    reason = f"names run {rid[:8]}, which is not in the database"
                if stored is not None:
                    if stored.info.lifecycle_stage != "active":
                        reason = f"names run {rid[:8]}, which was deleted"
                    elif exp_id is not None and stored.info.experiment_id != exp_id:
                        reason = "names a run of another experiment"
            if reason is None:
                mlflow.start_run(run_id=rid)          # the library itself sets a FINISHED run back in progress
                reopened = True
            else:
                say(f"the id file {reason}: a new run is opened, the old line stays where it is")
        if not reopened:
            mlflow.start_run(run_name=name)
            mlflow.log_params({k: v for k, v in (params or {}).items() if v is not None})
            rid = mlflow.active_run().info.run_id
            _write_id_whole(id_file, rid, experiment)
        active = mlflow.active_run()
        if active is None:
            say("TRACKER OFF: the store opened no run")
            return Trend(None, False, lock)
        rid = active.info.run_id
        note_launch(id_file.parent, _launch_words(params or {}, resume_step, reopened))
        mlflow.set_tags({"launches": launches_text(id_file.parent),
                         "trend_id_file": id_file.name})
        if resume_step is not None and watch_key:
            last = last_step_in_store(client, rid, watch_key)
            if last is not None and last > resume_step:
                say(f"the store reaches step {_n(last)}, beyond the resume step {_n(resume_step)}: the abandoned "
                    f"branch stays in the store, and at a doubled step the later point is the truth")
        return Trend(rid, reopened, lock)
    except Exception as e:  # noqa: BLE001
        say(f"TRACKER OFF: {type(e).__name__}: {str(e)[:160]}")
        try:
            mlflow.end_run()
        except Exception:  # noqa: BLE001
            pass
        if lock is not None:
            try:
                lock.close()
            except Exception:  # noqa: BLE001
                pass
        return Trend(None, False)


# ==================================================================================================== the guard in front of the store
class Guard:
    """Between the trainer and the store. A write that FAILS is counted and costs nothing more: the next window
    asks once more (a store that comes back is picked up without a relaunch). A write that WAITS longer than
    `slow_s` is counted, and after `patience` bad writes in a row the guard is OFF for the rest of the launch:
    a store that made us wait is never asked again. Tags ride behind a write that succeeded. It says twice at
    most: at the first bad write, and when it turns itself off. `end_run` never raises."""

    def __init__(self, ml: Any, say: Say = _quiet, slow_s: float = 2.0, patience: int = 3):
        self.ml = ml
        self.say = say
        self.slow_s = slow_s
        self.patience = patience
        self.off = False
        self.failures = 0
        self.slow = 0
        self._in_row = 0
        self._waited = False
        self._told = False
        self._tags: dict[str, Any] = {}

    def _bad(self, failed: bool, waited: bool, err: BaseException | None) -> None:
        if failed:
            self.failures += 1
        else:
            self.slow += 1
        self._in_row += 1
        if waited:
            self._waited = True
        if not self._told:
            self._told = True
            kind = f"refused a write ({type(err).__name__}: {str(err)[:100]})" if failed \
                else f"made a write wait longer than {self.slow_s:g} s"
            self.say(f"the store {kind}: the row is whole in rows.jsonl, the trend misses it")
        if not self.off and self._in_row >= self.patience:
            self.off = True
            self.say(f"{self._in_row} bad writes in a row: the tracking turns itself off, the training goes on")

    def _attempt(self, fn: Callable, *args, **kwargs) -> bool:
        if self.off and self._waited:
            return False                              # a store that makes us wait is not asked again
        t0 = time.perf_counter()
        try:
            fn(*args, **kwargs)
        except Exception as e:  # noqa: BLE001
            self._bad(failed=True, waited=(time.perf_counter() - t0) >= self.slow_s, err=e)
            return False
        took = time.perf_counter() - t0
        if took >= self.slow_s:
            self._bad(failed=False, waited=True, err=None)
            return False
        self._in_row = 0
        self._waited = False
        return True

    def log_metrics(self, metrics: dict, step: int | None = None) -> bool:
        ok = self._attempt(self.ml.log_metrics, metrics, step=step)
        if ok and self._tags:
            tags, self._tags = self._tags, {}
            if not self._attempt(self.ml.set_tags, tags):
                self._tags.update(tags)
        return ok

    def set_tags(self, tags: dict) -> bool:
        if self._in_row == 0 and not self.off:
            ok = self._attempt(self.ml.set_tags, tags)
            if not ok:
                self._tags.update(tags)
            return ok
        self._tags.update(tags)                      # the store is failing: the words ride behind the next good write
        return False

    def end_run(self) -> None:
        """The training ended. A FINISHED training is closed; a store that made us wait is not asked even now."""
        if self._tags and not self._waited:
            tags, self._tags = self._tags, {}
            self._attempt(self.ml.set_tags, tags)
        if not self._waited:
            try:
                self.ml.end_run()
            except Exception as e:  # noqa: BLE001
                self._bad(failed=True, waited=False, err=e)
        self.off = True
