"""The live gym's config: one TOML file beside the run, re-read at the end of every window.
Pure: no torch, no model. A broken edit never reaches the run. The last good version stays.
The live config is the file plus the fixes the alarms' cascades still owe (the overlay)."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import tomllib
from dataclasses import dataclass
from pathlib import Path

SECTIONS = ("run", "data", "signals", "pull_up", "optim", "walk", "beams", "plasticity", "frozen", "corruption",
            "phases")
SIGNAL_KINDS = ("ce_codes", "ce_tokens", "own_walk", "reward", "table", "score", "plugin")
SOURCE_KINDS = ("hub_stream", "local_pages", "synthetic_edits", "real_commits")
RULES = ("flat", "below", "above", "nan", "missing")
BEAM_KEYS = ("rule", "metric", "windows", "tolerance", "percent", "bar", "after_step", "then", "message",
             "tell_for", "watch_after", "cascade", "tell_again")
OPTIM_KEYS = ("lr", "lr_scale", "clip", "weight_decay", "warmup")
RESTART_ONLY = ("model", "codebook", "batch", "accum", "optimizer", "precision", "seed")
BROKEN = (tomllib.TOMLDecodeError, OSError, UnicodeDecodeError)


@dataclass
class Change:
    accepted: bool
    reasons: list[str]
    diff: list[str]
    old_hash: str
    new_hash: str


def load(path: Path) -> tuple[dict, str]:
    """The parsed file and the hash of its bytes (12 signs). Raises on a broken file."""
    raw = Path(path).read_bytes()
    return tomllib.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()[:12]


def hash_of(cfg: dict) -> str:
    """The hash of a config as it lives in memory (12 signs)."""
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:12]


def _path_ok(cfg: dict, dotted: str) -> bool:
    """Does the dotted path walk only through tables? A missing part may be made by the fix, but only inside
    a section that can change while the run trains."""
    parts = str(dotted).split(".")
    if len(parts) < 2 or parts[0] not in SECTIONS or parts[0] == "frozen":
        return False
    d = cfg
    for part in parts[:-1]:
        if part not in d:
            return True
        d = d[part]
        if not isinstance(d, dict):
            return False
    return True


HOLE_MAX = 1024                                                  # a page's length in tokens: no hole is longer


def _num(bad: list[str], what: str, v, default):
    """A setting as a number. Absent: its default. A word, a list, a thing that is not a finite number:
    the default, and the reason said. The door refuses where it used to crash on a tired hand's file."""
    if v is None:
        return default
    try:
        n = float(v)
    except (TypeError, ValueError):
        bad.append(f"{what}: a number, not {v!r}")
        return default
    if not math.isfinite(n):
        bad.append(f"{what}: a finite number, not {v!r}")
        return default
    return n


def _int(bad: list[str], what: str, v, default: int) -> int:
    """A setting as a whole number, the same way."""
    if v is None:
        return default
    n = _num(bad, what, v, None)
    if n is None:
        return default
    if n != int(n):
        bad.append(f"{what}: a whole number, not {v!r}")
        return default
    return int(n)


def validate(cfg: dict, frozen: dict | None = None) -> list[str]:
    """Every reason the config may not be used, in plain words. An empty list means it may. A value of the
    wrong kind is a reason and never a crash: this runs at every window of a run nobody is watching."""
    bad = [f"unknown section [{k}]" for k in cfg if k not in SECTIONS]
    if _int(bad, "run.window_steps", cfg.get("run", {}).get("window_steps"), 100) < 1:
        bad.append("run.window_steps: one or more steps in a window")
    cor = cfg.get("corruption", {})
    lo = _num(bad, "corruption.lo", cor.get("lo"), 0.0)
    hi = _num(bad, "corruption.hi", cor.get("hi"), 0.0)
    if not 0.0 <= lo <= hi <= 1.0:
        bad.append("corruption.hi and corruption.lo: each 0 to 1, lo not above hi")
    for name, s in cfg.get("signals", {}).items():
        if s.get("kind") not in SIGNAL_KINDS:
            bad.append(f"signal {name}: kind {s.get('kind')!r} is not one of {SIGNAL_KINDS}")
        if _num(bad, f"signal {name}: the weight", s.get("weight"), 1.0) < 0:
            bad.append(f"signal {name}: the weight is negative")
        if not 0.0 <= _num(bad, f"signal {name}: alpha", s.get("alpha"), 0.0) <= 1.0:
            bad.append(f"signal {name}: alpha 0 to 1")
        if not 0.0 <= _num(bad, f"signal {name}: own_share", s.get("own_share", 0.0), 0.0) <= 1.0:
            bad.append(f"signal {name}: own_share 0 to 1")
        if s.get("own_upto") is not None and _int(bad, f"signal {name}: own_upto", s["own_upto"], 0) < 0:
            bad.append(f"signal {name}: own_upto 0 or more")
        if s.get("asked", "hole") not in ("hole", "all"):
            bad.append(f"signal {name}: asked is hole or all")
        if s.get("top_level") is not None and _int(bad, f"signal {name}: top_level", s["top_level"], 1) < 1:
            bad.append(f"signal {name}: top_level: 1 or more")
        if s.get("kind") in ("table", "plugin") and not Path(str(s.get("path", ""))).is_file():
            bad.append(f"signal {name}: the file is not there: {s.get('path')!r}")
    for name, src in cfg.get("data", {}).get("sources", {}).items():
        if src.get("kind") not in SOURCE_KINDS:
            bad.append(f"source {name}: kind {src.get('kind')!r} is not one of {SOURCE_KINDS}")
        if _num(bad, f"source {name}: the weight", src.get("weight"), 1.0) < 0:
            bad.append(f"source {name}: the weight is negative")
    sizes = cfg.get("data", {}).get("mix", {}).get("hole_sizes")
    if sizes is not None and not isinstance(sizes, list):
        bad.append(f"data.mix.hole_sizes: a list of hole sizes in tokens, not {sizes!r}")
    elif isinstance(sizes, list):
        if not sizes:
            bad.append("data.mix.hole_sizes: a list of hole sizes in tokens, one or more")
        bad += [f"data.mix.hole_sizes: {x!r} is not a size of a hole in tokens (1 to {HOLE_MAX})"
                for x in sizes if not (isinstance(x, int) and not isinstance(x, bool) and 1 <= x <= HOLE_MAX)]
    o = cfg.get("optim", {})
    for k in o:
        if k not in OPTIM_KEYS:
            bad.append(f"optim.{k}: not a setting the run can change while it trains")
    for k in ("lr", "lr_scale", "clip", "weight_decay"):
        v = _num(bad, f"optim.{k}", o.get(k), None)
        if v is None:
            continue
        if k in ("lr", "clip") and not v > 0:
            bad.append(f"optim.{k}: above zero" + (" (a clip of zero zeroes every gradient)" if k == "clip"
                                                   else " (a learning rate of zero teaches nothing)"))
        if k in ("lr_scale", "weight_decay") and v < 0:
            bad.append(f"optim.{k}: not negative")
    if _int(bad, "optim.warmup", o.get("warmup"), 0) < 0:
        bad.append("optim.warmup: not negative")
    w = cfg.get("walk", {})
    if w.get("mode", "soft") not in ("soft", "hard"):
        bad.append("walk.mode: soft or hard")
    if not _num(bad, "walk.temperature", w.get("temperature"), 1.0) > 0:
        bad.append("walk.temperature: above zero (a temperature of zero has no softmax to take)")
    pull = cfg.get("pull_up", {})
    w = pull.get("level_weights")
    if w is not None and (not isinstance(w, list) or len(w) != 48
                          or any(_num(bad, "pull_up.level_weights", x, -1.0) < 0 for x in w)):
        bad.append("pull_up.level_weights: 48 shares, none negative, one a level")
    if not 0 <= _int(bad, "pull_up.hand_through_level", pull.get("hand_through_level"), 32) <= 32:
        bad.append("pull_up.hand_through_level: 0 to 32")
    if not 0.0 <= _num(bad, "pull_up.corrupt_share", pull.get("corrupt_share"), 0.5) <= 1.0:
        bad.append("pull_up.corrupt_share: 0 to 1")
    if _num(bad, "plasticity.perturb_scale", cfg.get("plasticity", {}).get("perturb_scale"), 0.0) < 0:
        bad.append("plasticity.perturb_scale: not negative")
    for name, b in cfg.get("beams", {}).items():
        bad += [f"beam {name}: unknown key {k}" for k in b if k not in BEAM_KEYS]
        if b.get("rule") not in RULES:
            bad.append(f"beam {name}: rule {b.get('rule')!r} is not one of {RULES}")
        if b.get("then", "notify") not in ("notify", "stop"):
            bad.append(f"beam {name}: then is notify or stop")
        if not b.get("message"):
            bad.append(f"beam {name}: no message, so it cannot say what to fix")
        if b.get("rule") != "nan" and not b.get("metric"):
            bad.append(f"beam {name}: no metric to read")
        if _int(bad, f"beam {name}: tell_for", b.get("tell_for"), 10) < 0:
            bad.append(f"beam {name}: tell_for is a count of windows, not negative")
        if _int(bad, f"beam {name}: watch_after", b.get("watch_after"), 6) < 1:
            bad.append(f"beam {name}: watch_after is one window or more")
        if _int(bad, f"beam {name}: tell_again", b.get("tell_again"), 10) < 0:
            bad.append(f"beam {name}: tell_again is a count of windows, not negative")
        if _int(bad, f"beam {name}: windows", b.get("windows"), 1) < 1:
            bad.append(f"beam {name}: windows is one window or more")
        for k in ("bar", "tolerance"):
            if b.get(k) is not None:
                _num(bad, f"beam {name}: {k}", b[k], None)
        if b.get("after_step") is not None:
            _int(bad, f"beam {name}: after_step", b["after_step"], 0)
        for i, f in enumerate(b.get("cascade", []), 1):
            if "set" not in f:
                bad.append(f"beam {name}: fix {i} has no set (the setting it changes)")
                continue
            if not _path_ok(cfg, str(f["set"])):
                bad.append(f"beam {name}: fix {i}: {f['set']} is not a setting of this config")
            if "to" not in f:
                bad.append(f"beam {name}: fix {i} has no to (its value)")
    names = [p.get("name") for p in cfg.get("phases", [])]
    if "" in names or None in names or len(set(names)) != len(names):
        bad.append("phases: every phase has a name, and no two share one")
    for i, ph in enumerate(cfg.get("phases", []), 1):
        bad += [f"phase {i}: {d} is not a setting of this config" for d in ph.get("set", {}) if not _path_ok(cfg, str(d))]
        bad += [f"phase {i}: unknown gate key {k}" for k in ph.get("gate", {})
                if k not in ("metric", "windows", "tolerance", "percent", "above", "min_steps")]
        g = ph.get("gate", {})
        before = len(bad)
        n_gate = _int(bad, f"phase {i}: its gate's windows", g.get("windows"), 1)
        if not g.get("metric") or n_gate < 1:
            bad.append(f"phase {i}: its gate needs a metric and one window or more")
        elif len(bad) == before and n_gate < 2:
            bad.append(f"phase {i}: its gate needs two windows or more: one window cannot say the needle stood still")
        tol = None if g.get("tolerance") is None else _num(bad, f"phase {i}: its gate's tolerance", g.get("tolerance"), None)
        if tol is not None and not tol > 0:
            bad.append(f"phase {i}: its gate's tolerance is above zero: at zero the needle can never stand still")
        if g.get("above") is not None:
            _num(bad, f"phase {i}: its gate's above", g["above"], None)
        if g.get("min_steps") is not None:
            _int(bad, f"phase {i}: its gate's min_steps", g["min_steps"], 0)
        if _int(bad, f"phase {i}: max_steps", ph.get("max_steps"), 0) < 1:
            bad.append(f"phase {i}: max_steps is one or more")
    if frozen:
        for key in RESTART_ONLY:
            new = cfg.get("frozen", {}).get(key)
            if new is not None and new != frozen.get(key):
                bad.append(f"frozen.{key} may not change while the run trains: restart-only")
    return bad


def apply_fixes(cfg: dict, fixes: list[dict]) -> dict:
    """A copy of the config with each fix set. `set` is a dotted path, `to` its value."""
    out = copy.deepcopy(cfg)
    for f in fixes:
        parts, d = str(f["set"]).split("."), out
        for part in parts[:-1]:
            d = d.setdefault(part, {})
        d[parts[-1]] = f["to"]
    return out


def phase_names(cfg: dict) -> set:
    return {p.get("name") for p in cfg.get("phases", [])}


def phase_fixes(cfg: dict, name: str) -> list[dict]:
    """A phase's settings as fixes, read from the file's CURRENT table for it."""
    for p in cfg.get("phases", []):
        if p.get("name") == name:
            return [{"set": str(k), "to": v} for k, v in p.get("set", {}).items()]
    return []


def plan_problems(cfg: dict, frozen: dict | None = None, check=None) -> list[str]:
    """What has not happened yet, checked on paper: every fix of every cascade and every phase's settings,
    each applied to the file as it stands, must leave a config the door would take; and every fix must also
    stand inside every phase, for the run may be in a phase when the fix fires. Said before the run starts and
    at every edit, never on the day it is time to apply it. `check` is the caller's own door (the trainer's knows
    the codebook's count): what it would refuse is said here, before the run. The night of 13 Dec is the reason
    the phases are here: a fix that stood on the file broke inside the first phase, and a relaunch there, which
    judges the plan on the config it resumes, was refused while the phase's live entry had been taken."""
    out = []

    def judged(on: dict, fixes: list[dict]) -> list[str]:
        after = apply_fixes(on, fixes)
        return validate(after, frozen) + (list(check(after)) if check else [])

    def fixes_of(on: dict) -> list[tuple[str, int, dict]]:
        """Every fix of every cascade, named by its beam and its place."""
        return [(name, i, f) for name, b in on.get("beams", {}).items()
                for i, f in enumerate(b.get("cascade", []), 1) if "set" in f and "to" in f]

    said = {(name, i): judged(cfg, [f]) for name, i, f in fixes_of(cfg)}
    out += [f"beam {name}: fix {i}, applied: {r}" for (name, i), rs in said.items() for r in rs]
    for ph in cfg.get("phases", []):
        fixes = phase_fixes(cfg, str(ph.get("name")))
        bad = judged(cfg, fixes)
        if fixes:
            out += [f"phase {ph.get('name')}, its settings applied: {r}" for r in bad]
        if fixes and not bad:                    # a phase that is itself refused is not searched further, and a
            inside = apply_fixes(cfg, fixes)     # reason already said on the file is not said again for it
            out += [f"beam {name}: fix {i}, applied inside phase {ph.get('name')}: {r}"
                    for name, i, f in fixes_of(inside) for r in judged(inside, [f]) if r not in said.get((name, i), [])]
    return out


def shadowed(old: dict, new: dict, overlay: list[dict] | None) -> list[str]:
    """A setting the file's plain value was JUST edited on, while an entered phase sets it. The phase would
    win, so the hand edit would do nothing. That is said here, never silent. `old` and `new` are the file's
    own tables, before and after the edit, without the overlay."""
    out = []
    for entry in overlay or []:
        if "phase" not in entry:
            continue
        for f in phase_fixes(new, entry["phase"]):
            parts, a, b = str(f["set"]).split("."), old, new
            for part in parts:
                a = a.get(part) if isinstance(a, dict) else None
                b = b.get(part) if isinstance(b, dict) else None
            if b is not None and a != b:
                before = "nothing" if a is None else repr(a)
                out.append(f"{f['set']}: the file was just edited to {b!r} (before: {before}), but the entered "
                           f"phase '{entry['phase']}' sets it to {f['to']!r}: the edit would do nothing. "
                           "Edit it in the phase's table")
    return out


def overlay_of(cfg: dict, overlay: list[dict] | None) -> tuple[dict, list[dict]]:
    """The file's config with what the run still owes. A beam's fix lives while its beam's cascade is the
    same: edit that cascade, or remove the beam, and its fixes drop off. An entered phase lives while it is
    in the file, and its settings are always the file's current ones for it. A later entry wins."""
    kept, eff = [], copy.deepcopy(cfg)
    for entry in overlay or []:
        if "phase" in entry:
            if entry["phase"] in phase_names(cfg):
                eff = apply_fixes(eff, phase_fixes(cfg, entry["phase"]))
                kept.append(entry)
            continue
        b = cfg.get("beams", {}).get(entry.get("beam"))
        if b is None or b.get("cascade", []) != entry.get("cascade"):
            continue
        eff = apply_fixes(eff, [entry["fix"]])
        kept.append(entry)
    return eff, kept


def diff(old: dict, new: dict) -> list[str]:
    """What changed, a line a change: 'signals.ce_codes.weight: 1.0 -> 2.0'."""
    out: list[str] = []

    def walk(a, b, path: str) -> None:
        if isinstance(a, dict) and isinstance(b, dict):
            for k in sorted(set(a) | set(b)):
                if k not in a:
                    out.append(f"{path}{k}: added")
                elif k not in b:
                    out.append(f"{path}{k}: removed")
                else:
                    walk(a[k], b[k], f"{path}{k}.")
        elif a != b:
            big = isinstance(a, (dict, list)) or isinstance(b, (dict, list))
            out.append(f"{path[:-1]}: changed" if big else f"{path[:-1]}: {a!r} -> {b!r}")

    walk(old, new, "")
    return out


class Gym:
    """One live config. The trainer calls tick() once a window, after the row is written."""

    def __init__(self, path: Path, frozen: dict | None = None, run_dir: Path | None = None, check=None) -> None:
        self.path, self.frozen, self.check = Path(path), frozen, check
        self.overlay_path = Path(run_dir) / "gym.overlay.json" if run_dir else None
        self.overlay: list[dict] = []
        if self.overlay_path is not None and self.overlay_path.is_file():
            self.overlay = json.loads(self.overlay_path.read_text())
        self.base = load(self.path)[0]                 # the file's own table at the last accepted read
        self.cfg, self.overlay = overlay_of(self.base, self.overlay)
        reasons = self._judge(self.cfg, planned=True)
        if reasons:
            raise SystemExit(f"{self.path}: the run may not start on this config: {reasons}")
        self.hash, self.version, self.history, self.last = hash_of(self.cfg), 0, [], None

    def _judge(self, cfg: dict, planned: bool = False) -> list[str]:
        """The door, in one place: the file's own reasons; what its plan would do, when the file itself is
        clean; and the caller's own check (the trainer hands in the codebook's count). No path in forgets one."""
        bad = validate(cfg, self.frozen) + (list(self.check(cfg)) if self.check else [])
        if not bad and planned:                              # a file already refused is not judged again through its plan
            bad = plan_problems(cfg, self.frozen, self.check)
        return bad

    def _keep_overlay(self) -> None:
        if self.overlay_path is not None:
            self.overlay_path.write_text(json.dumps(self.overlay, indent=1))

    def tick(self, step: int, row: dict) -> Change | None:
        """Keep the row. Re-read the file. A changed and valid config becomes the live one. A broken one is
        refused with its reasons. None when nothing changed."""
        self.history.append(dict(row, step=step))
        try:
            on_disk, _ = load(self.path)
        except BROKEN as e:
            self.last = Change(False, [f"the file cannot be read: {e}"], [], self.hash, self.hash)
            return self.last
        cfg, kept = overlay_of(on_disk, self.overlay)
        reasons = shadowed(self.base, on_disk, self.overlay)   # a hand edit an entered phase would undo: said
        new_hash = hash_of(cfg)
        if not reasons and new_hash == self.hash:
            return None
        reasons = reasons or self._judge(cfg, planned=True)
        changes = diff(self.cfg, cfg)
        if reasons:
            self.last = Change(False, reasons, changes, self.hash, new_hash)
            return self.last
        old = self.hash
        self.base, self.cfg, self.overlay = on_disk, cfg, kept
        self.hash, self.version = new_hash, self.version + 1
        self._keep_overlay()
        self.last = Change(True, [], changes, old, new_hash)
        return self.last

    def enter_phase(self, name: str) -> Change:
        """A phase begins: its settings go in through the same door as a hand edit. The run remembers only
        that the phase was ENTERED: its settings are always the file's current ones for it."""
        if name not in phase_names(self.cfg):
            self.last = Change(False, [f"phase {name!r} is not in the file"], [], self.hash, self.hash)
            return self.last
        if any(e.get("phase") == name for e in self.overlay):
            self.last = Change(True, [], [], self.hash, self.hash)
            return self.last
        cfg = apply_fixes(self.cfg, phase_fixes(self.cfg, name))
        reasons = self._judge(cfg) or self._judge(self.cfg, planned=True)
        if reasons:                                   # the phase's own settings, then the plan as it stands: it judges
            self.last = Change(False, reasons, [], self.hash, self.hash)   # every fix inside every phase, this one
            return self.last                                                          # included, once
        old, changes = self.hash, diff(self.cfg, cfg)
        self.overlay = self.overlay + [{"phase": name}]
        self.cfg, self.hash, self.version = cfg, hash_of(cfg), self.version + 1
        self._keep_overlay()
        self.last = Change(True, [], changes, old, self.hash)
        return self.last

    def take_fix(self, beam: str, fix: dict) -> Change:
        """One fix of a beam's cascade, through the same door as a hand edit."""
        b, cfg = self.cfg.get("beams", {}).get(beam, {}), apply_fixes(self.cfg, [fix])
        reasons = self._judge(cfg)
        if reasons:
            self.last = Change(False, reasons, [], self.hash, self.hash)
            return self.last
        old, changes = self.hash, diff(self.cfg, cfg)
        self.overlay = self.overlay + [{"beam": beam, "fix": fix, "cascade": b.get("cascade", [])}]
        self.cfg, self.hash, self.version = cfg, hash_of(cfg), self.version + 1
        self._keep_overlay()
        self.last = Change(True, [], changes, old, self.hash)
        return self.last

    def record(self, change: Change, step: int, run_dir: Path, origin: str = "hand") -> None:
        """One line in gym_changes.jsonl: when, what, whose (a hand edit or a beam's cascade), and the verdict."""
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)              # a folder removed under the run comes back for the record
        with (run_dir / "gym_changes.jsonl").open("a") as f:
            f.write(json.dumps({"step": step, "origin": origin, "accepted": change.accepted,
                                "reasons": change.reasons, "changes": change.diff,
                                "from": change.old_hash, "to": change.new_hash}) + "\n")
