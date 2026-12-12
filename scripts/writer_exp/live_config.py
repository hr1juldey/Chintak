"""The live gym's config: one TOML file beside the run, re-read at the end of every window.
Pure: no torch, no model. A broken edit never reaches the run. The last good version stays.
The live config is the file plus the fixes the alarms' cascades still owe (the overlay)."""
from __future__ import annotations

import copy
import hashlib
import json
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


def validate(cfg: dict, frozen: dict | None = None) -> list[str]:
    """Every reason the config may not be used, in plain words. An empty list means it may."""
    bad = [f"unknown section [{k}]" for k in cfg if k not in SECTIONS]
    if int(cfg.get("run", {}).get("window_steps", 100)) < 1:
        bad.append("run.window_steps: one or more steps in a window")
    cor = cfg.get("corruption", {})
    if not 0.0 <= float(cor.get("lo", 0.0)) <= float(cor.get("hi", 0.0)) <= 1.0:
        bad.append("corruption.hi and corruption.lo: each 0 to 1, lo not above hi")
    for name, s in cfg.get("signals", {}).items():
        if s.get("kind") not in SIGNAL_KINDS:
            bad.append(f"signal {name}: kind {s.get('kind')!r} is not one of {SIGNAL_KINDS}")
        if float(s.get("weight", 1.0)) < 0:
            bad.append(f"signal {name}: the weight is negative")
        if not 0.0 <= float(s.get("alpha", 0.0)) <= 1.0:
            bad.append(f"signal {name}: alpha 0 to 1")
        if s.get("asked", "hole") not in ("hole", "all"):
            bad.append(f"signal {name}: asked is hole or all")
        if s.get("kind") in ("table", "plugin") and not Path(str(s.get("path", ""))).is_file():
            bad.append(f"signal {name}: the file is not there: {s.get('path')!r}")
    for name, src in cfg.get("data", {}).get("sources", {}).items():
        if src.get("kind") not in SOURCE_KINDS:
            bad.append(f"source {name}: kind {src.get('kind')!r} is not one of {SOURCE_KINDS}")
        if float(src.get("weight", 1.0)) < 0:
            bad.append(f"source {name}: the weight is negative")
    for k in cfg.get("optim", {}):
        if k not in OPTIM_KEYS:
            bad.append(f"optim.{k}: not a setting the run can change while it trains")
    if cfg.get("walk", {}).get("mode", "soft") not in ("soft", "hard"):
        bad.append("walk.mode: soft or hard")
    pull = cfg.get("pull_up", {})
    w = pull.get("level_weights")
    if w is not None and (len(w) != 48 or any(float(x) < 0 for x in w)):
        bad.append("pull_up.level_weights: 48 shares, none negative, one a level")
    if not 0 <= int(pull.get("hand_through_level", 32)) <= 32:
        bad.append("pull_up.hand_through_level: 0 to 32")
    if not 0.0 <= float(pull.get("corrupt_share", 0.5)) <= 1.0:
        bad.append("pull_up.corrupt_share: 0 to 1")
    if float(cfg.get("plasticity", {}).get("perturb_scale", 0.0)) < 0:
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
        if int(b.get("tell_for", 10)) < 0:
            bad.append(f"beam {name}: tell_for is a count of windows, not negative")
        if int(b.get("watch_after", 6)) < 1:
            bad.append(f"beam {name}: watch_after is one window or more")
        if int(b.get("tell_again", 10)) < 0:
            bad.append(f"beam {name}: tell_again is a count of windows, not negative")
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
        if not ph.get("gate", {}).get("metric") or int(ph.get("gate", {}).get("windows", 1)) < 1:
            bad.append(f"phase {i}: its gate needs a metric and one window or more")
        if int(ph.get("max_steps", 0)) < 1:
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

    def __init__(self, path: Path, frozen: dict | None = None, run_dir: Path | None = None) -> None:
        self.path, self.frozen = Path(path), frozen
        self.overlay_path = Path(run_dir) / "gym.overlay.json" if run_dir else None
        self.overlay: list[dict] = []
        if self.overlay_path is not None and self.overlay_path.is_file():
            self.overlay = json.loads(self.overlay_path.read_text())
        self.base = load(self.path)[0]                 # the file's own table at the last accepted read
        self.cfg, self.overlay = overlay_of(self.base, self.overlay)
        reasons = validate(self.cfg, self.frozen)
        if reasons:
            raise SystemExit(f"{self.path}: the run may not start on this config: {reasons}")
        self.hash, self.version, self.history, self.last = hash_of(self.cfg), 0, [], None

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
        reasons = reasons or validate(cfg, self.frozen)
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
        reasons = validate(cfg, self.frozen)
        if reasons:
            self.last = Change(False, reasons, [], self.hash, self.hash)
            return self.last
        old, changes = self.hash, diff(self.cfg, cfg)
        self.overlay = self.overlay + [{"phase": name}]
        self.cfg, self.hash, self.version = cfg, hash_of(cfg), self.version + 1
        self._keep_overlay()
        self.last = Change(True, [], changes, old, self.hash)
        return self.last

    def take_fix(self, beam: str, fix: dict) -> Change:
        """One fix of a beam's cascade, through the same door as a hand edit."""
        b, cfg = self.cfg.get("beams", {}).get(beam, {}), apply_fixes(self.cfg, [fix])
        reasons = validate(cfg, self.frozen)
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
