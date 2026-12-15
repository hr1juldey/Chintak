"""The printer trainer (docs/design/PRINTER_AGAINST_THE_PAPER_2026-12-12.md; the plan of 12 Dec, Task P8).

The Next Concept Modeling paper's recipe, to the letter, on our frozen codebook: a generator built from
nothing, every level asked, the conditioning codes corrupted, the weight of a code position by the paper's
equation 10, AdamW 0.9 and 0.95 with weight decay 0.1, clip 1.0. It is the host of the live gym: the file
beside the run is read again at the end of every window, a phase enters by the gym's own door, and the
alarms tell, apply their pre-planned fixes, tell again, and stop only as the last resort.

The pure hands (Readings, live_lrs, mix_shares, example_row, unread, end_of_window, checkpoint_payload)
need no card. The card's part is `Run`.

What it touches: its own folder and the cache folder (the pages and the teacher codes, made once). No
trainer file, no checkpoint of record, no run of record, and the codebook is read, never written.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import codec_v2_data as D
from scripts.writer_exp import beams as BM
from scripts.writer_exp import data as DT
from scripts.writer_exp import live_config as LC
from scripts.writer_exp import p1_codes as P1
from scripts.writer_exp import phases as PH
from scripts.writer_exp import printer as PR
from scripts.writer_exp import printer_judge as PJ
from scripts.writer_exp import printer_track as PK
from scripts.writer_exp import predictor as PD
from scripts.writer_exp import predictor_train as PT0
from scripts.writer_exp import release as R
from scripts.writer_exp import targets as TG
from scripts.writer_exp.body import autocast_ctx
from scripts.writer_exp.metrics_registry import Registry
from scripts.writer_exp.t1_think import lr_at
from scripts.writer_exp.writer_train import BODY, FRAME, HOLE_JUDGE

JUDGE_HOLE = DT.Span((FRAME - HOLE_JUDGE) // 2, (FRAME + HOLE_JUDGE) // 2)   # the writer's own hole: the middle 256 tokens
SIZES = (64, 128, 256, 512)                                   # the holes of training, mixed (the owner, 8 Dec)
EVAL_PER_LANG, REF_PER_LANG, HELDOUT_EVERY = 208, 192, 26     # the predictor ladder's split of the 624 eval pages
PAPER_SMALLEST_PAGES, HALF_MILLION = 10_240_000, 500_000       # the paper's smallest teaching: 40,000 updates of 256 pages
EXPERIMENT = PK.REAL_EXPERIMENT                        # named once, in the trend module; kept for the tests that import it
NO_GYM = {"data": {"sources": {"local_pages": {}}}}                # without a gym's file the cached local pages serve alone
SIGNAL = "ce_codes"
IST = PT0.IST

# What this build reads from the gym's file. A setting it does not read stops the run at launch: a knob
# that does nothing is worse than none (the owner: it must never go on silently).
READ = {"run": {"window_steps"}, "optim": set(LC.OPTIM_KEYS), "walk": {"mode", "temperature"},
        "corruption": {"hi", "lo"}, "signals": {"kind", "enabled", "weight", "alpha", "asked", "top_level", "own_share", "own_upto"}}
STRICT = ("run", "optim", "walk", "corruption", "pull_up", "plasticity")


class StopRun(SystemExit):
    """The run stops itself, with the reason in plain words (written to STOP_REASON.txt)."""


class Finished(SystemExit):
    """The last phase ended by its own gate or its budget: the run is complete, not stopped."""


# ---- pure hands -----------------------------------------------------------------------------------------

def signal_weight(cfg: dict, name: str = SIGNAL) -> float:
    """A signal's weight in the live config. Without a gym every signal weighs one."""
    s = cfg.get("signals", {}).get(name, {})
    return float(s.get("weight", 1.0)) if s.get("enabled", True) else 0.0


@dataclass(frozen=True)
class Readings:
    """What ONE window holds. Read from the gym's live config when the window begins and used by every step
    in it: an edit lands at the next window, never in the middle of one. Without a gym: the paper's own."""
    weight: float = 1.0
    corrupt_hi: float = 0.9
    corrupt_lo: float = 0.1
    alpha: float = 0.0
    asked: str = "hole"
    top_level: int | None = None           # the last level the lesson asks for. Not written: every level (the paper)
    own_share: float = 0.0                 # the share of micro-batches taught on the generator's OWN codes in the hole (0: none)
    own_upto: int = 0                      # the last level an OWN lesson asks (the ceiling): the coarse floors first (the owner, 13 Dec)
    clip: float = 1.0
    weight_decay: float = 0.1
    lr_scale: float = 1.0
    lr: float | None = None
    walk: str = "soft"
    temperature: float = 1.0
    hole_sizes: tuple = SIZES
    warmup: int | None = None                # the file's warm-up when it names one, else the launch flag's

    @classmethod
    def from_config(cls, cfg: dict, name: str = SIGNAL) -> Readings:
        s, cor, o, w = cfg.get("signals", {}).get(name, {}), cfg.get("corruption", {}), cfg.get("optim", {}), cfg.get("walk", {})
        sizes = cfg.get("data", {}).get("mix", {}).get("hole_sizes")
        return cls(weight=signal_weight(cfg, name), corrupt_hi=float(cor.get("hi", 0.9)), corrupt_lo=float(cor.get("lo", 0.1)),
                   alpha=float(s.get("alpha", 0.0)), asked=str(s.get("asked", "hole")), clip=float(o.get("clip", 1.0)),
                   weight_decay=float(o.get("weight_decay", 0.1)), lr_scale=float(o.get("lr_scale", 1.0)),
                   lr=(float(o["lr"]) if o.get("lr") is not None else None), walk=str(w.get("mode", "soft")),
                   temperature=float(w.get("temperature", 1.0)),
                   hole_sizes=tuple(int(x) for x in (sizes or SIZES)),
                   warmup=(int(o["warmup"]) if o.get("warmup") is not None else None),
                   top_level=(int(s["top_level"]) if s.get("top_level") is not None else None),
                   own_share=float(s.get("own_share", 0.0)),
                   own_upto=(int(s["own_upto"]) if s.get("own_upto") is not None else 0))

    def in_words(self) -> str:
        own = "" if self.lr is None else f" x{self.lr:g}"
        asks = "every level" if self.top_level is None else f"levels 1 to {self.top_level}"
        ceiling = f", asking the levels 1 to {self.own_upto}" if self.own_upto else ""
        return (f"the codes weigh {self.weight:g}; corruption {self.corrupt_hi:g} at level 1 falling to {self.corrupt_lo:g} "
                f"at the last; alpha {self.alpha:g}; asked: {self.asked}; asks {asks}; clip {self.clip:g}; weight decay {self.weight_decay:g}; "
                f"learning rate x{self.lr_scale:g}{own}; walk {self.walk}; own lessons {self.own_share:g} of the micro-batches{ceiling}")


def level_weights(read: Readings, levels: list) -> list[float]:
    """The weight of ONE code position at each level (the paper, equation 10) times the signal's weight."""
    return [read.weight * w for w in PR.unit_weights(levels, read.alpha)]


def asked_levels(read: Readings, k: int) -> list[int]:
    """The levels ONE lesson asks for: 1 up to the last one named. Not named: every level, as the paper asks
    (Algorithm 1). 32 is the sketch alone, the cheaper lesson (the owner, 12 Dec: the first days of the week's
    run). A level this codebook does not have stops the run, by name."""
    top = int(k) if read.top_level is None else int(read.top_level)
    if not 1 <= top <= int(k):
        raise StopRun(f"signal {SIGNAL}: top_level {top}: this codebook has {int(k)} levels")
    return list(range(1, top + 1))


def level_problem(cfg: dict, k: int) -> list[str]:
    """The last-level setting against the codebook's own count: nothing, or the one reason. This is the check
    the trainer hands to the door, which reads a file and cannot know a codebook."""
    try:
        asked_levels(Readings.from_config(cfg), k)
    except StopRun as e:
        return [str(e)]
    return []


def readings_problem(cfg: dict, k: int) -> list[str]:
    """What the trainer's readings refuse in a file: the check the door is given. A last level this codebook
    does not have (`level_problem`); a reading that is not a number; a share that leaves an own lesson nothing
    to ask. The share's range is the file's own door's (live_config.validate). Never a crash: this runs at
    every window of a run nobody is watching."""
    try:
        bad, read = level_problem(cfg, k), Readings.from_config(cfg)
    except (TypeError, ValueError) as e:
        return [f"signal {SIGNAL}: a reading is not a number: {e}"]
    if not bad and read.own_share > 0:
        top = asked_levels(read, k)[-1]
        if not 2 <= read.own_upto <= top:
            bad.append(f"signal {SIGNAL}: own_share {read.own_share:g}, but own_upto {read.own_upto}: an own lesson asks a last "
                       f"level from 2 to the lesson's last ({top}), since a level needs one below it to stand on")
    return bad


def release_levels(release: Path) -> int:
    """The codebook's count of levels, read from the release's own small config: no weights are loaded. 0 when
    it cannot be read: a door then says the last level asked is not checked, and never guesses a count."""
    try:
        return len(json.loads((Path(release) / "config.json").read_text())["levels"])
    except (OSError, ValueError, KeyError, TypeError):
        return 0


def lesson_call(model, inp: dict, teacher: list, read: Readings, levels: list, k: int, scale: float, info: dict,
                upto: int = 0) -> None:
    """What one micro-batch asks of the loss: the levels the file names, no more; in an OWN lesson (`upto` above
    zero) only the levels 1 to the ceiling, each over the generator's own codes below it, the truth as labels.
    Read at the window, so an edit of the ceiling or of the last level asked lands at the next window like
    every other setting, with no stop."""
    which = [lev for lev in asked_levels(read, k) if not int(upto) or lev <= int(upto)]
    PR.printer_loss(model, inp, teacher, level_weights(read, levels), which, backward_each=True,
                    scale=scale, ask_all=read.asked == "all", info=info)


def live_lrs(lrs: list[float], lr_scale: float, lr_cfg: float | None, launch_lr: float) -> list[float]:
    """Every group's rate now: the schedule's rate x the file's plain factor x (the file's own number over the
    launch number). The cascades change the rate through `optim.lr_scale`."""
    ratio = (float(lr_cfg) / float(launch_lr)) if lr_cfg else 1.0
    return [float(x) * float(lr_scale) * ratio for x in lrs]


def step_rates(read: Readings, step: int, launch_lr: float, launch_warmup: int, steps: int) -> list[float]:
    """The learning rate now, under the warm-up in force: the file's when it names one, else the launch
    flag's. (The file's `optim.warmup` used to pass every door and be read by nothing.)"""
    warm = launch_warmup if read.warmup is None else int(read.warmup)
    return live_lrs([lr_at(step, warm, launch_lr, int(steps))], read.lr_scale, read.lr, launch_lr)


def mix_shares(cfg: dict) -> dict[str, float]:
    """What the config asks of each enabled source, in percent of the window's lessons. They add up to 100."""
    src = {k: float(v.get("weight", 1.0)) for k, v in cfg.get("data", {}).get("sources", {}).items() if v.get("enabled", True)}
    if not src or sum(src.values()) <= 0:
        raise SystemExit("no source of lessons is enabled with a weight above zero: the run has nothing to teach")
    total = sum(src.values())
    return {k: 100.0 * v / total for k, v in src.items()}


def days(pages_a_second: float, pages: int) -> float:
    """The days a teaching of `pages` takes at that pace. A pace of zero is a fault, never a number."""
    if not pages_a_second > 0:
        raise ValueError(f"pages a second {pages_a_second}: not a pace")
    return float(pages) / float(pages_a_second) / 86400.0


def example_row(cfg: dict, n_levels: int) -> dict:
    """Every key a row can hold, with no value. The trainer checks it against the registry BEFORE the first
    window, so a name without a meaning stops the run at launch, not at its first row."""
    row = {"step": None, "window_seconds": None, "training_seconds": None, "pages_a_second": None,
           "examples_seen_count": None, "train_loss_codes_nats": None, "train_loss_ce_codes_nats": None,
           "gym_config_version": None, "gym_phase_index": None, "card_memory_peak_mebibytes": None,
           "sketch_codes_right_percent": None, "hole_tokens_right_percent": None, "holes_exact_percent": None,
           "asked_top_level": None, "own_lessons_asked_percent": None, "own_lessons_served_percent": None}
    for name in (cfg.get("data", {}).get("sources") or {}):
        row[f"mix_{name}_asked_percent"], row[f"mix_{name}_served_percent"] = None, None
    for k in range(1, int(n_levels) + 1):
        row[f"level_{k}_codes_right_percent"] = None
    for name in cfg.get("beams", {}) or {}:
        row[f"beam_{name}_fired"] = None
    return row


def undeclared(row: dict, registry: Registry) -> list[str]:
    """The row's names that configs/metrics.toml does not declare. `step` is where, not what."""
    out = []
    for k, v in row.items():
        if k == "step":
            continue
        try:
            registry.check(k)
        except KeyError:
            out.append(k)
    return out


SOURCE_KEYS = ("kind", "enabled", "weight")                       # what this build reads of a source of lessons


def _unread_key(dotted: str) -> bool:
    parts = str(dotted).split(".")
    if parts[0] == "signals":
        return len(parts) != 3 or parts[1] != SIGNAL or parts[2] not in READ["signals"]
    if parts[0] == "data":
        if len(parts) < 2:
            return True                                             # "data" on its own names nothing
        of_a_source = parts[1] == "sources" and len(parts) == 4 and parts[3] in SOURCE_KEYS
        of_the_mix = parts[1] == "mix" and len(parts) == 3 and parts[2] == "hole_sizes"
        return not (of_a_source or of_the_mix)
    return len(parts) != 2 or parts[0] not in READ or parts[1] not in READ[parts[0]]


def unread(cfg: dict) -> list[str]:
    """A setting in the live config that this build does not read."""
    out = [f"{sec}.{k}" for sec in STRICT for k in cfg.get(sec, {}) if k not in READ.get(sec, set())]
    out += [f"data.sources.{name}.{k}" for name, s in (cfg.get("data", {}).get("sources") or {}).items()
            for k in s if k not in SOURCE_KEYS]
    out += [f"signals.{name}" for name, s in cfg.get("signals", {}).items()
            if (name != SIGNAL and s.get("enabled", True)) or any(k not in READ["signals"] for k in s)]
    out += [f"data.mix.{k}" for k in cfg.get("data", {}).get("mix", {}) if k != "hole_sizes"]
    return out


def unread_phase(phase: dict) -> list[str]:
    return [f"phase {phase.get('name')}: {k}" for k in phase.get("set", {}) if _unread_key(str(k))]


def unread_plan(cfg: dict) -> list[str]:
    """The same, for what has not happened yet: a cascade's fixes and the phases' settings."""
    out = [f"beam {name}: fix {i}: {f['set']}" for name, b in cfg.get("beams", {}).items()
           for i, f in enumerate(b.get("cascade", []), 1) if _unread_key(str(f.get("set")))]
    return out + [u for ph in cfg.get("phases", []) for u in unread_phase(ph)]


def unwritten(cfg: dict, row: dict) -> list[str]:
    """An alarm or a gate on a name the run never writes: an alarm that could never ring, or one that
    rings from its first window. Said at the door, by name."""
    out = [f"beam {name}: its metric {b['metric']!r} is not a name this run writes"
           for name, b in cfg.get("beams", {}).items() if b.get("metric") and b["metric"] not in row]
    return out + [f"phase {p.get('name')}: its gate reads {p['gate']['metric']!r}, which this run does not write"
                  for p in cfg.get("phases", [])
                  if p.get("gate", {}).get("metric") and p["gate"]["metric"] not in row]


def lesson_plan(seed: int, step: int, n_train: int, pages: int, sizes=SIZES, judge_every: int = 4) -> list[tuple[int, DT.Span]]:
    """The lessons of one update: `pages` training pages, each with its hole. One in four is the judge's own
    hole, the rest a hole of a mixed size anywhere in the page. A pure function of (seed, step)."""
    if n_train < 1 or pages < 1:
        raise StopRun(f"{pages} pages asked of {n_train} training pages: nothing to serve")
    rng = DT.seeded_rng("printer", seed, step)
    pick = rng.sample(range(int(n_train)), int(pages)) if pages <= n_train else [rng.randrange(int(n_train)) for _ in range(int(pages))]
    sizes = tuple(int(s) for s in sizes) or SIZES
    return [(p, JUDGE_HOLE if (step * pages + i) % judge_every == 0 else P1.hole_span(FRAME, rng.choice(sizes), rng))
            for i, p in enumerate(pick)]


def own_flags(seed: int, step: int, share: float, n_micro: int) -> list[bool]:
    """Which micro-batches of one update are OWN lessons (the teacher's codes below in the others, the lesson as
    before). A pure function of (seed, step, share, n_micro) from a generator of its own: the same run draws the
    same lessons, the corruption's draws never move, and a share of zero draws nothing at all. One flag for each
    micro-batch, so the two lists always meet."""
    if not 0.0 <= float(share) <= 1.0:
        raise ValueError(f"own share {share}: 0 to 1")
    if int(n_micro) < 1:
        return []
    if float(share) <= 0:
        return [False] * int(n_micro)
    rng = DT.seeded_rng("printer-own", seed, step)
    return [rng.random() < float(share) for _ in range(int(n_micro))]


def guard_batch(info: dict, step: int) -> None:
    """What a micro-batch must be before the optimizer moves: units were asked, and the loss is a number."""
    if info.get("units", 0) == 0:
        raise StopRun(f"no unit was asked in a micro-batch at step {step}: every hole of it was empty")
    ce = BM.as_number(info.get("ce"))
    if ce is None or not math.isfinite(ce):
        raise StopRun(f"the training loss is not a number at step {step}: {info.get('ce')}")


def per_asked(ce: float, units: float) -> float | None:
    """The cross-entropy for one asked unit. None when nothing was asked: a missing number is never a zero,
    and a real half is never rounded up to a whole to divide by."""
    return None if not units > 0 else ce / units


def cfg_line(gym: LC.Gym, state: dict, run_dir: Path, live: dict) -> dict:
    """The settings the NEXT window runs on, as numbers for the row (docs/design/MLFLOW_ONE_TRAINING_2026-12-14.md):
    read the trainer's way, from the live config after this window's changes. `live` carries what the config cannot
    know: the rate the last step ran at, the launch's step ceiling, the codebook's level count. The version rises by
    one at every taken change; the relaunch is the count of launches, this one included. A setting that is no number
    raises HERE, when the line is built, never inside the registry."""
    read = Readings.from_config(gym.cfg)
    top = live.get("levels") if read.top_level is None else int(read.top_level)
    return PK.cfg_numbers(lr=live.get("lr"), lr_scale=read.lr_scale, alpha=read.alpha, top_level=top,
                          own_share=read.own_share, own_upto=read.own_upto, corruption_hi=read.corrupt_hi,
                          corruption_lo=read.corrupt_lo, phase=state["phase"], version=gym.version,
                          relaunch=PK.launches(run_dir), steps_ceiling=live.get("steps"))


def end_of_window(gym: LC.Gym | None, state: dict, row: dict, run_dir: Path, say, live: dict | None = None) -> list[dict]:
    """The gym's hands, once a window, after the row's readings are in it and BEFORE it is written: the file,
    the phase, then the alarms. `state` is the run's own memory. Fills the row's version, phase and alarm
    keys, and, when `live` is given, the row's cfg.* line (the settings the next window runs on). Raises StopRun
    when a beam says stop, or when the file now holds what this build cannot read."""
    if gym is None:
        return []
    run_dir, step = Path(run_dir), int(row["step"])
    change = gym.tick(step, row)
    if change is not None:
        gym.record(change, step, run_dir, origin="hand")
        say("the file was edited: " + ("taken: " + ", ".join(change.diff) if change.accepted else "REFUSED: " + "; ".join(change.reasons)))
    row["gym_config_version"] = gym.version
    phases = gym.cfg.get("phases", [])
    if state["phase"] < len(phases):
        word, why = PH.due(phases[state["phase"]], gym.history, step, state["phase_start"])
        if word in (PH.FLAT, PH.BUDGET):
            if state["phase"] + 1 >= len(phases):
                raise Finished(f"the last phase '{phases[state['phase']]['name']}' ended: {why}. The run is complete")
            old, name = phases[state["phase"]]["name"], phases[state["phase"] + 1]["name"]
            change = gym.enter_phase(name)
            gym.record(change, step, run_dir, origin=f"phase:{name}")
            if change.accepted:
                say(f"phase '{old}' ended ({why}). Phase '{name}' begins: its settings are live")
                state["phase"], state["phase_start"] = state["phase"] + 1, step
                (run_dir / "phase.json").write_text(json.dumps({"phase": state["phase"], "phase_start": step, "name": name}))
                row["gym_phase_index"] = state["phase"]
            else:
                # To go on as if the harder lesson were live would be to go on in silence under the wrong one.
                say(f"phase '{old}' ended ({why}), but phase '{name}' could NOT be entered: REFUSED: "
                    + "; ".join(change.reasons)
                    + f". The run stays in '{old}' and says so at every window until the file is mended")
    events = BM.judge(gym.cfg, gym.history, state["beams"])
    for ev in events:
        row[f"beam_{ev['beam']}_fired"] = 1
        say(f"ALARM {ev['beam']}: {ev['message']} ({ev['reading']}). {ev['note']}")
        if ev.get("fix") is not None:
            change = gym.take_fix(ev["beam"], ev["fix"])
            gym.record(change, step, run_dir, origin=f"beam:{ev['beam']}")
            say("  its fix " + ("is live: " + ", ".join(change.diff) if change.accepted else "was REFUSED: " + "; ".join(change.reasons)))
    bad = unread(gym.cfg) + unread_plan(gym.cfg) + unwritten(gym.cfg, row)
    row["gym_config_version"] = gym.version                         # the version the NEXT window runs on
    if live is not None:                                             # the settings the next window runs on, as numbers
        try:
            row.update(cfg_line(gym, state, run_dir, live))
        except (TypeError, ValueError) as e:                         # a setting that is no number: said, the row stays whole
            say(f"TRACKER OFF for this window: the settings line could not be built ({type(e).__name__}: {e})")
    if bad:
        raise StopRun("the file now holds what this build does not read: " + ", ".join(bad))
    stops = [e for e in events if e["then"] == "stop"]
    if stops:
        raise StopRun("; ".join(f"{e['beam']}: {e['message']} ({e['reading']})" for e in stops))
    return events


def checkpoint_payload(model_sd: dict, opt_sd: dict, step: int, examples: int, gym_hash: str | None,
                       gym_version: int, phase: dict, args: dict) -> dict:
    """What a checkpoint holds. The gym's hash and version ride with it: a resume knows which file taught it."""
    return {"format": 1, "model": model_sd, "opt": opt_sd, "step": int(step), "examples_seen": int(examples),
            "gym_config_hash": gym_hash, "gym_config_version": int(gym_version), "phase": dict(phase), "args": args}


def save_due(windows: int, save_every, since_save: float, save_minutes) -> bool:
    """Whether a checkpoint is due at a window's end. With minutes given, by the clock alone: once they have passed
    since the last one, in a slow phase as in a fast one, so a cut of the power costs at most that much training and
    the drive gets one write an hour at most (the owner, 13 Dec). Without them, by the window count, as before; a
    count of zero is no count and never divides."""
    if save_minutes:
        return since_save >= 60.0 * float(save_minutes)
    return int(save_every) > 0 and windows % int(save_every) == 0


def save_checkpoint(path: Path, payload: dict) -> None:
    """Written under a temporary name, flushed to the drive, then put in place with one rename: a cut of the
    power at any moment leaves the last good checkpoint whole under its name, never a half one. A write that
    fails takes its half away and says so: the last good one stays."""
    path, tmp = Path(path), Path(path).with_suffix(".tmp")
    try:
        with tmp.open("wb") as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass                                            # the write's own error is the one to hear
        raise


# ---- the card -------------------------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="its own folder, runs/printer/<name>")
    p.add_argument("--steps", type=int, default=40000, help="updates planned (the paper's smallest: 40,000)")
    p.add_argument("--pages", type=int, default=256, help="pages an update (the paper's smallest: 256)")
    p.add_argument("--micro", type=int, default=8, help="pages at once; 0 = let the first step say what fits")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=500, help="updates of linear warm-up (the paper: 500 to 1,000)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--window", type=int, default=100, help="updates in a window, when there is no gym's file")
    p.add_argument("--exam-every", type=int, default=1000, help="the needle is read every this many updates")
    p.add_argument("--save-every", type=int, default=1, help="a checkpoint every this many windows")
    p.add_argument("--save-minutes", type=int, default=0, help="a checkpoint once this many minutes have passed since the last one, whatever the window count (0: by --save-every)")
    p.add_argument("--exam-batch", type=int, default=8)
    p.add_argument("--judge-model", default="none",
                   help="the paper's judge: the name of a language model in the local cache that is not ours (gpt2), whose "
                        "perplexity of the spelled hole's text is written as hole_text_ppl; none leaves it None. ROUGE-L "
                        "(hole_rouge_l_percent) is always taken. The trainer never talks to the network for it.")
    p.add_argument("--gym-config", default="", help="the live gym's file beside the run (runs/<run>/gym.toml)")
    p.add_argument("--gym-card", action="store_true", help="say what the run would read from --gym-config, and exit")
    p.add_argument("--mlflow", action="store_true", help="a long run: MLflow on (the owner's rule)")
    p.add_argument("--smoke", action="store_true", help="12 updates of 8 pages, exams at the start and the end: the pace and the plumbing")
    p.add_argument("--profile", action="store_true", help="save the kernels' baseline: the loss on one batch and one step's profile")
    p.add_argument("--compile", choices=("off", "try", "on"), default="try", help="torch.compile: tried once at launch; a failure leaves it off")
    p.add_argument("--resume", default="", help="a checkpoint of this trainer: continue from it")
    p.add_argument("--device", default="cuda")
    p.add_argument("--release", default=str(ROOT / "runs" / "exports" / "codebook" / "v2.0"))
    p.add_argument("--data", default=str(ROOT / "data" / "stack_v2"))
    p.add_argument("--cache", default=str(ROOT / "runs" / "predictor" / "cache"), help="the pages and the teacher codes, made once")
    p.add_argument("--pool", default=str(ROOT / "runs" / "predictor" / "cache" / "pages_6240.npz"), help="the local pages of lessons")
    p.add_argument("--width", type=int, default=768, help="the paper's size")
    p.add_argument("--layers", type=int, default=12)
    p.add_argument("--heads", type=int, default=12)
    p.add_argument("--ffn", choices=PD.FFNS, default="gelu", help="the reference's own default: plain GELU")
    p.add_argument("--dropout", type=float, default=0.1)
    return p


def apply_smoke(a) -> None:
    a.steps, a.pages, a.micro, a.exam_every, a.save_every = 12, 8, 8, 12, 1
    # A smoke carries tracking only when it names its own database (PRINTER_TRACK_DB): then it lands in
    # chintak.smoke, never beside the real runs. Without the variable the smoke is without tracking, as before.
    a.mlflow = bool(os.environ.get("PRINTER_TRACK_DB"))


class Run:
    """One run's whole world: the release, the pages, the teacher codes, the gym, the rows, the exam."""

    def __init__(self, a):
        self.a = a
        self.out = Path(a.out).resolve()
        self.run = self.out.name
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "args.json").write_text(json.dumps(vars(a), indent=1))
        self.dev = torch.device(a.device)
        self.amp = self.dev.type == "cuda"
        if self.amp:
            torch.cuda.reset_peak_memory_stats(self.dev)
        self.registry = Registry()
        self.rel = R.load_release(a.release, verify_sha=True, device=a.device)
        self.levels = [int(x) for x in self.rel.levels]
        self.n_codes = int(self.rel.config["model"]["codes"])
        self.K = len(self.levels)
        self.every = list(range(1, self.K + 1))                  # the EXAM walks every level, whatever the lesson asks
        self.judge = PJ.Judge(str(getattr(a, "judge_model", "none")), device="cpu", say=self.say)   # the judge never sits on the card (15 Dec 2026)
        self.vq = self.rel.model.vq
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(BODY)
        pad = tok.convert_tokens_to_ids("<|fim_pad|>")
        if pad is None or pad < 0:
            raise SystemExit("the tokenizer has no <|fim_pad|>")
        self.pad_id = int(pad)
        self.cache = Path(a.cache)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.gen = torch.Generator(device=self.dev).manual_seed(int(a.seed))
        self.gym = (LC.Gym(Path(a.gym_config), frozen=self.frozen(), run_dir=self.out,
                           check=lambda cfg: readings_problem(cfg, self.K)) if a.gym_config else None)   # the door knows the codebook's count
        cfg = self.gym.cfg if self.gym else {}
        bad = (unread(cfg) + unread_plan(cfg) + unwritten(cfg, example_row(cfg, self.K))
               + undeclared(example_row(cfg, self.K), self.registry))
        if bad:
            raise SystemExit(f"this run may not start: {bad}")
        self.state = {"phase": 0, "phase_start": 0, "beams": {}, "step": 0, "examples": 0}
        self.ml: PK.Guard | None = None                            # the trend's guard
        self.trend: PK.Trend | None = None                         # the lock it holds, alive as long as this process
        self.last_lr: float | None = None                          # the rate the last step ran at
        self.cfg_version_said: float | None = None                 # the version whose words were last written to the store
        names = [p["name"] for p in cfg.get("phases", [])]
        if self.gym is not None and names and not any(e.get("phase") == names[0] for e in self.gym.overlay):
            change = self.gym.enter_phase(names[0])              # the first phase begins with the run
            if not change.accepted:
                raise SystemExit(f"the first phase '{names[0]}' may not begin: {change.reasons}")
            self.gym.record(change, 0, self.out, origin=f"phase:{names[0]}")
        self.asked_top = None                                   # the lesson's last level, as it was last said
        if int(a.micro or 0) == 0 and asked_levels(self.readings(), self.K)[-1] < self.K:
            raise SystemExit("--micro 0 fits the batch under the lesson as it stands, and this file asks for fewer levels "
                             "than the codebook has: switched to more levels under the run, it could die on memory at "
                             "the switch. Name --micro (8 fits every level on this card).")
        self.load_pages()
        self.load_bias()

    def frozen(self) -> dict:
        a = self.a
        return {"model": f"{a.width}x{a.layers}x{a.heads}", "codebook": (self.rel.sha256 or "noverify")[:12],
                "batch": int(a.pages), "accum": int(a.micro or 0), "optimizer": "adamw",
                "precision": "bf16" if self.amp else "fp32", "seed": int(a.seed)}

    def say(self, text: str) -> None:
        PT0.gateway(text, run=self.run)

    def cached_codes(self, all_pages: np.ndarray) -> torch.Tensor:
        """[pages, sum(levels)] the codebook's own codes, on the processor (a micro-batch goes to the card)."""
        f = self.cache / f"codes_{(self.rel.sha256 or 'noverify')[:12]}_{len(all_pages)}.pt"
        if f.exists():
            return torch.load(f, map_location="cpu", weights_only=True)
        self.say(f"coding {len(all_pages)} pages with the codebook (once; kept as {f.name})")
        bank = P1.encode_bank(self.rel, all_pages, self.dev, self.amp)
        tmp = f.with_suffix(".tmp.pt")
        torch.save(bank.cpu(), tmp)
        tmp.replace(f)
        return bank.cpu()

    def load_pages(self) -> None:
        pages, langs = DT.eval_pages_array(DT.load_eval_pages(self.a.data), EVAL_PER_LANG)
        teach_idx, judge_idx = P1.split_by_language(langs, REF_PER_LANG)
        pool = np.load(self.a.pool)["pages"]
        PT0.guard_never(pool, pages)                              # no eval page ever trains: a stop, never a warning
        n = len(pool)
        bank = self.cached_codes(np.concatenate([pool, pages]))
        self.pool, self.bank = pool, bank[:n]
        self.train_idx, self.held_idx = PT0.split_pool(n, HELDOUT_EVERY)
        self.judge_pages = pages[np.asarray(judge_idx)]
        self.judge_codes = bank[n:][torch.as_tensor(np.asarray(judge_idx))]
        ref = bank[n:][torch.as_tensor(np.asarray(teach_idx))]
        self.top = P1.majority_codes(ref, self.levels, self.n_codes)
        self.floor = P1.floor_level({}, TG.split_codes(self.judge_codes, self.levels),
                                    [P1.unit_rows(L, FRAME, JUDGE_HOLE) for L in self.levels], self.top)
        (self.out / "baseline.json").write_text(json.dumps(PT0.plain({
            "pool": str(self.a.pool), "pages_train": len(self.train_idx), "pages_held": len(self.held_idx),
            "judge_pages": len(self.judge_pages), "level_lengths": self.levels, "common_code_floor_percent": self.floor,
            "release_sha256": self.rel.sha256}), indent=1))

    def load_bias(self) -> None:
        """Only valid codes (the owner, 12 Dec): the bias of each level from the TRAINING pages' own codes.
        The judge pages are never looked at for it."""
        counts = PR.live_counts(self.bank[torch.as_tensor(self.train_idx)], self.levels, self.n_codes)
        self.bias = PR.prior_bias(counts, PR.valid_mask(counts))
        self.dead = (~PR.valid_mask(counts)).sum(-1).tolist()

    def live(self, lr: float | None) -> dict:
        """What the config cannot know for the row's cfg.* line: the rate a step ran at, the ceiling, the levels."""
        return {"lr": lr, "steps": int(self.a.steps), "levels": self.K}

    def cfg_line(self, live: dict) -> dict:
        """The row's cfg.* line from the run's own state; without a gym, the launch's numbers alone."""
        if self.gym is None:
            return PK.cfg_numbers(lr=live.get("lr"), steps_ceiling=live.get("steps"), top_level=live.get("levels"),
                                  phase=self.state["phase"], version=0, relaunch=PK.launches(self.out))
        return cfg_line(self.gym, self.state, self.out, live)

    def add_cfg(self, row: dict, live: dict) -> None:
        try:
            row.update(self.cfg_line(live))
        except (TypeError, ValueError) as e:                         # a setting that is no number: said, the row stays whole
            self.say(f"TRACKER OFF for this window: the settings line could not be built ({type(e).__name__}: {e})")

    def refresh_tags(self) -> None:
        """The words the line is read against: the phases with their steps, the door's own changes, newest last.
        Written when the version changes, never at every window."""
        if self.ml is None:
            return
        phases = list(self.gym.cfg.get("phases", [])) if self.gym else []
        names = [p.get("name") for p in phases]
        file = self.out / "gym_changes.jsonl"
        starts: dict[int, int] = {}
        if file.exists() and names:
            try:
                lines = file.read_text(errors="replace").splitlines()
            except OSError:
                lines = []
            for raw in lines:
                try:
                    c = json.loads(raw)
                except ValueError:
                    continue
                origin = str(c.get("origin", "")) if isinstance(c, dict) else ""
                if isinstance(c, dict) and c.get("accepted") and origin.startswith("phase:") and origin[6:] in names:
                    starts.setdefault(names.index(origin[6:]), int(c["step"]))
        self.ml.set_tags({"phases": PK.phase_words(phases, starts, self.state["step"], window=self.window_steps()),
                          "changes": PK.changes_words(file)})

    def readings(self) -> Readings:
        return Readings.from_config(self.gym.cfg if self.gym else {})

    def window_steps(self) -> int:
        return int(self.gym.cfg.get("run", {}).get("window_steps", 100)) if self.gym else int(self.a.window)

    def lesson_top(self) -> int:
        """The last level the NEXT window's lesson asks for; said aloud when it changes. The file's door has
        already refused a level this codebook does not have, so what is left can only be a good one."""
        top = asked_levels(self.readings(), self.K)[-1]
        if top != self.asked_top:
            self.say(f"the lesson now asks levels 1 to {top} of {self.K}")
            self.asked_top = top
        return top

    def inputs(self, codes: torch.Tensor, pages_np: np.ndarray, spans) -> dict:
        x = torch.as_tensor(np.asarray(pages_np, dtype=np.int64), device=self.dev)
        with autocast_ctx(self.dev, self.amp):
            z = PD.frames_of(self.rel.model._encode_pre_quant, x, spans, self.pad_id)
        return PD.page_inputs(self.vq, codes, z, PD.level_masks_batch(spans, self.levels, FRAME), self.levels)

    def micro(self, model, read: Readings, plan, scale: float, info: dict, own: bool = False) -> None:
        """One micro-batch: the conditioning codes corrupted (the paper, Algorithm 1, step 2), the true codes
        kept as labels, the loss sent backward a level at a time, for the levels the file asks and no more.
        `own` is an OWN lesson (the owner, 13 Dec: copy the exam exactly, coarse first): the exam done slowly
        with the answer marked. The generator first writes the hole's codes of the levels 1 to under the
        ceiling itself, by the exam's own walk, over the true codes everywhere else; then every level under the
        ceiling is asked over exactly what it read in that walk, the truth as labels."""
        model.train()
        idx = self.train_idx[np.asarray([p for p, _ in plan])]
        spans = [s for _, s in plan]
        codes = self.bank[torch.as_tensor(idx)].to(self.dev)
        if own:
            inp = self.walked(model, codes, self.pool[idx], spans, read)
        else:
            shown = PR.corrupt_codes(codes, self.levels, read.corrupt_hi, read.corrupt_lo, self.n_codes, self.gen)
            inp = self.inputs(shown, self.pool[idx], spans)
        with autocast_ctx(self.dev, self.amp):
            lesson_call(model, inp, TG.split_codes(codes, self.levels), read, self.levels, self.K, scale, info,
                        upto=int(read.own_upto) if own else 0)

    def walked(self, model, codes, pages_np, spans, read: Readings) -> dict:
        """An OWN lesson's first half: the exam's own walk, call for call (soft or hard as the file says, in
        eval mode, no gradient), from level 1 up to under the ceiling `own_upto`, over the TRUE codes everywhere
        outside the hole. Back come the inputs of the levels 1 to the ceiling: each one exactly what it read in
        the walk, its own codes below it in the hole and nothing handed."""
        was, upto = model.training, int(read.own_upto)
        inp = self.inputs(codes, pages_np, spans)
        model.eval()
        try:
            with autocast_ctx(self.dev, self.amp):
                out = PR.walk(model, self.vq, inp, TG.split_codes(codes, self.levels), list(range(1, upto)),
                              soft=read.walk == "soft", temperature=read.temperature)
        finally:
            model.train(was)
        return {**inp, "x": out["xs"] + list(inp["x"][upto:])}

    def fit_micro(self, model, read: Readings) -> int:
        """The most pages that fit on the card at once, found by trying."""
        plan = lesson_plan(self.a.seed, 1, len(self.train_idx), 32)
        for n in (32, 16, 8, 4, 2, 1):
            try:
                self.micro(model, read, plan[:n], 1.0, {})
                self.opt.zero_grad(set_to_none=True)
                self.say(f"{n} pages fit on the card at once")
                return n
            except torch.cuda.OutOfMemoryError:
                self.opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
        raise SystemExit("not even one page fits on the card at this size")

    @torch.no_grad()
    def exam(self, model, read: Readings, step: int | None = None) -> dict:
        """THE NEEDLE. The printer walks all 48 levels on the judge pages' holes with nothing handed, its own
        codes feeding the next level. sketch_codes_right_percent: its coarse codes (levels 1 to 32) that equal
        the codebook's. Then the reader spells the hole and its tokens are counted.
        Every level is walked whatever the lesson asks (the owner, 12 Dec: B, then A). The coarse levels never
        look at the fine ones, so the needle is one quantity on both sides of a switch, and no true fine code
        is ever handed to the reader: in B the token number reads LOW, and that is the truth about the product.
        WHAT IT SPELLED IS KEPT (the owner, 15 Dec: "Okay do it. Do it like that"): exams/step_*.pt holds the
        spelled hole, the true hole and the page, so the model's grade (scripts/writer_exp/paper_grade.py) reads
        them from the disk; the trainer itself never talks to the network, and a failing write is said, not fatal."""
        model.eval()
        right, units = [0] * self.K, [0] * self.K
        tok_right, exact, spelled, truths, pages = [], 0, [], [], []
        for s in range(0, len(self.judge_pages), int(self.a.exam_batch)):
            sl = slice(s, s + int(self.a.exam_batch))
            pages_np = self.judge_pages[sl]
            codes = self.judge_codes[sl].to(self.dev)
            spans = [JUDGE_HOLE] * len(pages_np)
            with autocast_ctx(self.dev, self.amp):
                out = PR.walk(model, self.vq, self.inputs(codes, pages_np, spans), TG.split_codes(codes, self.levels),
                              self.every, soft=read.walk == "soft", temperature=read.temperature)
                truth = torch.as_tensor(np.asarray(pages_np, dtype=np.int64), device=self.dev)
                toks = TG.readout_tokens(self.rel.model, out["z_hat"][:, JUDGE_HOLE.a:JUDGE_HOLE.b])
            eq = toks == truth[:, JUDGE_HOLE.a:JUDGE_HOLE.b]
            tok_right += eq.float().mean(1).tolist()
            exact += int(eq.all(1).sum())
            right = [a + int(b) for a, b in zip(right, out["right"], strict=True)]
            units = [a + int(b) for a, b in zip(units, out["units"], strict=True)]
            spelled.append(toks.cpu())
            truths.append(truth[:, JUDGE_HOLE.a:JUDGE_HOLE.b].cpu())
            pages.append(np.asarray(pages_np, dtype=np.int32))
        sketch = sum(right[:32]) / max(1, sum(units[:32]))
        row = {"sketch_codes_right_percent": round(100.0 * sketch, 3),
               "hole_tokens_right_percent": round(100.0 * float(np.mean(tok_right)), 3),
               "holes_exact_percent": round(100.0 * exact / max(1, len(tok_right)), 3)}
        row.update({f"level_{k + 1}_codes_right_percent": round(100.0 * r / max(1, u), 2) for k, (r, u) in enumerate(zip(right, units))})
        # THE PAPER'S JUDGE (the owner, 14 Dec: data ours, recipe theirs): both measures on the spelled holes, once
        # for the whole exam, so the means are over holes and tokens and not over batches.
        row.update(self.judge.score(torch.cat(spelled), torch.cat(truths), self.rel.tokenizer))
        if step is not None:
            self.keep_exam(int(step), torch.cat(spelled), torch.cat(truths), pages, JUDGE_HOLE.a)
        return row

    def keep_exam(self, step: int, spelled: torch.Tensor, truth: torch.Tensor, pages: list, a: int) -> None:
        """exams/step_*.pt: what the exam spelled, the truth and the page, for the model's grade to read."""
        try:
            d = self.out / "exams"
            d.mkdir(parents=True, exist_ok=True)
            f = d / f"step_{step:09d}.pt"
            torch.save({"spelled": spelled.to(torch.int32), "truth": truth.to(torch.int32),
                        "page": torch.as_tensor(np.concatenate(pages) if pages else np.zeros((0, 0), dtype=np.int32)),
                        "a": int(a)}, f)
        except Exception as e:                                    # the needle is never lost for a kept file
            self.say(f"THE EXAM: the spelled holes of step {step} could not be kept: {type(e).__name__}: {e}")

    def peak_mib(self) -> int | None:
        return int(torch.cuda.max_memory_allocated(self.dev) // 2**20) if self.amp else None

    def _rows(self) -> list[dict]:
        f = self.out / "rows.jsonl"
        return [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []

    def write_row(self, row: dict, ml) -> None:
        bad = undeclared(row, self.registry)
        if bad:
            raise StopRun(f"a row holds names that are not declared in configs/metrics.toml: {bad}")
        try:
            with (self.out / "rows.jsonl").open("a") as f:
                f.write(json.dumps(PT0.plain(row)) + "\n")
        except OSError as e:                                      # the folder removed under the run: said, never silent
            raise StopRun(f"the run's folder cannot be written ({self.out}): {e}") from e
        for k, v in row.items():
            if k != "step" and v is not None:
                self.registry.log(ml, k, v, int(row["step"]))

    def save(self, model, opt, state: dict) -> None:
        """A checkpoint each window. The random states ride with it: a resume draws what a straight run would
        have drawn (the corruption, the dropout), so it continues with the same numbers."""
        pay = checkpoint_payload(
            self.raw.state_dict(), opt.state_dict(), state["step"], state["examples"],
            self.gym.hash if self.gym else None, self.gym.version if self.gym else 0,
            {"phase": state["phase"], "phase_start": state["phase_start"]}, vars(self.a))
        pay["rng"] = {"torch": torch.get_rng_state(), "gen": self.gen.get_state(),
                      "cuda": torch.cuda.get_rng_state(self.dev) if self.amp else None}
        try:
            save_checkpoint(self.out / "checkpoint.pt", pay)
        except OSError as e:
            raise StopRun(f"the checkpoint cannot be written ({self.out}): {e}") from e

    def baseline(self, model, read: Readings) -> None:
        """What is saved for the kernels (docs/design/CUSTOM_KERNELS_2026-12-12.md): the loss on one fixed
        batch and one step's profile, with the commit's hash. Cheap now, impossible to recover later."""
        d = self.out / "baseline"
        d.mkdir(exist_ok=True)
        plan = lesson_plan(self.a.seed, 1, len(self.train_idx), min(int(self.a.micro), 8))
        info: dict = {}
        self.micro(model, read, plan, 1.0, info)
        self.opt.zero_grad(set_to_none=True)
        sha = ""
        try:
            from src.tracking import git_sha
            sha = git_sha()
        except Exception:                                         # a reading, not the run: never stop for it
            sha = ""
        (d / "loss_one_batch.json").write_text(json.dumps(PT0.plain({
            "nats_a_code": per_asked(info["ce"], info["units"]), "units": info["units"], "pages": len(plan), "git": sha,
            "readings": read.in_words()}), indent=1))
        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if self.amp else [])) as prof:
            self.micro(model, read, plan, 1.0, {})
            self.opt.zero_grad(set_to_none=True)
        ev = sorted(prof.key_averages(), key=lambda e: -(getattr(e, "device_time_total", 0) or getattr(e, "cuda_time_total", 0)))
        top = [{"name": e.key, "device_us": getattr(e, "device_time_total", None) or getattr(e, "cuda_time_total", 0),
                "cpu_us": e.cpu_time_total, "calls": e.count} for e in ev[:40]]
        (d / "profile_step.json").write_text(json.dumps({"git": sha, "pages": len(plan), "top": top}, indent=1))
        (d / "profile_step.txt").write_text(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=40))
        self.opt.zero_grad(set_to_none=True)
        self.say(f"the kernels' baseline is saved: {top[0]['name'] if top else 'nothing'} takes the most time on the card")

    def train(self, model, opt) -> dict:
        a, t0 = self.a, time.time()
        saved_at = time.monotonic()                             # a resume starts its hour here: the checkpoint it came from is its own
        self.model, self.opt = model, opt
        state, ml = self.state, self.ml
        self.read = self.readings()
        self.say(f"the run reads: {self.read.in_words()}; {len(self.train_idx)} training pages, {len(self.judge_pages)} judge pages; "
                 f"{self.dead and sum(self.dead)} codes walled in all")
        if a.profile or a.smoke:
            self.baseline(model, self.read)
        micro = int(a.micro) or self.fit_micro(model, self.read)
        self.micro_n = micro
        shares = mix_shares(self.gym.cfg if self.gym else {"data": {"sources": {"local_pages": {}}}})
        feeders = {k for k, v in (self.gym.cfg if self.gym else {}).get("data", {}).get("sources", {}).items()
                   if v.get("kind") == "local_pages" and v.get("enabled", True)} or {"local_pages"}
        for name in shares:
            if name not in feeders:
                self.say(f"source '{name}' has no feeder in this build: it serves nothing. Only the cached local pages serve.")
        first = {"step": state["step"], **self.exam(model, self.read, step=state["step"])}
        first_row = dict(example_row(self.gym.cfg if self.gym else {}, self.K), **first,
                         gym_config_version=self.gym.version if self.gym else None, gym_phase_index=state["phase"],
                         asked_top_level=self.lesson_top(), card_memory_peak_mebibytes=self.peak_mib())
        self.add_cfg(first_row, self.live(step_rates(self.read, state["step"] + 1, a.lr, a.warmup, a.steps)[0]))
        self.write_row(first_row, ml)
        self.say(f"before the first step: the needle {first['sketch_codes_right_percent']} of 100 coarse codes right, "
                 f"the hole's tokens {first['hole_tokens_right_percent']}")
        t_window, t_train, pages_window, train_ce, train_units, windows = time.time(), 0.0, 0, 0.0, 0, 0
        own_n, micro_n = 0, 0                                   # this window's own lessons, against every micro-batch served
        for step in range(state["step"] + 1, int(a.steps) + 1):
            plan = lesson_plan(a.seed, step, len(self.train_idx), int(a.pages), self.read.hole_sizes)
            lrs = step_rates(self.read, step, a.lr, a.warmup, a.steps)
            live, self.last_lr = self.live(lrs[0]), lrs[0]        # the rate a step of this window ran at, for the row's line
            for g, lr_ in zip(opt.param_groups, lrs, strict=True):
                g["lr"], g["weight_decay"] = lr_, self.read.weight_decay
            t_step = time.time()
            opt.zero_grad(set_to_none=True)
            flags = own_flags(a.seed, step, self.read.own_share, -(-len(plan) // micro))
            for s, own in zip(range(0, len(plan), micro), flags, strict=True):
                info: dict = {}
                self.micro(model, self.read, plan[s:s + micro], 1.0 / int(a.pages), info, own=own)
                guard_batch(info, step)
                train_ce, train_units = train_ce + info["ce"], train_units + info["units"]
                own_n, micro_n = own_n + own, micro_n + 1
            torch.nn.utils.clip_grad_norm_(model.parameters(), self.read.clip)
            opt.step()
            state["step"], state["examples"] = step, state["examples"] + len(plan)
            pages_window += len(plan)
            t_train += time.time() - t_step
            if step % self.window_steps() != 0 and step != int(a.steps):
                continue
            row = dict(example_row(self.gym.cfg if self.gym else {}, self.K), step=step,
                       window_seconds=round(time.time() - t_window, 2), training_seconds=round(t_train, 2),
                       pages_a_second=(pages_window / t_train) if t_train > 0 else None,
                       examples_seen_count=state["examples"], train_loss_codes_nats=per_asked(train_ce, train_units),
                       train_loss_ce_codes_nats=per_asked(train_ce, train_units), gym_phase_index=state["phase"],
                       card_memory_peak_mebibytes=self.peak_mib(),
                       own_lessons_asked_percent=round(100.0 * self.read.own_share, 2),
                       own_lessons_served_percent=round(100.0 * own_n / max(1, micro_n), 2))
            served = 100.0 * pages_window / max(1, pages_window)
            for name, asked in shares.items():
                row[f"mix_{name}_asked_percent"] = asked
                row[f"mix_{name}_served_percent"] = served if name in feeders else 0.0
            if step % int(a.exam_every) == 0 or step == int(a.steps):
                row.update(self.exam(model, self.read, step=state["step"]))
            done = False
            try:
                end_of_window(self.gym, state, row, self.out, self.say, live=live)
                row["asked_top_level"] = self.lesson_top()   # the lesson the NEXT window runs on
            except Finished as e:                               # the last phase ended by its own gate: complete, not stopped
                self.say(str(e))
                done = True
                row["asked_top_level"] = self.lesson_top()
                self.add_cfg(row, live)
            finally:
                self.write_row(row, ml)
            if self.ml is not None and row.get("cfg.version") != self.cfg_version_said:   # a setting changed: its words
                self.cfg_version_said = row.get("cfg.version")
                self.refresh_tags()
            windows += 1
            if save_due(windows, a.save_every, time.monotonic() - saved_at, a.save_minutes):
                self.save(model, opt, state)
                saved_at = time.monotonic()
                self.say(f"the checkpoint is saved at step {state['step']}")
            needle = f", the needle {row['sketch_codes_right_percent']}, the hole's tokens {row['hole_tokens_right_percent']}" if "sketch_codes_right_percent" in row else ""
            self.say(f"step {step}: {row['pages_a_second'] and round(row['pages_a_second'], 4)} pages a second, loss "
                     f"{row['train_loss_codes_nats']:.3f} nats a code, phase {state['phase']}{needle}")
            t_window, t_train, pages_window, train_ce, train_units = time.time(), 0.0, 0, 0.0, 0
            own_n, micro_n = 0, 0
            self.read = self.readings()                         # the next window reads the file as it is now
            if done:
                break
        self.save(model, opt, state)
        rows = self._rows()
        if rows and rows[-1].get("sketch_codes_right_percent") is None:     # a run that ended before an exam was due
            final = dict(example_row(self.gym.cfg if self.gym else {}, self.K), step=state["step"],
                         examples_seen_count=state["examples"], gym_phase_index=state["phase"], **self.exam(model, self.read, step=state["step"]),
                         gym_config_version=self.gym.version if self.gym else None)
            final.update({f"mix_{k}_served_percent": 0.0 for k in mix_shares(self.gym.cfg if self.gym else NO_GYM)})
            self.add_cfg(final, self.live(self.last_lr))
            self.write_row(final, ml)
            self.say(f"the last reading at step {state['step']}: the needle {final['sketch_codes_right_percent']}, "
                     f"the hole's tokens {final['hole_tokens_right_percent']}")
            rows = self._rows()
        paces = [r["pages_a_second"] for r in rows if r.get("pages_a_second")]
        pace = float(np.mean(paces[-3:])) if paces else None
        return {"steps_run": state["step"], "examples_seen": state["examples"], "pages_a_second": pace,
                "days": None if pace is None else {"paper_smallest_10_240_000_pages": round(days(pace, PAPER_SMALLEST_PAGES), 2),
                                                   "500_000_pages": round(days(pace, HALF_MILLION), 2)},
                "seconds": round(time.time() - t0, 1), "first": first, "last_exam": {k: v for k, v in rows[-1].items() if k in first},
                "micro": micro, "parameters": model.n_parameters(), "compiled": a.compile, "phase": state["phase"]}


def open_mlflow(a, S: Run):
    """The ONE run of this training (docs/design/MLFLOW_ONE_TRAINING_2026-12-14.md): reopened by the id in the run
    folder, so every relaunch continues the same line; a new run only when that id is missing or cannot be believed.
    The experiment is the printer's only for a run under runs/printer; a smoke or a probe lands in chintak.smoke,
    and carries tracking only when PRINTER_TRACK_DB names its own database. Returns the guard the rows are logged
    through, or None when the trend cannot be kept: then the training goes on and says TRACKER OFF once."""
    import mlflow

    from src.tracking import git_sha
    db = os.environ.get("PRINTER_TRACK_DB")
    mlflow.set_tracking_uri(f"sqlite:///{db}" if db else f"sqlite:///{ROOT / 'runs' / 'mlflow.db'}")
    experiment = PK.experiment_for(S.out, ROOT)
    params = {"width": a.width, "layers": a.layers, "heads": a.heads, "lr": a.lr, "warmup": a.warmup, "seed": a.seed,
              "pages": a.pages, "micro": S.micro_n, "steps": a.steps, "release_sha256": S.rel.sha256, "git": git_sha(),
              "plan": "the printer trainer plan of 12 Dec, Task P8", "trend_experiment": experiment}
    trend = PK.open_trend(mlflow, experiment, f"printer.{S.run}", S.out / "mlflow_run.json", params, say=S.say,
                          resume_step=int(S.state["step"]) or None, watch_key="sketch_codes_right_percent")
    S.trend = trend                        # the lock lives as long as this process: the object must never be collected
    if trend.run_id is None:
        return None
    S.ml = PK.Guard(mlflow, S.say)
    refresh = getattr(S, "refresh_tags", None)
    if refresh is not None:
        refresh()
    return S.ml


def try_compile(model, run_one, a):
    """torch.compile, tried once at launch on a WHOLE micro-step (that is where it fails). A failure leaves it
    off, and the run says so."""
    if a.compile == "off":
        return model, "off"
    try:
        compiled = torch.compile(model)
        run_one(compiled)
        return compiled, "on"
    except Exception as e:                                       # the card's word, not a guess
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if a.compile == "on":
            raise
        return model, f"off: {type(e).__name__}: {str(e)[:160]}"


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    if a.smoke:
        apply_smoke(a)
    if int(a.steps) < 1 or int(a.pages) < 1 or int(a.micro or 0) < 0 or int(a.micro or 1) < 1:
        raise SystemExit("--steps and --pages are one or more; --micro is one or more, or 0 to let the first step say")
    if a.gym_config and not Path(a.gym_config).is_file():
        raise SystemExit(f"--gym-config: there is no file at {a.gym_config}")
    if a.gym_card:
        cfg, h = LC.load(Path(a.gym_config))
        k = release_levels(Path(a.release))                  # the codebook's count, from its own small config: no weights
        count = (lambda c: readings_problem(c, k)) if k else None
        bad = list(LC.validate(cfg) or (readings_problem(cfg, k) if k else []))   # a file already refused is not judged again through its plan
        bad += (LC.plan_problems(cfg, None, count) if not bad else []) + unread(cfg) + unread_plan(cfg)
        bad += ([] if k else ["the release's own config names no levels: the last level asked is not checked at this door"])
        bad += unwritten(cfg, example_row(cfg, k))
        try:
            words = Readings.from_config(cfg).in_words()
        except (TypeError, ValueError):                      # a word where a number belongs: the door's reasons say it
            words = "(the readings cannot be put in words: the reasons below say why)"
        print(f"{a.gym_config} (version {h})")
        for sec in ("run", "optim", "walk", "corruption", "signals"):
            print(f"  [{sec}] {cfg.get(sec, {})}")
        print(f"  codebook: {k or 'not read'} levels; {words}")
        print(f"  sources: {cfg.get('data', {}).get('sources', {})}")
        print(f"  phases: {[p.get('name') for p in cfg.get('phases', [])]}; beams: {list(cfg.get('beams', {}))}")
        print("  refused: " + ("; ".join(bad) if bad else "nothing"))
        return 1 if bad else 0
    t0 = time.time()
    S = Run(a)
    torch.manual_seed(int(a.seed))
    model = PR.Printer(S.levels, S.n_codes, [e.weight for e in S.vq.embeddings], width=int(a.width), layers=int(a.layers),
                       heads=int(a.heads), ffn=a.ffn, dropout=float(a.dropout), log_bias=S.bias).to(S.dev)
    groups = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(groups, lr=float(a.lr), betas=(0.9, 0.95), weight_decay=float(S.readings().weight_decay))
    if a.resume:
        ck = torch.load(a.resume, map_location=S.dev, weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        S.state.update(step=int(ck["step"]), examples=int(ck["examples_seen"]), **ck["phase"])
        rng = ck.get("rng") or {}                                # the random states come back: the same draws as a straight run
        if rng.get("torch") is not None:
            torch.set_rng_state(rng["torch"].cpu().to(torch.uint8))
        if rng.get("gen") is not None:
            S.gen.set_state(rng["gen"].cpu())
        if rng.get("cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state(rng["cuda"].cpu(), device=S.dev)
        PT0.gateway(f"resumed from {a.resume}: step {S.state['step']}, phase {S.state['phase']}, taught by config {ck['gym_config_hash']}", run=S.run)
    read0 = S.readings()
    run_one = lambda m: (S.micro(m, read0, lesson_plan(a.seed, 1, len(S.train_idx), min(int(a.micro) or 8, 8)), 1.0, {}), opt.zero_grad(set_to_none=True))
    S.raw, S.micro_n = model, int(a.micro) or 8
    model, S.compiled = try_compile(model, run_one, a) if not a.smoke else (model, "not tried in the smoke")
    S.say(f"starts: {model.n_parameters():,} parameters, torch.compile {S.compiled}, release {(S.rel.sha256 or 'noverify')[:12]}, "
          f"{len(S.train_idx)} training pages, {len(S.judge_pages)} judge pages, {sum(S.dead)} codes walled")
    if a.mlflow:
        S.ml = open_mlflow(a, S)
    else:
        S.ml = None
    try:
        ran = S.train(model, opt)
    except StopRun as e:
        reason = str(e) or type(e).__name__
        (S.out / "STOP_REASON.txt").write_text(reason + "\n")
        S.say(f"STOPPED at step {S.state['step']}: {reason}")
        return 1
    except KeyboardInterrupt:
        S.say("STOPPED by a signal: nothing of this run counts as a reading")
        return 1
    ran.update({"args": vars(a), "micro": S.micro_n, "gpu": PT0.gpu_state(), "smoke": "no reading" if a.smoke else "a run"})
    (S.out / "summary.json").write_text(json.dumps(PT0.plain(ran), indent=1))
    pace = "none" if ran["pages_a_second"] is None else f"{ran['pages_a_second']:.4f} pages a second"
    at_pace = "" if ran["days"] is None else (f"; at this pace the paper's smallest teaching takes "
                                              f"{ran['days']['paper_smallest_10_240_000_pages']} days and 500,000 pages "
                                              f"{ran['days']['500_000_pages']}")
    S.say(f"DONE, {ran['steps_run']} steps in {(time.time() - t0) / 60:.1f} min: {pace}{at_pace}; "
          f"the needle {ran['last_exam'].get('sketch_codes_right_percent')}")
    if S.ml is not None:                     # a run that ended by DONE is closed; a stop or a kill never closes it
        S.ml.end_run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
