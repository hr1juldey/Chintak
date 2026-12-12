"""S7: the resumable trainer of the TEXT path (the contract: docs/design/WRITER_NIGHT_RUN_2026-12-09.md).

WHAT RUNS. The frozen body (Qwen2.5-Coder-1.5B, LoRA rank 64) and a head over the frozen codebook v2.0.
A lesson comes from the feeding pipeline (feed_sources, feed_mixer, feed_lessons): a frame (the answer), a
hole in it, and what the body sees (the frame around the hole, an instruction in front for the edit forms).
Inside the hole the body reads the tokens the codebook's readout decodes from the codes of the levels before
k (the TEXT way, P1's ahead arm) and answers the codes of level k at the units that touch the hole. Levels
28 to 40 are taught; all 48 are judged. A frame shorter than a page is followed by pad tokens, so the
codebook's 1,024 positions and the frame's tokens stay one to one.

JUDGES (the first 16 pages a language of the codebook's eval set: the same 48 as P1, never served):
  T1  gain a level: the frequency-only loss (the level's entropy over P1's 576 reference pages) minus the
      model's loss of the true code, teacher forcing. Above 0 beats knowing only how often each code occurs.
  T2  hard units: codes right where the most frequent code is wrong.  T3  level 32 top-1 against its floor.
      Every page is judged in its OWN surroundings (P1's judge showed every page the first page's).
  T4  free writing: levels 28 to 40 with the body's own codes as the text of the next level; the hole is
      decoded and its tokens counted against the page, beside the same count with the teacher's codes.

--show N (debugging; off by default; plan: docs/design/SHOW_FLAG_2026-12-09.md): at a judge, N of the
free-writing pages are also written as TEXT in <out>/examples: the page around the hole, what the body
wrote on its own codes, the same page read out after levels 32, 36 and 40, the truth, and the teacher's
codes read out. It judges nothing and changes no reading. Run it from a COPY of the run folder with
--judge-only: that pass writes STOP_REASON.txt where it runs, and a reason without RL- lets the nurse start.

RED LINES RL-1 to RL-7 (contract section 3) are read by `red_lines`, a pure function. The trainer stops
cleanly on the first one: checkpoint, STOP_REASON.txt, status.json, exit code 3 (the launcher reads the
reason and does not start the run again by itself).

RESUME. One checkpoint file, <out>/ckpt/state.pt (feed_state): weights, optimizer, step, the feeder, the
feed, the mixer, the recorder, the judge history, the MLflow run id. An unreadable checkpoint stops the
run (never a fresh start). A judge page in the served set stops the run (A25).

    CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 uv run python scripts/writer_exp/writer_train.py --out runs/writer_v1
    CUDA_VISIBLE_DEVICES=""   HF_HUB_OFFLINE=1 uv run python scripts/writer_exp/writer_train.py --out runs/writer_dry --dry-run --max-lessons 600
    (debugging, from a copy of a run folder)  uv run python scripts/writer_exp/writer_train.py --out runs/writer_show --judge-only --show 3 --no-mlflow
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import signal
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import codec_v2_data as D                      # noqa: E402
from scripts.writer_exp import data as DT                   # noqa: E402
from scripts.writer_exp import feed_log as FL               # noqa: E402
from scripts.writer_exp import feed_state as FS             # noqa: E402
from scripts.writer_exp import feed_types as FT             # noqa: E402
from scripts.writer_exp import feed_sources as SRC          # noqa: E402
from scripts.writer_exp import feed_mixer as MX             # noqa: E402
from scripts.writer_exp import feed_lessons as LS           # noqa: E402
from scripts.writer_exp import p1_codes as P1               # noqa: E402
from scripts.writer_exp import show_sample as SH            # noqa: E402
from scripts.writer_exp import targets as TG                # noqa: E402
from scripts.writer_exp import why_test as WT               # noqa: E402
from scripts.writer_exp import map_test as MT
from scripts.writer_exp import memorise_test as MEM
from scripts.writer_exp import own_codes as OC
from scripts.writer_exp import kind_loss as KL
from scripts.writer_exp.t1_think import lr_at               # noqa: E402

BODY = "Qwen/Qwen2.5-Coder-1.5B"
TAUGHT = tuple(range(28, 41))        # 13 levels taught, one lesson one weight (the owner: A)
NOISE = (0.75, 0.25)                # Check 4: the authors' corruption line, a share of 0.75 at the coarsest level falling to 0.25
JUDGE_SENTINELS = (1, 7, 14, 21, 27)  # coarse levels judged beside the taught ones (not taught: only watched)
JUDGE_FIRST = (250, 500, 1000)       # optimizer steps of the first judges, then every 1000
JUDGE_EVERY = 1000
CKPT_EVERY = 250                    # a checkpoint every 250 steps (about 11 minutes): two power cuts fell tonight
LOG_EVERY = 20
HOLE_JUDGE = 256                     # P1's judge hole: the middle 256 tokens of the page
FRAME = 1024
MAX_HOURS = 14.0                     # RL-7: the one time cap (the 09:30 clock was taken out by the owner)
EXPERIMENT = "chintak.writer"
DESCRIPTION = ("The first night of the TEXT path (contract: docs/design/WRITER_NIGHT_RUN_2026-12-09.md). "
               "Frozen Qwen2.5-Coder-1.5B body with LoRA rank 64 and a head over codebook v2.0; inside a hole the "
               "body reads the tokens the levels before k decode to and answers the codes of level k. Levels 28 to 40 "
               "taught from fresh pages, synthetic edits and real commits with disturbances; all 48 levels judged on "
               "48 pages never served. Truth metrics: gain over frequency-only a level, hard units, level 32, free "
               "writing. The training loss is called what it is.")


# ---- pure parts: the judges' readings and the red lines --------------------------------------------------
def hole_span(size: int) -> DT.Span:
    """The exam's hole: `size` tokens, centred in the page. The judge's own hole is HOLE_JUDGE."""
    return DT.Span((FRAME - size) // 2, (FRAME + size) // 2)


def judge_steps(max_step: int) -> list[int]:
    """The steps at which the judges run (the contract, section 3)."""
    return [s for s in sorted(set(JUDGE_FIRST) | set(range(JUDGE_EVERY, max_step + 1, JUDGE_EVERY))) if s <= max_step]


def band_gain(ce: list, entropy: list, lo: int, hi: int) -> tuple[float, int]:
    """T1 over levels lo..hi (1-based): the mean gain a level in nats, and how many levels are above 0."""
    gains = [float(entropy[k - 1]) - float(ce[k - 1]) for k in range(lo, hi + 1)]
    return round(sum(gains) / len(gains), 3), sum(1 for g in gains if g > 0.0)


def memorise_readings(res: dict) -> list[dict]:
    """Check 2's readings in order: before the first step (pass 0), those taken on the way, the last one (with the
    final verdict and the last pass's loss)."""
    first = [{"pass": 0, **res["before"]}] if res.get("before") else []
    last = ([{"pass": res["passes"], **res["after"], "verdict": res["verdict"], "loss": (res["loss_by_pass"] or [0.0])[-1]}]
            if res.get("after") else [])
    return first + list(res.get("readings") or []) + last


def red_lines(hist: list[dict], ln: dict, temp_run: int, gb: float, stock_everywhere: bool, empty_minutes: float,
              gave_up_steps: int, hours: float, training: bool = True) -> str | None:
    """The first red line crossed, as a text starting with its name; None when the run may go on.
    `hist` is the judge history in order, each {step, loss_before, gain, above}; `ln` the last update line.
    `training` False (the switch --red-lines machine, the checks' control): RL-1 to RL-4 are not read; the data,
    the machine and the clock lines still are."""
    data = FL.data_red_line(ln, stock_everywhere)
    if data is not None:
        return data
    if empty_minutes >= 15.0:
        return "RL-5: every reservoir empty for 15 minutes"
    if temp_run >= 3:
        return "RL-6: 83 C or more three readings in a row"
    if gb >= 11.0:
        return f"RL-6: {gb:.2f} GB allocated"
    loss = ln.get("loss")
    if loss is None or not math.isfinite(float(loss)):
        return "RL-6: a loss that is not a number"
    crossed = training_red_lines(hist, gave_up_steps) if training else None
    return crossed or (f"RL-7: {MAX_HOURS:.0f} hours of wall clock" if hours >= MAX_HOURS else None)


def training_red_lines(hist: list[dict], gave_up_steps: int) -> str | None:
    """RL-1 to RL-4, the red lines on the training itself (the switch --red-lines machine leaves them unread)."""
    if hist:
        two = next((h for h in hist if h["step"] >= 2000), None)
        if two is not None and two["above"] < 4:
            return f"RL-1: at the step-2,000 judge {two['above']} of 13 taught levels above the baseline (fewer than 4)"
        if len(hist) >= 2:
            a, b = hist[-2], hist[-1]
            if a["loss_before"] - b["loss_before"] >= 0.10 and b["gain"] <= a["gain"]:
                return f"RL-2: training loss down {a['loss_before'] - b['loss_before']:.3f} and the taught band's gain not up"
        first = next((i for i, h in enumerate(hist) if h["gain"] > 0.0), None)
        if first is not None and len(hist) - first >= 4:
            tail = hist[first:]
            if all(tail[i + 1]["gain"] - tail[i]["gain"] < 0.02 for i in range(len(tail) - 1)):
                return "RL-3: three judges in a row gaining under 0.02 nats after the band first turned positive"
    if gave_up_steps >= 1000:
        return "RL-4: the brake gave up (d to 0) and did not recover within 1,000 steps"
    return None


def pad_frame(page, pad_id: int, n: int = FRAME) -> np.ndarray:
    """A frame of exactly n tokens: a frame shorter than a page is followed by pad tokens (the codebook's
    positions and the frame's tokens stay one to one). A frame over n is refused with an error."""
    page = np.asarray(page, dtype=np.int64)
    if len(page) > n:
        raise ValueError(f"a frame of {len(page)} tokens is over {n}")
    return page if len(page) == n else np.concatenate([page, np.full(n - len(page), pad_id, dtype=np.int64)])


def level_range(text: str) -> tuple:
    """Check 5: "24-27" to the tuple (24, 25, 26, 27). Anything that is not a range inside 1 to 48 is refused."""
    lo, _, hi = str(text).strip().partition("-")
    first, last = int(lo), int(hi)
    if not (1 <= first <= last <= 48):
        raise ValueError(f"teach levels {text!r} are not a range inside 1 to 48")
    return tuple(range(first, last + 1))


def lesson_fits(lesson, max_seq: int) -> bool:
    """What the body reads is the context plus the hole's tokens: at most max_seq."""
    return len(lesson.ctx) + (lesson.span[1] - lesson.span[0]) <= max_seq


def stock_ok(feed) -> bool:
    """RL-5's condition: every language still has stock somewhere (a language with nothing left is no fault)."""
    st = feed.stock()
    return all(sum(v for (lg, _), v in st.items() if lg == lang) > 0 for lang in FT.LANGS)


def reservoir_sizes(feed) -> dict:
    return {f"{lang}_{source}": len(feed.reservoirs[(lang, source)]) for lang in FT.LANGS for source in FT.SOURCES}


def gpu_reading(dev) -> tuple[int | None, float]:
    """(degrees C, GB allocated by this process)."""
    if dev.type != "cuda":
        return None, 0.0
    import subprocess

    import torch
    try:
        t = int(subprocess.check_output(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                                        text=True, timeout=10).strip().splitlines()[0])
    except Exception:  # noqa: BLE001
        t = None
    return t, torch.cuda.memory_allocated(dev) / 2 ** 30


# ---- the trainer -------------------------------------------------------------------------------------------
class Run:
    def __init__(self, a):
        self.a = a
        self.out = Path(a.out).resolve()
        (self.out / "ckpt").mkdir(parents=True, exist_ok=True)
        self.stop = False
        self.reason = "finished the planned steps"
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(BODY)
        self.markers = DT.markers_from_tokenizer(self.tok)
        pad = self.tok.convert_tokens_to_ids("<|fim_pad|>")
        if pad is None or pad < 0:
            raise SystemExit("the tokenizer has no <|fim_pad|>")
        self.pad_id = int(pad)
        pages, langs = DT.eval_pages_array(DT.load_eval_pages(a.data), 192 + 16)
        teach_idx, judge_idx = P1.split_by_language(langs, 192)
        self.judge_pages, self.ref_pages = pages[judge_idx], pages[teach_idx]
        self.judge_langs = [str(langs[i]) for i in judge_idx]       # a language a judge page (the --show file names it)
        self.never = {SRC.page_key(np.asarray(pg, dtype=np.int32)) for pg in pages}     # all 624 eval pages
        self.prev = FS.load(self.out / "ckpt" / "state.pt")
        if self.prev is not None:
            FS.assert_no_judge_page(self.prev, self.never)
        data = Path(a.write_data).resolve()
        data.mkdir(parents=True, exist_ok=True)
        if not (data / "eval_v2.npz").exists():
            shutil.copyfile(Path(a.data) / "eval_v2.npz", data / "eval_v2.npz")
        self.feed, self.fed = self.build_feed(data)
        self.mixer = MX.Mixer(seed=a.seed, levels=TAUGHT)
        self.maker = LS.LessonMaker(self.tok, self.markers)
        self.rec = FL.Recorder()
        self.hist: list[dict] = []
        if self.prev is not None:
            self.mixer.load(self.prev["mixer"])
            self.rec.load(self.prev["rec"])
            self.hist = list(self.prev["hist"])
        if str(getattr(a, "teach_levels", "") or "").strip():
            self.set_lesson_levels(level_range(a.teach_levels))     # Check 5: after the resume, so the resume does not undo it
        self.pool: list[str] = []
        self.step = int(self.prev["step"]) if self.prev else 0
        self.n = int(self.prev["n"]) if self.prev else 0
        if self.prev is not None and a.ramp_restart:
            # the owner's word after a red line: the ramp starts over from this step (the first night's brake had
            # pushed d to 0 and left it there); what the lessons were served and the judges' history are kept
            self.mixer.restart_ramp(self.step)
            print(f"RAMP RESTARTED at step {self.step}: d begins at 0 and rises again; the brake's readings are forgotten",
                  flush=True)
        self.taken = self.dropped = 0
        self.hours0 = float(self.prev["hours"]) if self.prev else 0.0
        self.t_run = time.time()            # the clock of this launch (the loop moves it to its own start)
        self.last_loss: float | None = None
        self.temp_run, self.gave_up_at, self.slow_since, self.empty_since = 0, None, None, None
        self.pause_s = 0.0                 # the trainer's own pauses since the last line (a judge, a checkpoint): not the pipe's time
        self.ln: dict = {"loss": 0.0, "repeated": 0, "recent": {"lang": {"python": 33.33, "c": 33.33, "rust": 33.34}, "n": 0}, "dry": {}, "impatient": 0, "fatal": 0, "pace": 1.0, "lessons": 0}
        self.gb = 0.0
        self.judge_set = set(judge_steps(a.steps or 10 ** 9))
        self.show = int(getattr(a, "show", 0))          # the debugging flag --show: pages a judge writes as text (0 = off)
        self.why = int(getattr(a, "why", 0))            # the debugging flag --why: broken functions written under four orders (0 = off)
        self.map = int(getattr(a, "map", 0))            # the debugging flag --map: the map, on this many of the free writing's pages (0 = off)
        self.lottery = int(getattr(a, "lottery", 0))    # the debugging flag --lottery: the free writing's walk this many times, the codes drawn (0 = off)
        self.lottery_temperature = float(getattr(a, "lottery_temperature", 1.0))
        self.lottery_top_p = float(getattr(a, "lottery_top_p", 0.95))
        self.sketch = int(getattr(a, "sketch", 0))        # the debugging flag --sketch: the sketch test and its ladder on this many of the free writing's pages (0 = off)
        self.sketch_rounds = int(getattr(a, "sketch_rounds", 0))   # with --sketch: rounds of the loop (0 = no loop)
        self.mem = int(getattr(a, "memorise", 0))       # the flag --memorise: Check 2, teach this many pages and read them (0 = off)
        self.mem_passes = int(getattr(a, "memorise_passes", MEM.PASSES))   # --memorise-passes: the passes over its pages (15 unless asked)
        self.mem_every = int(getattr(a, "memorise_every", 0))               # --memorise-every: a reading after every Rth pass (0 = none)
        self.red_lines = str(getattr(a, "red_lines", "all"))                # --red-lines machine: the checks' control (RL-1 to RL-4 unread)
        self.kinds = KL.Table()                                           # the loss of every lesson by kind: a log, nothing else
        self.own_frac = float(getattr(a, "own_frac", 0.0))                  # --own-frac: Check 7, a share of lessons on the body's OWN codes below
        OC.check_together(self.own_frac, bool(getattr(a, "noise", False)), bool(getattr(a, "one_pass", False)))
        self.own_reward_calib, self.own_reward = getattr(a, "own_reward", (False, 0.0))   # --own-reward: a weight, or calib
        self.own_weight_value = None if self.own_reward_calib else float(self.own_reward)
        self.own_base, self.n_reward, self.n_own, self.own_calibrated = 0.0, OC.START, 0, False
        self._own_parts, self._own_r = None, 0.0
        self.one_pass = bool(getattr(a, "one_pass", False))                 # --one-pass: Check 3's lesson, all 13 levels from one pass
        self.noise = bool(getattr(a, "noise", False))                       # --noise: Check 4's disturbance, single random codes by a share a level
        self.mrun = None                # the MLflow run (None: no MLflow in this process)
        self._mlf = None                # the mlflow module, when the run is open
        self.dev = None
        self.amp = False
        self.model = self.head = self.rel = self.opt = self.levels = self.ent = self.top = self.bank_judge = None
        self.trainables: list = []

    def rng_of(self, n: int) -> random.Random:
        """The static parts of lesson number n (level, hole, the draws, the lesson's own randomness) are a
        pure function of (seed, n)."""
        return random.Random((self.a.seed + 1) * 1_000_003 + n)

    def build_feed(self, data: Path):
        fake = os.environ.get("CODEC_V2_FAKE_HUB")
        cat = D.catalog(fake_root=Path(fake) if fake else None)
        prev = self.prev
        road = D.Road(cat, self.a.seed, prev["feeder"]["road"] if prev else None)
        fed = D.Feeder(road, D.Fetcher(cat["rev"], fake), self.tok, FRAME, data / "transit", data / "dedup",
                       data / "reserve_ledger.jsonl", D.EvalSet(data), lookahead=4, low=2, net_dead_s=900,
                       sep_id=D.SEP_ID, poll_s=0.2)
        if prev is not None:
            fed.resume(prev["feeder"])
        fed.start()
        buffer = None if fake else Path.home() / ".cache" / "huggingface" / "hub"
        store = SRC.Store(data / "transit_edits", fake_root=Path(fake) if fake else None, buffer=buffer)
        feed = SRC.Feed(fed, store, seed=self.a.seed, net_dead_s=900.0, poll_s=0.2)
        feed.never = set(self.never)
        if prev is not None:
            feed.load(prev["feed"])
        feed.start()
        return feed, fed

    # -- the model -------------------------------------------------------------------------------------
    def build_model(self) -> None:
        import torch
        from src.lora import inject_lora, lora_state_dict, load_adapter
        from scripts.writer_exp import body as B
        from scripts.writer_exp import release as R
        a = self.a
        self.dev = torch.device(a.device)
        self.amp = self.dev.type == "cuda"
        self.rel = R.load_release(a.release, verify_sha=True, device=self.dev)
        self.levels = [int(x) for x in self.rel.levels]
        n_codes = int(self.rel.config["model"]["codes"])
        self.n_codes = n_codes
        body = B.Body.load(BODY, device=self.dev, dtype=torch.bfloat16)
        self.model = body.m
        self.model.config.use_cache = False
        self.model.train()                 # training mode switches gradient checkpointing on (the smoke run of S8: 11.3 GB and out of memory without it)
        self.loras = inject_lora(self.model, a.r, a.alpha, 0.05)
        self.raw_fill = self.fill_raw              # the map's bar: the raw body alone on the judge's holes
        self.model.to(self.dev)
        self.model.base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.head = P1.CodeHead(self.model.base_model.get_input_embeddings().embedding_dim, n_codes, len(self.levels)).to(self.dev)
        bank = P1.encode_bank(self.rel, np.concatenate([self.ref_pages, self.judge_pages]), self.dev, self.amp)
        ref_bank, self.bank_judge = bank[:len(self.ref_pages)], bank[len(self.ref_pages):]
        self.ent = P1.level_entropy(ref_bank, self.levels, n_codes)
        self.top = P1.majority_codes(ref_bank, self.levels, n_codes)
        span = DT.Span((FRAME - HOLE_JUDGE) // 2, (FRAME + HOLE_JUDGE) // 2)
        self.floor = P1.floor_level({}, TG.split_codes(self.bank_judge, self.levels),
                                    [P1.unit_rows(L, FRAME, span) for L in self.levels], self.top)
        if self.prev is not None:
            load_adapter(self.model, self.prev["lora"])
            self.head.load_state_dict(self.prev["head"])
        else:
            P1.init_head_bias(self.head, ref_bank, self.levels)
        lora_params = [q for m in self.loras for q in m.parameters() if q.requires_grad]
        if not lora_params:
            raise SystemExit("no adapters were injected: nothing to teach")
        self.opt = torch.optim.AdamW([{"params": lora_params, "lr": a.lr}, {"params": list(self.head.parameters()), "lr": a.new_lr}],
                                     weight_decay=0.0, betas=(0.9, 0.95))
        self.trainables = lora_params + list(self.head.parameters())
        if self.prev is not None:
            self.opt.load_state_dict(self.prev["opt"])
        if not (self.out / "baseline.json").exists():
            (self.out / "baseline.json").write_text(json.dumps(
                {"level_entropy": [round(float(x), 4) for x in self.ent], "floor_pct": self.floor,
                 "judge_pages": len(self.judge_pages), "ref_pages": len(self.ref_pages), "taught": list(TAUGHT),
                 "lora_params": sum(q.numel() for q in lora_params), "head_params": sum(q.numel() for q in self.head.parameters())}, indent=1))

    @property
    def judged(self) -> list:
        """The levels the judge scores with the teacher's codes in front: the sentinels, the taught band, and (Check 5)
        the levels a lesson may teach."""
        return sorted(set(JUDGE_SENTINELS) | set(TAUGHT) | set(getattr(self, "lesson_levels", TAUGHT)))

    def set_lesson_levels(self, levels: tuple) -> None:
        """Check 5: the levels a lesson may teach. The mixer's bag is rebuilt from them, so from the next lesson every
        level comes once in every len(levels) lessons."""
        self.lesson_levels = tuple(levels)
        self.mixer.levels = tuple(levels)
        self.mixer.level_bag, self.mixer.level_pos = list(levels), 0

    def teach_one(self, lesson, k: int, swaps: tuple):
        """The loss of one lesson: the teacher codes of the frame, D1 swaps on the given levels, the readout's
        tokens inside the hole, the head at the units of level k that touch the hole."""
        import torch
        from scripts.writer_exp.body import autocast_ctx
        dev, amp = self.dev, self.amp
        frame = torch.as_tensor(pad_frame(lesson.page, self.pad_id)[None], device=dev)
        with autocast_ctx(dev, amp), torch.no_grad():
            idx, _ = TG.teacher_codes(self.rel.model, frame)
        given = [c.clone() for c in TG.split_codes(idx, self.levels)]
        if getattr(self, "noise", False):               # Check 4: single random codes by a share a level, never whole levels
            given = self.noise_codes(given, k)
        else:
            for lv in swaps:
                given[lv - 1] = torch.randint(0, self.n_codes, given[lv - 1].shape, device=dev)
        span = DT.Span(*lesson.span)
        with autocast_ctx(dev, amp), torch.no_grad():
            z = P1.cum_latent(self.rel.model.vq, given, k - 1)
            hole = TG.readout_tokens(self.rel.model, z[:, span.a:span.b])
        units, places = P1.unit_rows(self.levels[k - 1], FRAME, span)
        ctx = torch.as_tensor(np.asarray(lesson.ctx, dtype=np.int64)[None], device=dev)
        own = k > OC.FIRST and OC.is_own(self)
        if own:                                        # Check 7: levels 28 to k - 1 are the body's own codes, read over one another
            given = OC.write_own(self, given, k, ctx, span)
            self.n_own = int(getattr(self, "n_own", 0)) + 1
            with autocast_ctx(dev, amp), torch.no_grad():
                z = P1.cum_latent(self.rel.model.vq, given, k - 1)
                hole = TG.readout_tokens(self.rel.model, z[:, span.a:span.b])
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            scores = P1.code_logits(self.model, self.head, None, "text", ctx, hole, torch.as_tensor(places, device=dev), k - 1)
        loss = P1.lesson_loss(scores, given[k - 1][:, torch.as_tensor(units, device=dev)])
        self._own_parts = None
        if own and self.own_weight() > 0.0:            # the reward on how the whole page reads (the owner, 11 December)
            term = self.own_reward_term(scores, given, k, units, ctx, span, lesson.page)
            self._own_parts = (loss, term)
            loss = loss + self.own_weight() * term
        return loss

    @staticmethod
    def noise_share(level: int, n: int) -> float:
        """Check 4: the share of a level's codes that a lesson replaces. A straight line from NOISE[0] at the coarsest
        level to NOISE[1] at the finest (the authors: linear 0.75 to 0.25, mean 0.5)."""
        return NOISE[0] + (NOISE[1] - NOISE[0]) * (level - 1) / (n - 1)

    def noise_codes(self, given: list, k: int) -> list:
        """Check 4, the authors' conditioning corruption: every GIVEN code below level k is replaced, each on its own,
        by a random code with the share its level gets. Whole levels are never swapped. The list it is given is not
        written into. Labels (level k and up) stay clean."""
        import torch

        out = list(given)
        for lv in range(1, k):
            dev = out[lv - 1].device
            share = self.noise_share(lv, len(out))
            out[lv - 1] = torch.where(torch.rand(out[lv - 1].shape, device=dev) < share,
                                      torch.randint(0, self.n_codes, out[lv - 1].shape, device=dev), out[lv - 1])
        return out

    def teach_all(self, lesson, swaps: tuple):
        """Check 3's lesson, the one pass: the body reads the hole ONCE, as the levels below the taught band decode it
        (what the first taught level's lesson reads), and the head answers the codes of all 13 taught levels from that
        one pass. The labels are the teacher's codes, clean. The loss is the mean of the 13 level losses."""
        import torch

        from scripts.writer_exp.body import autocast_ctx
        dev, amp = self.dev, self.amp
        frame = torch.as_tensor(pad_frame(lesson.page, self.pad_id)[None], device=dev)
        with autocast_ctx(dev, amp), torch.no_grad():
            idx, _ = TG.teacher_codes(self.rel.model, frame)
        given = [c.clone() for c in TG.split_codes(idx, self.levels)]
        ctx = torch.as_tensor(np.asarray(lesson.ctx, dtype=np.int64)[None], device=dev)
        for lv in swaps:
            if lv < TAUGHT[0]:                             # only a level this pass reads can be disturbed: the labels stay clean
                given[lv - 1] = torch.randint(0, self.n_codes, given[lv - 1].shape, device=dev)
        span = DT.Span(*lesson.span)
        with autocast_ctx(dev, amp), torch.no_grad():
            z = P1.cum_latent(self.rel.model.vq, given, TAUGHT[0] - 1)
            hole = TG.readout_tokens(self.rel.model, z[:, span.a:span.b])
        losses = []
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            state = P1.body_state(self.model, None, "text", ctx, hole)
            for k in TAUGHT:
                units, places = P1.unit_rows(self.levels[k - 1], FRAME, span)
                scores = self.head(state[:, ctx.shape[1] + torch.as_tensor(places, device=dev)], k - 1)
                losses.append(P1.lesson_loss(scores, given[k - 1][:, torch.as_tensor(units, device=dev)]))
        return torch.stack(losses).mean()

    def teach(self, lesson, level: int, swaps: tuple):
        """One lesson's loss: Check 3's one pass when the switch asks for it, the night run's one level otherwise."""
        return self.teach_all(lesson, swaps) if self.one_pass else self.teach_one(lesson, level, swaps)

    def own_weight(self) -> float:
        """Check 7: the reward's weight. The number asked for, or under calib the ratio of the two gradient norms
        measured at step 0. Before that reading it is 0: nothing is rewarded before its weight is measured."""
        if not getattr(self, "own_reward_calib", False):
            return float(getattr(self, "own_reward", 0.0))
        w = getattr(self, "own_weight_value", None)
        return 0.0 if w is None else float(w)

    def own_reward_term(self, scores, given, k, units, ctx, span, page):
        """Check 7's reward: the body's codes at level k sampled from the lesson's own scores; the page finished
        greedily from k + 1 to 40; the hole's tokens right against the page's own tokens; the baseline moved once."""
        import torch

        logp = torch.log_softmax(scores.float(), -1)
        sample = torch.multinomial(logp[0].detach().exp(), 1)[:, 0]
        self._own_sample = sample.clone()              # kept, for the record and the tests
        u = torch.as_tensor(units, device=self.dev)
        out = [c.clone() for c in given]
        out[k - 1] = out[k - 1].clone()
        out[k - 1][:, u] = sample
        out = OC.finish(self, out, k, ctx, span)
        self._own_r = OC.tokens_right(self, out, page, span)
        term = OC.reward(logp, sample[None], self._own_r, getattr(self, "own_base", 0.0))
        self.own_base = OC.new_base(getattr(self, "own_base", 0.0), int(getattr(self, "n_reward", 0)), self._own_r)
        self.n_reward = int(getattr(self, "n_reward", 0)) + 1
        return term

    def own_calibrate(self) -> dict:
        """Step 0, before any update: the judge's pages as OWN lessons at three levels. Lesson by lesson, the norm of
        the teacher term's gradient and of the reward term's, over the trained parameters. The medians are written;
        under calib their ratio is the run's weight. The baseline starts at the mean reading."""
        import itertools
        from types import SimpleNamespace

        import torch

        frac, asked = self.own_frac, getattr(self, "own_weight_value", None)
        n_r, n_own = int(getattr(self, "n_reward", 0)), int(getattr(self, "n_own", 0))
        ctxs, span, gt, gr, rs = self.judge_contexts(), self.judge_span, [], [], []
        self.own_frac, self.own_weight_value, self.own_base = 1.0, 1.0, -10.0
        try:
            for i, k in itertools.product(range(len(self.judge_pages)), OC.CALIB):
                self.teach_one(SimpleNamespace(page=self.judge_pages[i], span=(span.a, span.b), ctx=ctxs[i]), k, ())
                teacher, term = self._own_parts
                a = torch.autograd.grad(teacher, self.trainables, retain_graph=True, allow_unused=True)
                b = torch.autograd.grad(term, self.trainables, allow_unused=True)
                gt.append(float(torch.sqrt(sum((g.float() ** 2).sum() for g in a if g is not None))))
                gr.append(float(torch.sqrt(sum((g.float() ** 2).sum() for g in b if g is not None))))
                rs.append(self._own_r)
        finally:
            self.own_frac, self.own_weight_value, self.n_reward, self.n_own = frac, asked, n_r, n_own
        g_t, g_r, r_mean = OC.median(gt), OC.median(gr), float(np.mean(rs))
        if getattr(self, "own_reward_calib", False):
            self.own_weight_value = g_t / g_r if g_r > 0 else 1.0
        self.own_base, self.own_calibrated = r_mean, True
        return {"lessons": len(gt), "g_teacher": round(g_t, 6), "g_reward": round(g_r, 6),
                "R_mean": round(r_mean, 2), "weight": round(self.own_weight(), 6)}

    def own_readings(self, free: dict) -> dict:
        """Check 7 at a judge: the counts; the trust of the lesson's road against the judge's own walk; the ceiling
        row (the body's level 28 with the teacher's codes from 29 to 40); at the first judge, the calibration.
        It judges nothing."""
        import torch

        span = self.judge_span
        out = {"share": round(float(getattr(self, "own_frac", 0.0)), 4), "lessons_own": int(getattr(self, "n_own", 0)),
               "lessons": int(self.n), "weight": round(self.own_weight(), 6),
               "base": round(float(getattr(self, "own_base", 0.0)), 2)}
        keep = OC.Keeper()
        self.free_write(keep)                                   # the judge's own walk, its codes kept
        ctxs = self.judge_contexts()[::2]
        cl = [c[::2] for c in TG.split_codes(self.bank_judge, self.levels)]
        us = [torch.as_tensor(P1.unit_rows(self.levels[lv - 1], FRAME, span)[0], device=self.dev) for lv in range(OC.FIRST, OC.LAST + 1)]
        # B (the owner, 11 Dec): what the trust is made of. The walk reads four pages at a time, the lesson's road
        # one page at a time; the calls are the same. Three comparisons: the walk against the single road; the walk
        # against the same road read on the walk's own batch shape; the single road against itself, read again.
        same = [[0, 0] for _ in us]
        for i in range(0, len(ctxs), 4):                         # the walk's batch shape; one loop, nothing nested in it
            sl = slice(i, i + 4)
            ctx = torch.as_tensor(ctxs[sl], device=self.dev)
            batch = OC.write_own(self, [c[sl].clone() for c in cl], OC.LAST + 1, ctx, span)
            sl_w, wc = keep.codes_of_batch(i)                   # the walk's own rows of these pages, whatever its batch shape
            same = OC.plus(same, OC.agree_levels(batch, [c[i - sl_w.start:sl.stop - sl_w.start] for c in wc], us))
        split, again = [[0, 0] for _ in us], [[0, 0] for _ in us]
        ceil: list = []
        singles: list = []                                       # the single road's reading of each page
        for i in range(len(ctxs)):                               # one loop; nothing nested in it
            given = [c[i:i + 1].clone() for c in cl]
            ctx = torch.as_tensor(ctxs[i:i + 1], device=self.dev)
            walk = keep.codes_of(i)
            mine = OC.write_own(self, given, OC.LAST + 1, ctx, span)
            twice = OC.write_own(self, given, OC.LAST + 1, ctx, span)
            rows = OC.agree_levels(mine, walk, us)
            split = OC.plus(split, rows)
            again = OC.plus(again, OC.agree_levels(mine, twice, us))
            given[OC.FIRST - 1][:, us[0]] = walk[OC.FIRST - 1][:, us[0]]      # the ceiling row: its own 28, the teacher's above
            want = torch.as_tensor(np.asarray(self.judge_pages[2 * i][span.a:span.b], dtype=np.int64), device=self.dev)
            singles.extend(self.read_pct(mine, OC.LAST, want, span))
            ceil.extend(self.read_pct(given, OC.LAST, want, span))
        out["roads"] = {"levels": list(range(OC.FIRST, OC.LAST + 1)), "walk_against_single": split,
                        "walk_against_same_batch": same, "single_again": again,
                        "single_free_by_page": [round(float(x), 2) for x in singles],
                        "pct": {"walk_against_single": OC.pct(split), "walk_against_same_batch": OC.pct(same),
                                "single_again": OC.pct(again), "single_free": round(float(np.mean(singles)), 2)}}
        out["trust_pct"] = OC.pct(split)
        out["trusted"] = OC.trusted(out["trust_pct"])
        out["ceiling"] = round(float(np.mean(ceil)), 2)
        if not getattr(self, "own_calibrated", False) and (getattr(self, "own_reward_calib", False)
                                                           or float(getattr(self, "own_reward", 0.0)) > 0.0):
            out["calibration"] = self.own_calibrate()
            out["weight"], out["base"] = round(self.own_weight(), 6), round(float(self.own_base), 2)   # as measured
        print(f"the flag --own-frac: {out['share']}; OWN lessons {out['lessons_own']} of {out['lessons']}; the lesson's road against "
              f"the judge's own walk: {out['trust_pct']} of 100 units equal ({'trusted' if out['trusted'] else 'NOT TRUSTED'}); "
              f"the ceiling, its own level 28 with the teacher's codes from 29 to 40, reads {out['ceiling']}; "
              f"weight {out['weight']}, baseline {out['base']}; the roads: the walk against the single road "
              f"{out['roads']['pct']['walk_against_single']}, the walk against its own batch shape "
              f"{out['roads']['pct']['walk_against_same_batch']}, the single road read again "
              f"{out['roads']['pct']['single_again']}, the single road's reading {out['roads']['pct']['single_free']}"
              + (f"; calibration: {out['calibration']}" if "calibration" in out else ""), flush=True)
        return out

    @property
    def judge_span(self) -> DT.Span:
        return hole_span(getattr(self.a, "hole_size", 0) or HOLE_JUDGE)      # --hole-size, 0 = the judge's own

    def judge_contexts(self) -> np.ndarray:
        return np.stack([DT.build_context(pg, "span", self.markers, span=self.judge_span)[0] for pg in self.judge_pages]).astype(np.int64)

    def judge(self) -> dict:
        """T1 to T3 on the judge pages, teacher forcing, every page in its own surroundings. The taught levels
        and five sentinels of the coarse range are judged (1, 7, 14, 21, 27): the card run of S8 measured a
        forward of eight pages at 1.2 s, so all 48 levels cost ten minutes a judge; eighteen cost under four."""
        import torch
        t0 = time.time()
        self.model.eval()
        span, dev, amp = self.judge_span, self.dev, self.amp
        ctxs = self.judge_contexts()
        cl = TG.split_codes(self.bank_judge, self.levels)
        n = len(self.levels)
        hits, units, loss, hard, hard_n = ([None] * n for _ in range(5))
        for k in self.judged:
            j = k - 1
            z = P1.cum_latent(self.rel.model.vq, cl, j)
            u, places = P1.unit_rows(self.levels[j], FRAME, span)
            rows = torch.as_tensor(places, device=dev)
            hit = un = ls = hh = hn = 0
            for s in range(0, len(self.judge_pages), 8):
                with torch.no_grad():
                    hole = P1.hole_input(self.rel, "text", z[s:s + 8], span, dev, amp)
                    ctx = torch.as_tensor(ctxs[s:s + 8], device=dev)
                    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                        scores = P1.code_logits(self.model, self.head, None, "text", ctx, hole, rows, j)
                    tgt = cl[j][s:s + 8][:, torch.as_tensor(u, device=dev)]
                    pred = scores.argmax(-1)
                    hit += int((pred == tgt).sum())
                    un += int(tgt.numel())
                    ls += float(P1.true_code_ce(scores, tgt).sum())
                    h1, h2 = P1.nonmajor_hits(pred, tgt, int(self.top[j]))
                    hh += int(h1)
                    hn += int(h2)
            hits[j], units[j], loss[j], hard[j], hard_n[j] = hit, un, ls, hh, hn
        self.model.train()
        t_levels = time.time() - t0
        ce = [float(l / max(1.0, u)) if l is not None else None for l, u in zip(loss, units)]
        gain, above = band_gain(ce, self.ent.tolist(), TAUGHT[0], TAUGHT[-1])
        show = SH.Show(self.show, self.judge_span, self.pad_id, TAUGHT) if self.show else None
        free = self.free_write(show)
        recent = self.mixer.recent_loss()            # the mean of the last 200 steps: one line's loss moves with its levels
        res = {"step": self.step, "loss_before": recent if recent is not None else self.last_loss, "gain": gain, "above": above,
                "level_ce": [round(x, 3) if x is not None else None for x in ce],
                "level_gain": [round(float(e) - c, 3) if c is not None else None for e, c in zip(self.ent, ce)],
                "level_pct": [round(100.0 * h / max(1.0, u), 2) if h is not None else None for h, u in zip(hits, units)],
                "hard_pct": [round(100.0 * h / max(1.0, c), 3) if h is not None else None for h, c in zip(hard, hard_n)],
                "hard_units": [int(c) if c is not None else None for c in hard_n],
                "level32_pct": round(100.0 * hits[31] / max(1.0, units[31]), 2), "floor32": self.floor[31],
                "free": free, "pages": len(self.judge_pages), "levels_judged": self.judged,
                "seconds": {"levels": round(t_levels, 1), "all": round(time.time() - t0, 1)}}
        if show is not None:
            res["show"] = self.show_file(show)       # the flag --show: the text file it wrote (it judges nothing)
        if self.why:
            res["why"] = self.why_test()             # the flag --why: does the instruction move the writing? (it judges nothing)
        if self.map:
            res["map"] = self.map_pass(res)          # the flag --map: where the writing dies (it judges nothing)
        if self.lottery:
            res["lottery"] = self.lottery_pass()     # the flag --lottery: the walk drawn N times, three keeps (it judges nothing)
        if int(getattr(self, "sketch", 0)):
            res["sketch"] = self.sketch_pass(free)   # the flag --sketch: the sketch test, its ladder and the loop (it judges nothing)
        if getattr(self, "own_frac", 0.0) > 0.0:
            res["own"] = self.own_readings(free)     # the flag --own-frac: Check 7's trust, ceiling row and counts (it judges nothing)
        return res

    def free_write(self, show: SH.Show | None = None) -> dict:
        """T4: levels 28 to 40 with the body's OWN codes as the text of the next level; the hole decoded. Every
        second judge page (eight a language), so the judge stays under five minutes. `show` (the flag --show)
        only looks: it chooses its pages here and keeps what this walk already made; no reading changes."""
        import torch

        from scripts.writer_exp.body import autocast_ctx
        t0 = time.time()
        self.model.eval()
        span, dev, amp = self.judge_span, self.dev, self.amp
        pick = slice(None, None, 2)
        ctxs = self.judge_contexts()[pick]
        pages = self.judge_pages[pick]
        if show is not None:
            show.choose(pages, [self.judge_langs[i] for i in range(len(self.judge_pages))[pick]])
        truth = [torch.as_tensor(np.asarray(pg[span.a:span.b], dtype=np.int64), device=dev) for pg in pages]
        own_right, teach_right, codes_right = [], [], 0
        per_level = {k: [0, 0] for k in TAUGHT}       # the body's own codes equal to the teacher's: [right, units], a level
        cl = [c[pick] for c in TG.split_codes(self.bank_judge, self.levels)]
        for i in range(0, len(pages), 4):
            sl = slice(i, i + 4)
            codes = [c[sl].clone() for c in cl]
            ctx = torch.as_tensor(ctxs[sl], device=dev)
            want = torch.stack(truth[sl])
            for k in range(TAUGHT[0], TAUGHT[-1] + 1):
                with torch.no_grad():
                    z = P1.cum_latent(self.rel.model.vq, codes, k - 1)
                    hole = P1.hole_input(self.rel, "text", z, span, dev, amp)
                    u, places = P1.unit_rows(self.levels[k - 1], FRAME, span)
                    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                        scores = P1.code_logits(self.model, self.head, None, "text", ctx, hole, torch.as_tensor(places, device=dev), k - 1)
                    own = scores.argmax(-1)
                    codes[k - 1][:, torch.as_tensor(u, device=dev)] = own
                    hits = int((own == cl[k - 1][sl][:, torch.as_tensor(u, device=dev)]).sum())
                    codes_right += hits
                    per_level[k][0] += hits
                    per_level[k][1] += int(own.numel())
            with torch.no_grad(), autocast_ctx(dev, amp):
                own_t = TG.readout_tokens(self.rel.model, P1.cum_latent(self.rel.model.vq, codes, TAUGHT[-1])[:, span.a:span.b])
                teach_t = TG.readout_tokens(self.rel.model, P1.cum_latent(self.rel.model.vq, [c[sl] for c in cl], TAUGHT[-1])[:, span.a:span.b])
            own_right.append(float((own_t == want).float().mean()))
            teach_right.append(float((teach_t == want).float().mean()))
            if show is not None:
                show.keep(sl, pages[sl], own_t, teach_t, codes)
        self.model.train()
        return {"own_tokens_right": round(100.0 * float(np.mean(own_right)), 2),
                "teacher_tokens_right": round(100.0 * float(np.mean(teach_right)), 2), "levels": list(TAUGHT),
                "pages": len(pages),
                "codes_right_pct": round(100.0 * codes_right / max(1, sum(int(cl[k - 1].numel()) for k in TAUGHT)), 3),
                "level_codes_right_pct": [round(100.0 * per_level[k][0] / max(1, per_level[k][1]), 2) for k in TAUGHT],
                "seconds": round(time.time() - t0, 1)}

    def score_level(self, given, k, ctx, span):
        """One reading of the body at level k with `given` codes below it: its codes, the probability it gave each, and
        the hole's units. The same calls as `free_write`, one level. No gradient is kept."""
        import torch

        with torch.no_grad():
            z = P1.cum_latent(self.rel.model.vq, given, k - 1)
            hole = P1.hole_input(self.rel, "text", z, span, self.dev, self.amp)
            u, places = P1.unit_rows(self.levels[k - 1], FRAME, span)
            with torch.autocast(self.dev.type, dtype=torch.bfloat16, enabled=self.amp):
                scores = P1.code_logits(self.model, self.head, None, "text", ctx, hole, torch.as_tensor(places, device=self.dev), k - 1)
            conf, own = torch.softmax(scores.float(), -1).max(-1)
        return own, conf, torch.as_tensor(u, device=self.dev)

    def read_pct(self, codes, k, want, span):
        """The hole's tokens right, in percent, a page at a time, reading `codes` through level k."""
        import torch

        from scripts.writer_exp.body import autocast_ctx

        with torch.no_grad(), autocast_ctx(self.dev, self.amp):
            t = TG.readout_tokens(self.rel.model, P1.cum_latent(self.rel.model.vq, codes, k)[:, span.a:span.b])
        return [100.0 * float(x) for x in (t == want).float().mean(-1)]

    def map_teacher(self, sl, ctx_all, cl_all, keep, span):
        """The teacher's codes below, on one batch of judge pages: what the body writes over a clean page."""
        import torch

        ctx = torch.as_tensor(ctx_all[sl], device=self.dev)
        for k in TAUGHT:
            own, conf, u = self.score_level([c[sl] for c in cl_all], k, ctx, span)
            tgt = cl_all[k - 1][sl][:, u]
            keep["acc"]["teacher"][k].append(MT.hits(own, tgt, conf, int(self.top[k - 1])))
            hard = tgt != int(self.top[k - 1])
            keep["conf"]["teacher"][k][0] += conf[hard].tolist()
            keep["conf"]["teacher"][k][1] += (own == tgt)[hard].tolist()

    def map_random(self, given, k, ctx, gen, keep, span):
        """Random codes below level k, a code at a time, at the three shares; the teacher's codes at and above it."""
        for rate in MT.RATES:
            own, conf, u = self.score_level(MT.corrupt(given, k - 1, rate, gen, self.n_codes), k, ctx, span)
            keep["acc"][f"rand_{rate}"][k].append(MT.hits(own, given[k - 1][:, u], conf, int(self.top[k - 1])))

    def map_cascade(self, given, j, ctx, want, keep, span):
        """The body's own codes from level j upward and the teacher's below, read out after the last level. From the
        first level on it IS today's writing: its codes, its confidence, the first level it leaves the teacher's and
        the reading after each level are kept."""
        first, codes = [None] * given[0].shape[0], [c.clone() for c in given]
        for k in range(j, TAUGHT[-1] + 1):
            own, conf, u = self.score_level(codes, k, ctx, span)
            tgt, top = given[k - 1][:, u], int(self.top[k - 1])
            codes[k - 1][:, u] = own
            if j != TAUGHT[0]:
                continue
            hard = tgt != top
            keep["acc"]["own"][k].append(MT.hits(own, tgt, conf, top))
            keep["conf"]["own"][k][0] += conf[hard].tolist()
            keep["conf"]["own"][k][1] += (own == tgt)[hard].tolist()
            first = [f if f is not None else (k if w else None) for f, w in zip(first, (own != tgt).any(-1).tolist())]
            keep["read"]["own"][k] += self.read_pct(codes, k, want, span)
        keep["from"][j] += self.read_pct(codes, TAUGHT[-1], want, span)
        if j == TAUGHT[0]:
            for f in first:
                keep["first"][f if f is not None else "never"] = keep["first"].get(f if f is not None else "never", 0) + 1

    def map_batch(self, sl, ctxs, pages, langs, idx, cl, want, gen, keep, span):
        """One batch of the map, on the pages the free writing reads (`idx`: their numbers among the judge's pages): the
        teacher's reading after each level, random codes below, the body's own codes from every level upward, and the
        raw body on the same holes."""
        import torch

        ctx, given = torch.as_tensor(ctxs[sl], device=self.dev), [c[sl] for c in cl]
        for k in TAUGHT:
            keep["read"]["teacher"][k] += self.read_pct(given, k, want, span)
            self.map_random(given, k, ctx, gen, keep, span)
        for j in TAUGHT:
            self.map_cascade(given, j, ctx, want, keep, span)
        filled = MT.bar(self.raw_fill, ctxs[sl], pages[sl], (span.a, span.b), langs[sl])["pages"]
        keep["raw"] += [dict(r, judge_page=idx[sl.start + r["page"]]) for r in filled]

    def map_pass(self, res: dict) -> dict:
        """Check 1, the map (the flag --map N): N of the pages the free writing reads. Read-only: it trains nothing and
        moves no reading. A level (28 to 40), in percent of the hard units right (the true code is not the level's most
        common one): the teacher's codes below; random codes below at three shares; the body's own codes below. Beside
        them the first level its own code leaves the teacher's, its confidence against its correctness, the hole's
        tokens right when its own codes start at a level, and the raw body alone on the same holes. The teacher's codes
        are read on EVERY judge page beside the judge's own row: more than one point apart, or its own walk more than
        half a point from the free writing, and the map is VOID. The rules were written before any number was seen
        (map_test.py; docs/design/WRITER_RECIPE_PLAN_2026-12-09.md, 10.4)."""
        import torch

        t0 = time.time()
        span, taugh, pick = self.judge_span, list(TAUGHT), slice(None, None, 2)
        ctx_all, cl_all = self.judge_contexts(), TG.split_codes(self.bank_judge, self.levels)
        ctxs, pages = ctx_all[pick][:self.map], self.judge_pages[pick][:self.map]
        idx = [i for i in range(len(self.judge_pages))[pick]][:self.map]      # the judge pages read, by their own numbers
        langs = [self.judge_langs[i] for i in idx]
        truth = [torch.as_tensor(np.asarray(pg[span.a:span.b], dtype=np.int64), device=self.dev) for pg in pages]
        cl = [c[pick][:self.map] for c in cl_all]
        gen = torch.Generator(device=self.dev).manual_seed(MT.SEED)
        keep = {"acc": {n: {k: [] for k in taugh} for n in MT.NAMES},
                "conf": {n: {k: [[], []] for k in taugh} for n in ("teacher", "own")},
                "read": {n: {k: [] for k in taugh} for n in ("teacher", "own")}, "from": {k: [] for k in taugh},
                "first": {}, "raw": []}
        self.model.eval()
        try:
            for i in range(0, len(ctxs), 4):
                self.map_batch(slice(i, i + 4), ctxs, pages, langs, idx, cl, torch.stack(truth[i:i + 4]), gen, keep, span)
            for i in range(0, len(ctx_all), 8):
                self.map_teacher(slice(i, i + 8), ctx_all, cl_all, keep, span)
        finally:
            self.model.train()

        def mean(xs):
            return round(float(np.mean(xs)), 2) if len(xs) else 0.0

        merged = {}
        for n, per in keep["acc"].items():
            merged[n] = {k: MT.merge(v) for k, v in per.items()}
        gaps = {}
        for n, per in keep["conf"].items():
            gaps[n] = {k: MT.gap(MT.table(*per[k])) for k in taugh}
        rows = {}
        for k in taugh:
            rows[k] = {n: MT.pct(merged[n][k]["hard_right"], merged[n][k]["hard_units"]) for n in MT.NAMES}
            rows[k].update(gap_teacher=gaps["teacher"][k], gap_own=gaps["own"][k], first_wrong=keep["first"].get(k, 0),
                           teacher_read=mean(keep["read"]["teacher"][k]), own_run=mean(keep["read"]["own"][k]),
                           own_from=mean(keep["from"][k]), alone=0.0)
        teacher = {k: rows[k]["teacher"] for k in taugh}
        v = MT.verdicts(teacher, {k: rows[k]["rand_1.0"] for k in taugh}, {k: rows[k]["own"] for k in taugh},
                        {k: rows[k]["teacher_read"] for k in taugh}, {k: rows[k]["own_run"] for k in taugh},
                        {k: rows[k]["own_from"] for k in taugh}, mean(keep["read"]["teacher"][TAUGHT[-1]]), gaps["own"], taugh)
        for k in taugh:
            rows[k]["alone"] = v["alone"][k]
        raw = keep["raw"]
        names = sorted({p["lang"] for p in raw})
        bar = {"raw": mean([p["raw"] for p in raw]), "codes": rows[TAUGHT[0]]["own_from"], "pages": len(raw),
               "langs": {n: mean([p["raw"] for p in raw if p["lang"] == n]) for n in names}, "per_page": raw}
        judged = res.get("hard_pct") or []
        diff = {k: round(abs(teacher[k] - judged[k - 1]), 2) for k in taugh if k - 1 < len(judged) and judged[k - 1] is not None}
        free = res.get("free") or {}
        free_diff = round(abs(bar["codes"] - free["own_tokens_right"]), 2) if "own_tokens_right" in free else 0.0
        void = bool(diff and max(diff.values()) > 1.0) or free_diff > 0.5
        text = MT.text_page(self.step, taugh, {k: int(self.levels[k - 1]) for k in taugh}, rows, keep["first"], v, bar)
        if void:
            text = f"VOID. The teacher's codes read {diff} points from the judge's row; its own walk {free_diff} from the free writing.\n" + text
        path = MT.write(self.out, self.step, text)
        html = path.with_name(f"{path.stem}_readable.html")          # the same map as a picture, beside its page
        html.write_text(MT.html_page(self.step, taugh, {k: int(self.levels[k - 1]) for k in taugh}, rows, v, bar), encoding="utf-8")
        yes = lambda b: "YES" if b else "no"
        print(f"the flag --map read {len(ctxs)} pages: own like random {yes(v['own_like_random'])}, own worse than random "
              f"{yes(v['own_worse_than_random'])}, dies at {v['dies_at']}, killers {v['killers'] or 'none'}; "
              f"raw body {bar['raw']} against codes {bar['codes']}{' VOID' if void else ''}; {path}; the picture {html}", flush=True)
        return {"pages": len(ctxs), "levels": taugh, "groups": {k: int(self.levels[k - 1]) for k in taugh}, "rows": rows,
                "first_wrong": keep["first"], "verdicts": v, "bar": bar, "void": void, "html": str(html),
                "harness": {"teacher_diff": diff, "free_diff": free_diff}, "path": str(path), "seconds": round(time.time() - t0, 1)}

    # -- Check 2, memorise (the flag --memorise N) -----------------------------------------------------------------
    def card_guard(self) -> str | None:
        """Read the card once (the log line's own reading): its heat counted in a row, its memory. The machine's red line
        when one is crossed, else None."""
        temp, self.gb = gpu_reading(self.dev)
        self.temp_run = self.temp_run + 1 if temp is not None and temp >= 83 else 0
        return MEM.machine_stop(self.temp_run, self.gb, self.last_loss or 0.0)

    def memorise_hard(self, given, ctx, span) -> dict:
        """Check 2, reading (a) on one page: a level -> [hard units right, hard units], with the teacher's codes in front.
        No gradient is kept."""
        out = {}
        for k in TAUGHT:
            own, _, u = self.score_level(given, k, ctx, span)
            h1, h2 = P1.nonmajor_hits(own, given[k - 1][:, u], int(self.top[k - 1]))
            out[k] = [h1, h2]
        return out

    def memorise_read(self, pages) -> dict:
        """Check 2's two readings on its pages, no gradient kept. (a) The teacher's codes in front: the hard units right at
        every taught level, the pages pooled. (b) The same page written free (`write_one`): the tokens right in its hole."""
        import torch

        from scripts.writer_exp.body import autocast_ctx

        self.model.eval()
        hard, right, total, rows = {k: [0, 0] for k in TAUGHT}, 0, 0, []
        for lesson, lang, source, form in pages:
            span = lesson.span if isinstance(lesson.span, DT.Span) else DT.Span(int(lesson.span[0]), int(lesson.span[1]))
            frame = torch.as_tensor(pad_frame(lesson.page, self.pad_id)[None], device=self.dev)
            with torch.no_grad(), autocast_ctx(self.dev, self.amp):
                idx, _ = TG.teacher_codes(self.rel.model, frame)
            given = TG.split_codes(idx, self.levels)
            ctx = torch.as_tensor(np.asarray(lesson.ctx, dtype=np.int64)[None], device=self.dev)
            one = self.memorise_hard(given, ctx, span)
            hard = {k: [hard[k][0] + one[k][0], hard[k][1] + one[k][1]] for k in TAUGHT}
            read, _ = self.write_one(lesson.page, lesson.ctx, span)
            truth = np.asarray(lesson.page, dtype=np.int64)[span.a:span.b]
            hit = int((np.asarray(read[:len(truth)]) == truth).sum())
            right, total = right + hit, total + len(truth)
            rows.append({"lang": str(lang), "source": str(source), "form": str(form),                         "hole": len(truth),
                         "tokens_right": round(100.0 * hit / max(1, len(truth)), 2)})
        self.model.train()
        return {"hard": hard, "free": [right, total], "per_page": rows}

    def memorise_teach(self, pages) -> dict:
        """Check 2's teaching: the plan's lessons in order, clean. The loop's own step: `a.accum` lessons a step, the clip at
        1.0, the learning rate `lr_at` gives at this step, the optimizer the checkpoint carried. Every LOG_EVERY steps the
        card is read and a machine red line stops the check. Returns the lessons taught, the steps, the loss by pass and
        the learning rates met."""
        import torch
        a, step0 = self.a, self.step
        passes, mids = self.mem_passes, set(MEM.midpoints(self.mem_passes, self.mem_every))
        order = MEM.plan(len(pages), TAUGHT, passes, MEM.SEED)
        a_pass = len(pages) * len(TAUGHT)
        sums: dict = {}
        taught, first, last = 0, None, None
        readings, owed = [], 0                             # `owed`: a pass whose last lesson is taught, its end not yet dealt with
        for i, (p, k, pas) in enumerate(order):
            with torch.autocast(self.dev.type, dtype=torch.bfloat16, enabled=self.amp):
                loss = self.teach_one(pages[p][0], k, ())
            if not torch.isfinite(loss):
                self.last_loss = float("nan")
                self.stop, self.reason = True, MEM.machine_stop(self.temp_run, self.gb, float(loss.item()))
                break
            taught += 1
            (loss / a.accum).backward()
            sums[pas] = sums.get(pas, 0.0) + float(loss.item())
            del loss
            owed = pas + 1 if (i + 1) % a_pass == 0 else owed      # a pass's last lesson: its end is dealt with at the next step
            if (i + 1) % a.accum:
                continue
            self.step += 1
            self.lr_now = lr_at(self.step, a.warmup, a.lr, a.horizon)
            lr_new = lr_at(self.step, a.warmup, a.new_lr, a.horizon)
            _set_lrs(self.opt, (self.lr_now, lr_new))
            last = (self.lr_now, lr_new)
            first = first or last
            self.grad_norm = round(float(torch.nn.utils.clip_grad_norm_(self.trainables, 1.0)), 3)
            self.opt.step()
            self.opt.zero_grad(set_to_none=True)
            crossed = self.card_guard() if self.step % LOG_EVERY == 0 else None
            if crossed:
                self.stop, self.reason = True, crossed
                break
            done = self.memorise_pass_end(pages, owed, owed in mids, sums, a_pass) if owed else None
            owed = 0
            if done:
                readings.append(done)
        if owed and not self.stop:                           # the last pass ended between two steps: its line is still written
            self.memorise_pass_end(pages, owed, False, sums, a_pass)
        first = first or (lr_at(step0 + 1, a.warmup, a.lr, a.horizon), lr_at(step0 + 1, a.warmup, a.new_lr, a.horizon))
        last = last or first
        return {"taught": taught, "steps": self.step - step0, "passes": passes, "readings": readings,
                "loss_by_pass": [round(sums.get(p, 0.0) / a_pass, 4) for p in range(passes)],
                "lr": {"adapters": [first[0], last[0]], "head": [first[1], last[1]]},
                "stopped": (self.reason if self.stop else None)}

    def memorise_pass_end(self, pages, number: int, read: bool, sums: dict, a_pass: int) -> dict | None:
        """The end of pass `number` (0: none is owed): a line in the log (the pass and its mean loss), and when `read`
        says so the pages read on the way: the same two readings, with the verdict by the numbers written first.
        Returns the reading, or None when none was asked."""
        if not number:
            return None
        loss = sums.get(number - 1, 0.0) / a_pass
        one, said = None, ""
        if read:
            one = {**self.memorise_read(pages), "pass": number, "loss": round(loss, 4)}
            one["verdict"] = MEM.verdict(one["hard"], one["free"], TAUGHT)
            said = (f"; read: {one['verdict']['free_pct']:.2f} of 100 tokens free, "
                    f"{len(TAUGHT) - len(one['verdict']['levels_short'])} of {len(TAUGHT)} levels at {MEM.HARD_NEED:g}")
        print(f"[memorise] pass {number}/{self.mem_passes}: loss {loss:.4f}{said}", flush=True)
        return one

    def memorise(self) -> dict:
        """Check 2, memorise (the flag --memorise N): N lessons through the trainer's own door, read, taught clean at every
        taught level for `self.mem_passes` passes (read again after every `self.mem_every`th pass on the way), read a
        last time. One row under "memorise" in judge.jsonl and one page in
        <out>/examples. It moves no judge and no reading of the run it runs in."""
        t0 = time.time()
        pages, empty = [], 0
        while len(pages) < self.mem and not self.stop:
            one = self.take_lesson()
            empty = empty + 1 if one is None else 0
            if one is None and empty > MEM.EMPTY_TRIES:
                self.stop, self.reason = True, "memorise: the feed gave no lesson"
                break
            if one is None:
                continue
            lesson, lang, source, form, _, swaps, d, surprise, d2, d3, d4 = one
            self.rec.lesson(lang, source, form, "", d, surprise, len(swaps), d2, d3, d4, lesson.from_buffer)
            pages.append((lesson, lang, source, form))
        res = {"step0": self.step, "step": self.step, "n_pages": len(pages), "taught": 0, "steps": 0, "passes": self.mem_passes,
               "readings": [], "first_pass": None, "proof": None,
               "stopped": (self.reason if self.stop else None), "before": None, "after": None, "verdict": None,
               "loss_by_pass": [], "lr": None}
        if pages:
            self.status("running", memorise=f"{len(pages)} pages, reading before")
            res["before"] = self.memorise_read(pages)
        if pages and not self.stop:
            self.status("running", memorise=f"{len(pages)} pages, teaching")
            res.update(self.memorise_teach(pages))
            res["step"] = self.step
        if pages and not self.stop:
            res["after"] = self.memorise_read(pages)
            res["verdict"] = MEM.verdict(res["after"]["hard"], res["after"]["free"], TAUGHT)
        res["groups"] = {k: int(self.levels[k - 1]) for k in TAUGHT}
        res["pages"] = [{"i": i, **row, "before": row["tokens_right"],
                         "after": (res["after"]["per_page"][i]["tokens_right"] if res["after"] else None)}
                        for i, row in enumerate((res["before"] or {"per_page": []})["per_page"])]
        res["readings"] = memorise_readings(res)
        res["first_pass"] = MEM.first_pass(res["readings"]) if res["verdict"] else None
        res["proof"] = MEM.proof(res["readings"], res["passes"]) if res["verdict"] else None
        res["seconds"] = round(time.time() - t0, 1)
        path = MEM.write(self.out, res["step0"], MEM.text_page(res))
        res["path"] = str(path)
        res["html"] = str(path.with_name(path.stem + "_readable.html"))      # the picture beside the text page
        Path(res["html"]).write_text(MEM.html_page(res))
        with (self.out / "judge.jsonl").open("a") as f:
            f.write(json.dumps({"kind": "memorise", **res, "at": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
        said = ("VERDICT: " + ("PASS" if res["verdict"]["pass"] else "FAIL")) if res["verdict"] else f"STOPPED: {res['stopped']}"
        bef, aft = res["before"], res["after"]                     # the tokens right free on these pages: the movement is the story
        before_free = f"{100.0 * bef['free'][0] / max(1, bef['free'][1]):.2f}" if bef else "none"
        after_free = f"{100.0 * aft['free'][0] / max(1, aft['free'][1]):.2f}" if aft else "none"
        proven = f"; PROOF: {res['proof']['proof']}" if res["proof"] else ""
        print(f"the flag --memorise took {len(pages)} page(s), taught {res['taught']} lessons in {res['steps']} steps over "
              f"{res['passes']} passes; {said}{proven}; tokens right free on these pages {after_free} of 100 "
              f"(before: {before_free}); {path}", flush=True)
        return res

    def fill_raw(self, ctx, n):
        """The raw body alone, for the map's bar: a judge page's own context, written greedily for the n tokens of its
        hole, with every LoRA scale at zero while it writes (each scale goes back after)."""
        import torch

        from scripts.writer_exp import g3_stock_baseline as G3
        from scripts.writer_exp.body import autocast_ctx

        with MT.raw_body(self.loras), autocast_ctx(self.dev, self.amp):
            written, _, _ = G3.greedy_hole(self.model, torch.as_tensor(np.asarray(ctx)[None], device=self.dev), n)
        return written

    def write_one(self, page, ctx, span):
        """The body writing ONE page with ONE context: its own codes level after level (TAUGHT), the hole's tokens
        read out, and its level-TAUGHT[0] codes at the hole's units (its outline). The same walk as `free_write`,
        one page at a time; used by the flag --why. `span` is a Span or a pair (a, b)."""
        import torch
        from scripts.writer_exp.body import autocast_ctx
        dev, amp = self.dev, self.amp
        span = span if isinstance(span, DT.Span) else DT.Span(int(span[0]), int(span[1]))   # the cases carry (a, b)
        frame = torch.as_tensor(pad_frame(page, self.pad_id)[None], device=dev)
        with torch.no_grad(), autocast_ctx(dev, amp):
            idx, _ = TG.teacher_codes(self.rel.model, frame)
        codes = [c.clone() for c in TG.split_codes(idx, self.levels)]
        ctx_t = torch.as_tensor(np.asarray(ctx, dtype=np.int64)[None], device=dev)
        outline = None
        for k in range(TAUGHT[0], TAUGHT[-1] + 1):
            with torch.no_grad():                                            # as `free_write`: a writing pass keeps no gradient
                z = P1.cum_latent(self.rel.model.vq, codes, k - 1)
                hole = P1.hole_input(self.rel, "text", z, span, dev, amp)
                u, places = P1.unit_rows(self.levels[k - 1], FRAME, span)
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                    scores = P1.code_logits(self.model, self.head, None, "text", ctx_t, hole, torch.as_tensor(places, device=dev), k - 1)
                own = scores.argmax(-1)
                codes[k - 1][:, torch.as_tensor(u, device=dev)] = own
            if k == TAUGHT[0]:
                outline = own[0].cpu().numpy().copy()
        with torch.no_grad(), autocast_ctx(dev, amp):
            tokens = TG.readout_tokens(self.rel.model, P1.cum_latent(self.rel.model.vq, codes, TAUGHT[-1])[:, span.a:span.b])
        read = tokens[0].cpu().numpy()
        return read, outline

    def lottery_pass(self) -> dict:
        """The flag --lottery: the free writing's walk once as the judge makes it and N times with the codes drawn, and
        three ways of keeping one try (plan 10.8: by the answer key, by the writer's confidence, by agreement). It
        trains nothing and moves no reading."""
        from scripts.writer_exp import lottery_test as LT

        s = LT.run(self, self.lottery, self.lottery_temperature, self.lottery_top_p)
        print(f"the flag --lottery: {s['pages']} pages, {s['samples']} tries; plain walk {s['plain']}, best of "
              f"{s['tries_per_page']} by the key {s['best8']}, best of all by the key {s['best']}; kept by confidence "
              f"{s['confidence']}, by agreement {s['agreement']}; headroom {s['headroom']:+.2f} ({s['headroom_reading']}), "
              f"blind picker {s['blind']:+.2f} ({s['blind_reading']}); temperature {s['temperature']}, top-p {s['top_p']}; "
              f"{s['seconds']} s", flush=True)
        return s

    def sketch_pass(self, free: dict) -> dict:
        """The flag --sketch: the sketch test and its ladder (plan: docs/design/FIRST_TESTS_ROAD2_ROAD3_PLAN_2026-12-11.md,
        tests 21, 21b and 23): the true sketch alone and written on, a true sketch with a share of its codes drawn again,
        a draft the plain body writes (encoded by the teacher, laid under the writer's hand on the sketch levels), and
        with --sketch-rounds the loop that feeds the writer its own text. `free`: the judge's free-writing block. It
        trains nothing and moves no reading."""
        from scripts.writer_exp import sketch_test as SK

        own = {"free": free["own_tokens_right"],
               "agree": round(float(np.mean(free["level_codes_right_pct"][:SK.DEPTH])), 2)}
        s = SK.pass_(self, self.sketch, self.sketch_rounds, TAUGHT, FRAME, own)
        path = SK.write(self.out, SK.text_page(s, own, s["verdict"], f"THE SKETCH TEST, step {self.step}"))
        print(f"the flag --sketch: {s['pages']} pages; the true sketch alone {s['true']['sketch_alone']}, written on "
              f"{s['true']['finish']}; the writer's own first answer {own['free']}; the draft's own tokens right "
              f"{s['draft']['tokens_right']}, its agreement with the truth at the sketch levels "
              f"{s['draft']['agreement']['sketch']} % against the writer's own {own['agree']} %; laid under the writer "
              f"{s['draft']['sketch_alone']}, written on {s['draft']['finish']}; the loop "
              f"{s['loop']['tokens_right'] if s['loop'] else 'not run'}; {s['seconds']} s; {path}", flush=True)
        return s

    def why_test(self) -> dict:
        """The flag --why: N broken functions a language from the judge pages, each written under four orders
        (why_test.py). Returns the counts and the file it wrote. It judges nothing: a reading is not moved."""
        t0 = time.time()
        self.model.eval()
        found, skipped = WT.cases(self.maker, self.judge_pages, self.judge_langs, self.why, random.Random(0), self.pad_id)
        decode = lambda ids, t=self.tok: t.decode([int(x) for x in ids], skip_special_tokens=False)
        outs = WT.write_all(self.write_one, found)
        results = [WT.finish(c, outs[i * len(WT.VARIANTS):(i + 1) * len(WT.VARIANTS)], decode) for i, c in enumerate(found)]
        self.model.train()
        text = WT.file_text(self.step, time.strftime("%Y-%m-%d %H:%M:%S"), results, skipped)
        path = WT.write(self.out, self.step, text)
        out = WT.summary(results)
        out.update({"skipped": skipped, "path": str(path), "seconds": round(time.time() - t0, 1)})
        return out

    def show_file(self, show: SH.Show) -> dict:
        """The flag --show: the pages `free_write` kept, as one text file in <out>/examples. It judges nothing and
        draws nothing: the codes are read out as the walk left them, under no gradient."""
        import torch

        from scripts.writer_exp.body import autocast_ctx
        dev, amp = self.dev, self.amp

        def cum(rows, level):                       # one page's latent from its codes, the whole page
            return P1.cum_latent(self.rel.model.vq, [r[None] for r in rows], level)

        def readout(latent):
            return TG.readout_tokens(self.rel.model, latent)

        with torch.no_grad(), autocast_ctx(dev, amp):
            text = show.build(self.step, time.strftime("%Y-%m-%d %H:%M:%S"),
                              lambda ids: self.tok.decode(ids, skip_special_tokens=False), cum, readout)
        path = SH.write(self.out, self.step, text)
        return {"path": str(path), "pages": len(show.kept)}

    # -- MLflow, checkpoint, status --------------------------------------------------------------------
    def open_mlflow(self) -> None:
        if self.a.no_mlflow or self.a.dry_run:
            return
        import mlflow

        from src.tracking import git_sha
        mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'runs' / 'mlflow.db'}")
        client = mlflow.tracking.MlflowClient()
        exp = client.get_experiment_by_name(EXPERIMENT)
        if exp is None:
            mlflow.set_experiment(EXPERIMENT)
            exp = client.get_experiment_by_name(EXPERIMENT)
        # the description the page shows is the experiment's note tag (this MLflow has no update_experiment)
        client.set_experiment_tag(exp.experiment_id, "mlflow.note.content", DESCRIPTION)
        run_id = self.prev["mlflow"] if self.prev is not None else None
        self.mrun = mlflow.start_run(run_id=run_id) if run_id else mlflow.start_run(run_name="writer.text.night1")
        if run_id and self.a.ramp_restart:
            mlflow.log_param("ramp_restart_step", self.step)      # a new key: the run keeps its first parameters
        (self.out / "mlflow_run.json").write_text(json.dumps({"run_id": self.mrun.info.run_id, "experiment": EXPERIMENT,
                                                              "at": time.strftime("%Y-%m-%d %H:%M:%S")}))
        if run_id is None:
            mlflow.log_params({"release": str(self.a.release), "taught": str(TAUGHT), "accum": self.a.accum, "lr": self.a.lr,
                               "new_lr": self.a.new_lr, "warmup": self.a.warmup, "horizon": self.a.horizon, "max_seq": self.a.max_seq,
                               "r": self.a.r, "alpha": self.a.alpha, "seed": self.a.seed, "git": git_sha(),
                               "contract": "docs/design/WRITER_NIGHT_RUN_2026-12-09.md"})
        self._mlf = mlflow

    def hours(self) -> float:
        return self.hours0 + (time.time() - self.t_run) / 3600.0

    def checkpoint(self) -> None:
        state = {"step": self.step, "n": self.n, "hours": self.hours(), "mixer": self.mixer.state(), "rec": self.rec.state(),
                 "hist": self.hist, "feed": self.feed.state(), "feeder": self.fed.state(),
                 "lora": self.lora_state(),
                 "head": (self.head.state_dict() if self.head is not None else {}),
                 "opt": (self.opt.state_dict() if self.opt is not None else {}),
                 "rng": {"python": random.getstate(), "numpy": np.random.get_state(), "torch": _torch_state()},
                 "mlflow": (self.mrun.info.run_id if self.mrun is not None else "")}
        FS.save(self.out / "ckpt" / "state.pt", state)

    def lora_state(self) -> dict:
        """The adapters in src/lora's own format (what load_adapter reads back)."""
        if self.model is None:
            return {}
        from src.lora import lora_state_dict
        return lora_state_dict(self.model)

    def status(self, text: str, **kw) -> None:
        (self.out / "status.json").write_text(json.dumps({"at": time.strftime("%Y-%m-%d %H:%M:%S"), "status": text,
                                                          "step": self.step, "lessons": self.rec.taught, **kw}, sort_keys=True))

    def crossed(self) -> str | None:
        empty_min = (time.time() - self.empty_since) / 60.0 if self.empty_since is not None else 0.0
        gave_up = self.step - self.gave_up_at if self.gave_up_at is not None else 0
        return red_lines(self.hist, self.ln, self.temp_run, self.gb, stock_ok(self.feed), empty_min, gave_up, self.hours(),
                         training=self.red_lines != "machine")

    # -- the loop --------------------------------------------------------------------------------------
    def note_kind(self, loss, lesson, lang, source, form, level, swaps, surprise, d2, d3, d4) -> None:
        """The lesson's own loss into the kind table (kind_loss.py): taken BEFORE its update, on a lesson the
        model has not seen. A log, nothing else: it feeds nothing back. D4 is the churn's share. The trainer's
        own count says whether the lesson was own, so the chance is never drawn a second time."""
        self.kinds.add(float(loss.item()), int(lesson.span[1]) - int(lesson.span[0]), form, lang, source, level,
                       bool(swaps), bool(d2), bool(d3), float(d4), bool(surprise), int(getattr(self, "n_own", 0)),
                       bool(self.one_pass))

    def take_lesson(self):
        """Rows until one fits a lesson: (lesson, lang, source, form, level, swaps, d, surprise, d2, d3, d4) or None."""
        for _ in range(64):
            if self.stop:
                return None
            pick = self.mixer.choose(self.feed.have, self.feed.stock(), self.feed.served_counts(), self.rng_of(self.n))
            if pick is None:
                time.sleep(0.5)
                if self.feed.fatal:
                    raise RuntimeError(f"the feed stopped: {self.feed.fatal}")
                continue
            lang, source, form = pick
            row = self.feed.take(lang, source, timeout=20.0)
            if row is None:
                self.rec.dropped["no_row"] += 1
                continue
            self.n += 1
            self.taken += 1
            rng = self.rng_of(self.n)
            level, hole = self.mixer.level(rng), self.mixer.hole(rng)
            d, surprise, swaps, d2, d3, d4 = self.mixer.disturbances(self.step + 1, level, form, rng)
            sentence = rng.choice(self.pool) if (d2 and self.pool) else ""
            lesson = self.maker.make(row, level, hole, form, rng, sentence, d3, d4)
            if row.instruction and 0 < len(row.instruction) < 400:
                self.pool.append(row.instruction)
                del self.pool[:-64]
            if not lesson.ok:
                self.rec.lesson(lang, source, form, reason=lesson.reason)
                self.mixer.unrecord(lang, source, form)          # a dropped row is no lesson: it counts toward no share
                self.dropped += 1
            elif not lesson_fits(lesson, self.a.max_seq):
                self.rec.lesson(lang, source, form, reason="too_long")
                self.mixer.unrecord(lang, source, form)
                self.dropped += 1
            else:
                if self.a.max_lessons and self.taken >= self.a.max_lessons:
                    self.stop, self.reason = True, f"stopped by --max-lessons {self.a.max_lessons}"
                return lesson, lang, source, form, level, swaps, d, surprise, d2, d3, d4
            if self.a.max_lessons and self.taken >= self.a.max_lessons:
                self.stop, self.reason = True, f"stopped by --max-lessons {self.a.max_lessons}"
                return None
        return None

    def paused(self, work) -> None:
        """Run a pause of the trainer's own (a judge, a checkpoint) and keep its seconds out of the pace."""
        t0 = time.time()
        work()
        self.pause_s += time.time() - t0

    def log_line(self) -> None:
        now = time.time()
        pace = FL.pace(now - self.t_log, self.pause_s, self.n - self.n_log)
        temp, self.gb = gpu_reading(self.dev) if not self.a.dry_run else (None, 0.0)
        self.temp_run = self.temp_run + 1 if temp is not None and temp >= 83 else 0
        sizes = reservoir_sizes(self.feed)
        empty = all(v == 0 for v in sizes.values())
        self.empty_since = (now if self.empty_since is None else self.empty_since) if empty else None
        self.ln = FL.line(self.rec, self.step, self.rec.taught, now - self.t_run, self.last_loss or 0.0, pace, self.feed.stats(),
                          self.mixer.state(), {"temp": temp, "gb": self.gb}, self.mixer.d_at(self.step), self.mixer.ramp, sizes,
                          {"grad_norm": self.grad_norm, "lr": self.lr_now, "rows": self.taken, "no_row": int(self.rec.dropped["no_row"]),
                           "dry_run": int(self.a.dry_run), "hours": round(self.hours(), 3)})
        self.slow_since, slow30 = FL.slow_alert(self.ln, self.slow_since, now)
        FL.write(self.out, self.ln)
        if not self.a.dry_run and self.step % KL.EVERY == 0:       # the loss of every lesson by kind: a row every 100 steps
            KL.write(self.out, self.kinds.row(self.step, {"one_pass": self.one_pass, "noise": self.noise, "own_frac": self.own_frac}))
        texts = FL.alerts(self.ln, self.slow_since, now) + (["pace slow for 30 minutes"] if slow30 else [])
        self.status("running", loss=self.last_loss, gain=(self.hist[-1]["gain"] if self.hist else None),
                    red=FL.data_red_line(self.ln, stock_ok(self.feed)), alerts=texts)
        if self.mrun is not None:
            self._mlf.log_metrics({"train_loss": self.ln["loss"], "pace_s": self.ln["pace"], "d": self.ln["d"],
                                  "gpu_temp": self.ln["gpu_temp"] or 0, "grad_norm": self.grad_norm, "repeated": self.ln["repeated"],
                                  "from_buffer": self.ln["from_buffer"], "gpu_gb": self.ln["gpu_gb"]}, step=self.step)
        self.t_log, self.n_log, self.pause_s = now, self.n, 0.0

    def run_judge(self) -> None:
        res = self.judge()
        self.hist.append({"step": res["step"], "loss_before": res["loss_before"], "gain": res["gain"], "above": res["above"]})
        with (self.out / "judge.jsonl").open("a") as f:
            f.write(json.dumps({"kind": "judge", **res, "at": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
        print(f"step {self.step}: gain {res['gain']} nats, {res['above']} of 13 taught levels above 0; level 32 {res['level32_pct']} "
              f"against floor {res['floor32']}; free writing {res['free']['own_tokens_right']} against teacher "
              f"{res['free']['teacher_tokens_right']}", flush=True)
        if res.get("show"):
            print(f"        the flag --show wrote {res['show']['pages']} page(s) as text: {res['show']['path']}", flush=True)
        if res.get("why"):
            w = res["why"]
            print(f"        the flag --why tested {w['functions']} function(s): hears {w['hears']}, faint {w['faint']}, deaf {w['deaf']}; {w['path']}", flush=True)
        if self.mrun is not None:
            self._mlf.log_metrics({f"gain_level_{k + 1}": g for k, g in enumerate(res["level_gain"]) if g is not None}, step=self.step)
            self._mlf.log_metrics({"gain_band": res["gain"], "levels_above": res["above"], "level32_pct": res["level32_pct"],
                                  "hard_pct_band": round(float(np.mean(res["hard_pct"][27:40])), 3),
                                  "free_own_tokens_right": res["free"]["own_tokens_right"],
                                  "free_teacher_tokens_right": res["free"]["teacher_tokens_right"]}, step=self.step)

    def own_start(self) -> dict | None:
        """Check 7 at the start of a training loop: the weight is measured at step 0, BEFORE the first lesson.
        A training run has no judge at the step it resumes from (the judge is looked for after a step), so
        the reading is not left to the judge: under calib nothing is rewarded before it is measured."""
        if getattr(self, "own_frac", 0.0) <= 0.0 or getattr(self, "own_calibrated", False):
            return None
        if not (getattr(self, "own_reward_calib", False) or float(getattr(self, "own_reward", 0.0)) > 0.0):
            return None
        out = self.own_calibrate()
        print(f"the flag --own-frac: calibrated at step {getattr(self, 'step', 0)}, before any update: {out}", flush=True)
        return out

    def loop(self) -> None:
        import torch
        a = self.a
        self.t_run = time.time()
        self.t_log, self.n_log, self.pause_s = self.t_run, self.n, 0.0
        self.grad_norm, self.lr_now = 0.0, 0.0
        losses: list[float] = []
        max_steps = a.steps or 10 ** 9
        self.own_start()
        while self.step < max_steps and not self.stop:
            got = self.take_lesson()
            if got is None:
                continue
            lesson, lang, source, form, level, swaps, d, surprise, d2, d3, d4 = got
            self.rec.lesson(lang, source, form, "", d, surprise, len(swaps), d2, d3, d4, lesson.from_buffer)
            if a.dry_run:
                if self.taken % (LOG_EVERY * a.accum) == 0:
                    self.log_line()
                continue
            with torch.autocast(self.dev.type, dtype=torch.bfloat16, enabled=self.amp):
                loss = self.teach(lesson, level, swaps)
            if not torch.isfinite(loss):
                self.last_loss = float("nan")
                self.stop, self.reason = True, "RL-6: a loss that is not a number"
                break
            self.note_kind(loss, lesson, lang, source, form, level, swaps, surprise, d2, d3, d4)
            (loss / a.accum).backward()
            losses.append(float(loss.item()))
            del loss
            if self.n % a.accum:
                continue
            self.step += 1
            self.lr_now = lr_at(self.step, a.warmup, a.lr, a.horizon)
            lr_new = lr_at(self.step, a.warmup, a.new_lr, a.horizon)
            for g, lr in zip(self.opt.param_groups, (self.lr_now, lr_new)):
                g["lr"] = lr
            self.grad_norm = round(float(torch.nn.utils.clip_grad_norm_(self.trainables, 1.0)), 3)
            self.opt.step()
            self.opt.zero_grad(set_to_none=True)
            self.last_loss = round(sum(losses) / len(losses), 4)
            losses = []
            self.gave_up_at = (self.gave_up_at if self.gave_up_at is not None else self.step) if self.mixer.gave_up else None
            if self.step % LOG_EVERY == 0:
                self.mixer.brake(self.step, self.last_loss, None)
                self.log_line()
                crossed = self.crossed()
                if crossed:
                    self.stop, self.reason = True, crossed
                    break
            if self.step in self.judge_set:
                self.paused(self.run_judge)
                self.mixer.brake(self.step, self.last_loss, self.hist[-1]["gain"])
                crossed = self.crossed()
                if crossed:
                    self.stop, self.reason = True, crossed
                    break
            if self.step % CKPT_EVERY == 0:
                self.paused(self.checkpoint)
        if a.dry_run and self.rec.taught:
            self.log_line()

    def close(self) -> None:
        try:
            self.checkpoint()
        except Exception as e:  # noqa: BLE001
            self.reason = f"{self.reason}; THE LAST CHECKPOINT FAILED: {type(e).__name__}: {e}"   # never hidden
        self.feed.close()
        self.fed.stop.set()
        self.status("stopped", reason=self.reason, hours=round(self.hours(), 3))
        (self.out / "STOP_REASON.txt").write_text(self.reason + "\n")
        if self.mrun is not None:
            self._mlf.log_metrics({"final_step": self.step, "final_lessons": self.rec.taught, "hours": round(self.hours(), 3),
                                  "last_gain": self.hist[-1]["gain"] if self.hist else 0.0})
            self._mlf.end_run(status="KILLED" if self.reason.startswith("RL-") else
                               "FAILED" if self.reason.startswith("CRASH") else "FINISHED")

    def go(self) -> int:
        def on_signal(signum, frame):      # noqa: ARG001
            self.stop, self.reason = True, f"stopped by signal {signum}"

        signal.signal(signal.SIGTERM, on_signal)
        signal.signal(signal.SIGINT, on_signal)
        if self.prev is not None:
            print(f"RESUMED from the checkpoint: step {self.step}, {self.rec.taught} lessons taught before, "
                  f"{self.hours0:.2f} h, {len(self.hist)} judges before", flush=True)
        else:
            print("FRESH START", flush=True)
        self.kinds = KL.base(self.out, self.step)      # the kind log continues from the last row at or before this step
        if not self.a.dry_run:
            self.build_model()
        self.open_mlflow()
        try:
            if self.a.judge_only:
                # the judges once on the checkpoint's weights (the S8 card run crashed in free writing at step 500;
                # a judge must be testable without training a step)
                res = self.judge()
                with (self.out / "judge.jsonl").open("a") as f:
                    f.write(json.dumps({"kind": "judge_only", **res, "at": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
                print(f"JUDGE ONLY at step {self.step}: gain {res['gain']} nats, {res['above']} of 13 taught levels above 0; "
                      f"level 32 {res['level32_pct']} against floor {res['floor32']}; free writing "
                      f"{res['free']['own_tokens_right']} against teacher {res['free']['teacher_tokens_right']}; "
                      f"own codes equal to the teacher's {res['free']['codes_right_pct']} percent; {res['seconds']} s", flush=True)
                if res.get("show"):
                    print(f"        the flag --show wrote {res['show']['pages']} page(s) as text: {res['show']['path']}", flush=True)
                if res.get("why"):
                    w = res["why"]
                    print(f"        the flag --why tested {w['functions']} function(s): hears {w['hears']}, faint {w['faint']}, deaf {w['deaf']}; {w['path']}", flush=True)
                self.reason = "judge only"
            elif self.mem:
                self.memorise()                 # Check 2 (the flag --memorise N): it keeps a guard's own reason when one stops it
                self.reason = self.reason if self.stop else "memorise check"
            else:
                self.loop()
        except Exception as e:  # noqa: BLE001  a crash is a stop with its reason written, never a silent exit
            self.reason = f"CRASH: {type(e).__name__}: {str(e)[:300]}"
            traceback.print_exc()
        finally:
            self.close()
        print(f"{self.reason}; step {self.step}; {self.rec.taught} lessons taught, {self.dropped} dropped; "
              f"{round(self.hours(), 2)} h", flush=True)
        return 3 if self.reason.startswith("RL-") else (1 if self.reason.startswith("CRASH") else 0)


def _set_lrs(opt, lrs) -> None:
    """The learning rates of the optimizer's groups, in order (the loop sets the adapters' and the head's this way)."""
    for g, lr in zip(opt.param_groups, lrs, strict=True):
        g["lr"] = lr


def _torch_state():
    import torch
    return {"cpu": torch.get_rng_state(), "cuda": (torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)}


def _count(s: str) -> int:
    """An argparse type: a whole number of pages, 0 or more (a negative is refused, never read as 0)."""
    n = int(s)
    if n < 0:
        raise argparse.ArgumentTypeError(f"{s}: a count of pages is 0 or more")
    return n


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--release", default=str(ROOT / "runs" / "exports" / "codebook" / "v2.0"))
    p.add_argument("--data", default=str(ROOT / "data" / "stack_v2"))
    p.add_argument("--write-data", default=str(ROOT / "data" / "stack_v2_write"))
    p.add_argument("--steps", type=int, default=0, help="optimizer steps planned; 0 = until a red line or a stop")
    p.add_argument("--max-lessons", type=int, default=0, help="stop after this many rows taken (dry runs, tests); 0 = none")
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--new-lr", type=float, default=1e-3)
    p.add_argument("--warmup", type=int, default=375, help="optimizer steps of linear warm-up (about 1,500 lessons)")
    p.add_argument("--horizon", type=int, default=12500, help="optimizer steps of the cosine fall (about 50,000 lessons)")
    p.add_argument("--max-seq", type=int, default=1792, help="context plus the hole's tokens; a longer lesson is dropped as too_long")
    p.add_argument("--r", type=int, default=64)
    p.add_argument("--alpha", type=float, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dry-run", action="store_true", help="no model, no card: the pipeline alone, lessons counted")
    p.add_argument("--no-mlflow", action="store_true")
    p.add_argument("--judge-only", action="store_true", help="run the judges once on the checkpoint's weights, write one judge row, exit")
    p.add_argument("--hole-size", type=int, default=0, help="the judge hole's size in tokens, centred in the page; 0 = the judge's own 256")
    p.add_argument("--ramp-restart", action="store_true",
                   help="on a resume: start the ramp over from the checkpoint's step (d begins at 0 and rises again; the brake's readings are forgotten)")
    p.add_argument("--show", type=_count, default=0,
                   help="debugging: at a judge, write this many of the free-writing pages as text (NCM codes read out) "
                        "in <out>/examples; 0 = off, and it changes no reading")
    p.add_argument("--why", type=_count, default=0,
                   help="debugging: at a judge, write this many broken functions a language under four orders (fix, empty, "
                        "no instruction, plain fill) in <out>/examples and count deaf, faint, hears; 0 = off, no reading moved")
    p.add_argument("--map", type=_count, default=0,
                   help="debugging: at a judge, the map on this many of the free writing's pages (the teacher's, random and own "
                        "codes below a level, where the writing dies, the raw body on the same holes) in <out>/examples; "
                        "0 = off, it trains nothing and moves no reading")
    p.add_argument("--lottery", type=_count, default=0,
                   help="debugging: at a judge, the free writing's walk this many more times with the codes drawn, and three ways "
                        "of keeping one try (the answer key, the writer's confidence, agreement); 0 = off, it trains nothing "
                        "and moves no reading")
    p.add_argument("--lottery-temperature", type=float, default=1.0,
                   help="with --lottery: the draw's temperature (0 = the argmax, the judge's own walk)")
    p.add_argument("--lottery-top-p", type=float, default=0.95, help="with --lottery: the draw's top-p")
    p.add_argument("--sketch", type=_count, default=0,
                   help="debugging: at a judge, the sketch test on this many of the free writing's pages (the true sketch alone "
                        "and written on, a ladder of damaged sketches, a draft the plain body writes, encoded and laid under the "
                        "writer) and one page in <out>/examples; 0 = off, it trains nothing and moves no reading")
    p.add_argument("--sketch-rounds", type=_count, default=0,
                   help="with --sketch: rounds of the loop (what the writer wrote is encoded and laid under its hand again); "
                        "0 = no loop")
    p.add_argument("--memorise", type=_count, default=0,
                   help="Check 2 (plan section 10.4): take this many lessons, teach each at all 13 taught levels for 15 passes with "
                        "clean lessons, read them before and after (hard units with the teacher's codes in front, the pages written "
                        "free), write one row under 'memorise' and one page in <out>/examples; 0 = off. Run it on a COPY of a run")
    p.add_argument("--memorise-passes", type=int, default=MEM.PASSES,
                   help="with --memorise: the passes over its pages (15 unless asked; the extension of 9 December ran 45)")
    p.add_argument("--memorise-every", type=int, default=0,
                   help="with --memorise: read the pages again after every Rth pass on the way (0 = no reading on the way)")
    p.add_argument("--red-lines", choices=("all", "machine"), default="all",
                   help="machine: the red lines on the training itself (RL-1 to RL-4) are not read; the data, machine and "
                        "clock ones stay (the checks' control)")
    p.add_argument("--one-pass", action="store_true",
                   help="Check 3 (plan section 10.4): one lesson teaches all 13 taught levels of a hole from one pass of the "
                        "body, on the hole as the levels below the taught band decode it. Off, a lesson teaches one level")
    p.add_argument("--noise", action="store_true",
                   help="Check 4 (plan section 10.4): the authors' conditioning corruption on the control's lesson. Every given code "
                        "below the taught level is replaced on its own by a random code, a share of 0.75 at the coarsest level "
                        "falling to 0.25 at the finest. Off, whole levels are swapped (D1)")
    p.add_argument("--own-frac", type=OC.share, default=0.0,
                   help="Check 7 (docs/design/OWN_CODES_PLAN_2026-12-11.md): a share from 0 to 1. In that share of lessons the codes "
                        "below the taught level, from 28 up, are the body's OWN codes, each read over the ones below it as the judge "
                        "reads them. Off, the teacher's codes (the control's lesson)")
    p.add_argument("--own-reward", type=OC.weight, default=(False, 0.0),
                   help="with --own-frac: a number from 0 up, the weight of a reward on how the whole page reads beside the teacher's "
                        "codes as the target; or calib, the ratio of the two gradient norms measured at step 0. Off, the teacher's "
                        "codes alone (bit for bit the teacher's lesson)")
    p.add_argument("--teach-levels", default="",
                   help="Check 5 (plan section 10.4): a range like 24-27. A lesson's level is drawn from those levels only "
                        "(the sketch levels), each once in every N lessons. Off, the 13 taught levels")
    p.add_argument("--device", default="cuda")
    a = p.parse_args(argv)
    return Run(a).go()


if __name__ == "__main__":
    sys.exit(main())
