"""The card script of the predictor ladder (docs/design/PREDICTOR_LADDER_PLAN_2026-12-11.md, sections 4 to 6).

One rung, in its own folder: loads the codebook release exactly as writer_train does, builds the page set,
caches the teacher codes, trains one small predictor on clean pages, and judges it on the writer's own exam.

The exam, unchanged (writer_train.Run.judge and free_write):
  - 48 judge pages never served, the hole the middle 256 tokens (eval_v2.npz, 16 a language).
  - T1: the gain in nats over the frequency-only floor, levels 28 to 40 (writer_train.band_gain).
  - T3: level 32 right against its floor.
  - T4: free writing. The predictor's own codes on the hole's units feed the next level; the hole is read out
    through the codebook's decoder and its tokens counted against the page.
  - Every mark with its spread: a bootstrap over pages (predictor.spread).
  - A second reading on 240 held-out pages that never trained, and the same reading on 240 training pages: the
    difference is the memorisation gap.

What it touches: its own folder (rows.jsonl, exams.jsonl, exam_final.json, summary.json, model.pt) and the
cache folder (the pages and the teacher codes, each made once). No trainer file, no checkpoint of record, no
writer run is read or written. The training pool is checked page by page against the 624 eval pages: a judge
page inside it stops the run (the rule A25), never a warning.

The readings are the plan's section 5, written before any test (a, b, c, d); the thresholds are constants here.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import codec_v2_data as D
from scripts.writer_exp import data as DT
from scripts.writer_exp import p1_codes as P1
from scripts.writer_exp import predictor as PD
from scripts.writer_exp import release as R
from scripts.writer_exp import targets as TG
from scripts.writer_exp.body import autocast_ctx
from scripts.writer_exp.feed_sources import page_key
from scripts.writer_exp.t1_think import lr_at
from scripts.writer_exp.writer_train import BODY, FRAME, HOLE_JUDGE, TAUGHT

RUNGS = {"1": (256, 4, 4, "swiglu", 2000), "1g": (256, 4, 4, "gelu", 2000),
         "1b": (256, 4, 4, "swiglu", 4000), "2": (512, 8, 8, "swiglu", 2000)}   # width, layers, heads, ffn, steps
WRITER = {"gain": 0.774, "level32": 50.89, "free": 21.19, "teacher_free": 99.22}   # the writer at step 11,000
L_ADD, F_ADD, F_WEAK = 15.0, 10.0, 40.0                      # plan section 5, the numbers as written
JUDGE_HOLE = DT.Span((FRAME - HOLE_JUDGE) // 2, (FRAME + HOLE_JUDGE) // 2)
SIZES = (64, 128, 256, 512)                                  # the holes of training, mixed
N_PAGES, HELDOUT_EVERY, EVAL_PER_LANG, REF_PER_LANG = 6240, 26, 208, 192
IST = timezone(timedelta(hours=5, minutes=30))
EXPERIMENT = "chintak.predictor"
WRITER_BASELINE = ROOT / "runs" / "checks" / "kinds1100" / "baseline.json"   # the yardstick to cross-check against


# ---- pure parts: functions of their arguments ------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rung", choices=tuple(RUNGS), required=True,
                   help="the plan's table: 1 small, 1g small with plain GELU, 1b small and long, 2 big")
    p.add_argument("--out", required=True, help="its own folder, runs/predictor/<name>")
    p.add_argument("--release", default=str(ROOT / "runs" / "exports" / "codebook" / "v2.0"))
    p.add_argument("--data", default=str(ROOT / "data" / "stack_v2"))
    p.add_argument("--cache", default=str(ROOT / "runs" / "predictor" / "cache"), help="the pages and the teacher codes, made once")
    p.add_argument("--steps", type=int, default=0, help="optimizer steps; 0 = the rung's own number")
    p.add_argument("--pages", type=int, default=8, help="pages a step")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=100, help="optimizer steps of linear warm-up")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--judge-every", type=int, default=500, help="the exam on the 48 pages every this many steps")
    p.add_argument("--row-every", type=int, default=100, help="a row in rows.jsonl every this many steps")
    p.add_argument("--budget-minutes", type=float, default=0.0,
                   help="cut the steps to this time once the pace is measured at step 100 (never above the plan); 0 = no cut")
    p.add_argument("--mlflow", action="store_true", help="a long run: MLflow on (the owner's rule). Off, one json file each")
    p.add_argument("--smoke", action="store_true", help="256 pages, 30 steps, one exam on the 16 judge pages of each language: measures the pace")
    p.add_argument("--device", default="cuda")
    p.add_argument("--ffn", choices=PD.FFNS, default="", help="the rung's feed-forward unless given")
    p.add_argument("--n-pages", type=int, default=N_PAGES, help="training pages cut from The Stack; every 26th is held out")
    return p


def rung_of(a) -> dict:
    """The rung's shape; an explicit step count or feed-forward on the command line wins over the table."""
    w, layers, heads, ffn, steps = RUNGS[a.rung]
    if int(a.steps or steps) < 1:
        raise ValueError("--steps is 1 or more; 0 means the rung's own number")
    return {"width": w, "layers": layers, "heads": heads, "ffn": a.ffn or ffn, "steps": int(a.steps or steps)}


def split_pool(n: int, every: int = HELDOUT_EVERY) -> tuple[np.ndarray, np.ndarray]:
    """(train, held-out) page indices: every `every`-th page is held out and never trains."""
    idx = np.arange(n)
    return idx[idx % every != 0], idx[idx % every == 0]


def guard_never(pool: np.ndarray, never_pages: np.ndarray) -> None:
    """The rule A25: no eval page (the 48 judge pages above all) sits in the training pool. A stop, never a warning."""
    keys = {page_key(np.asarray(p, dtype=np.int32)) for p in never_pages}
    for i, p in enumerate(pool):
        if page_key(np.asarray(p, dtype=np.int32)) in keys:
            raise ValueError(f"training page {i} is an eval page, never served: the pool is not clean")


def lesson_plan(seed: int, step: int, n_train: int, pages: int = 8) -> list[tuple[int, DT.Span]]:
    """The lessons of one step: `pages` distinct training pages, each with its hole. One lesson in four is the
    judge's own hole, the rest a hole of a mixed size anywhere in the page. A pure function of (seed, step)."""
    rng = DT.seeded_rng("plan", seed, step)
    out = []
    for i, page in enumerate(rng.sample(range(int(n_train)), int(pages))):
        span = JUDGE_HOLE if (step * pages + i) % 4 == 0 else P1.hole_span(FRAME, rng.choice(SIZES), rng)
        out.append((page, span))
    return out


def codes_beat(exam: dict) -> bool:
    """Level 32 beats the writer by L_ADD or more, by the LOW bound of its spread (the plan: outside the spread)."""
    return bool(exam["l32"]["low"] >= WRITER["level32"] + L_ADD)


def exam_verdict(exam: dict) -> list[str]:
    """The plan's readings (a) and (d) for one rung's exam (every mark with its low, mean, high)."""
    out = []
    if codes_beat(exam) and exam["free"]["low"] >= WRITER["free"] + F_ADD:
        out.append("a")
    if codes_beat(exam) and exam["free"]["mean"] < F_WEAK:
        out.append("d")
    return out


def ladder_verdict(exams: dict) -> list[str]:
    """The plan's readings (b) and (c): needs the exams of rungs 1 and 2."""
    one, two = codes_beat(exams["1"]), codes_beat(exams["2"])
    out = []
    if not one and two:
        out.append("b")
    if not one and not two:
        out.append("c")
    return out


def plain(o):
    """Anything a row or a summary holds, as plain JSON: tensors and arrays to lists, NaN to null."""
    if isinstance(o, torch.Tensor):
        o = o.detach().cpu().tolist()
    if isinstance(o, np.ndarray):
        o = o.tolist()
    if isinstance(o, dict):
        return {str(k): plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [plain(v) for v in o]
    if isinstance(o, np.generic):
        o = o.item()
    if o is None or isinstance(o, (bool, int, str)):
        return o
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    return str(o)


def check_baseline(mine: dict, theirs: dict) -> None:
    """My yardstick must be the writer's own: the frequency-only entropies level by level, and the floors.
    The writer's table is rounded to four decimals, so the bar is a thousandth."""
    a, b = [float(x) for x in mine["level_entropy"]], [float(x) for x in theirs["level_entropy"]]
    if len(a) != len(b):
        raise ValueError(f"my entropy table has {len(a)} levels, the writer's {len(b)}")
    bad = [i + 1 for i, (x, y) in enumerate(zip(a, b, strict=True)) if abs(x - y) > 1e-3]
    if bad:
        raise ValueError(f"level {bad[0]}: my entropy {a[bad[0] - 1]} against the writer's {b[bad[0] - 1]}: "
                         "not the same pages or the same codebook")
    if [round(float(x), 2) for x in mine["floor_pct"]] != [round(float(x), 2) for x in theirs["floor_pct"]]:
        raise ValueError("my floors differ from the writer's: not the same judge pages")
    if len(mine["floor_pct"]) != len(a):
        raise ValueError("my floor table is shorter than my entropy table")


def gateway(text: str, run: str, at: float | None = None) -> str:
    """One line a watcher can grep: the run, Kolkata time, the event."""
    stamp = datetime.fromtimestamp(time.time() if at is None else at, IST).strftime("%Y-%m-%d %H:%M:%S IST")
    line = f"=== [{stamp}] GATEWAY run={run}: {text}"
    print(line, flush=True)
    return line


def fit_steps(s_per_step: float, budget_s: float, planned: int) -> int:
    """The steps that fit a time budget, never more than planned. A zero pace is a clock fault: the plan stands."""
    if budget_s <= 0:
        raise ValueError("a budget of zero seconds is not a cut")
    if s_per_step <= 0:
        return int(planned)
    return max(1, min(int(planned), int(budget_s / s_per_step)))


def gpu_state() -> dict:
    """What nvidia-smi says: the card's memory in MiB and its temperature."""
    import subprocess
    try:
        text = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,temperature.gpu", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=10, check=False).stdout.strip().splitlines()[0]
        used, temp = text.split(",")
        return {"gpu_mib": int(used), "gpu_c": int(temp)}
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return {"gpu_mib": None, "gpu_c": None}


class Log:
    """rows.jsonl: a training row every so many steps. exams.jsonl: one exam each time it is judged."""

    def __init__(self, out: Path):
        self.rows, self.exams = out / "rows.jsonl", out / "exams.jsonl"
        self.rows.write_text("")
        self.exams.write_text("")

    def row(self, rec: dict) -> None:
        with self.rows.open("a") as f:
            f.write(json.dumps(plain(rec)) + "\n")

    def exam(self, rec: dict) -> None:
        with self.exams.open("a") as f:
            f.write(json.dumps(plain(rec)) + "\n")


# ---- the card ------------------------------------------------------------------------------------------

class Ladder:
    """One rung's whole world: the release, the pages, the teacher codes, the yardstick."""

    def __init__(self, a):
        self.a = a
        self.out = Path(a.out).resolve()
        self.run = self.out.name
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "args.json").write_text(json.dumps(vars(a), indent=1))
        self.dev = torch.device(a.device)
        self.amp = self.dev.type == "cuda"
        self.rel = R.load_release(a.release, verify_sha=True, device=a.device)
        self.levels = [int(x) for x in self.rel.levels]
        self.n_codes = int(self.rel.config["model"]["codes"])
        self.up = TAUGHT[-1]                         # nothing reads a level finer than the band's last
        self.levels_up, self.sum_up = self.levels[: self.up], sum(self.levels[: self.up])
        self.vq = self.rel.model.vq
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(BODY)
        pad = tok.convert_tokens_to_ids("<|fim_pad|>")
        if pad is None or pad < 0:
            raise SystemExit("the tokenizer has no <|fim_pad|>")
        self.pad_id = int(pad)
        self.cache = Path(a.cache)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.load_pages(tok)
        self.load_yardstick()

    def cached_pages(self, tok) -> np.ndarray:
        f = self.cache / f"pages_woven_{self.a.n_pages}.npz"     # named by the cut: pages_{n}.npz is the ladder's all-Python pool (12 Dec)
        if not f.exists():
            pool = DT.stack_pages(self.a.data, tok, FRAME, D.SEP_ID, self.a.n_pages)
            tmp = f.with_suffix(".tmp.npz")
            np.savez(tmp, pages=pool)
            tmp.replace(f)
        return np.load(f)["pages"]

    def cached_codes(self, all_pages: np.ndarray) -> torch.Tensor:
        """[pages, sum(levels)] the codebook's own codes, on the device, made once and kept."""
        f = self.cache / f"codes_{(self.rel.sha256 or 'noverify')[:12]}_{len(all_pages)}.pt"
        if f.exists():
            return torch.load(f, map_location=self.dev, weights_only=True)
        gateway(f"coding {len(all_pages)} pages with the codebook (once; kept as {f.name})", run=self.run)
        bank = P1.encode_bank(self.rel, all_pages, self.dev, self.amp)
        tmp = f.with_suffix(".tmp.pt")
        torch.save(bank.cpu(), tmp)
        tmp.replace(f)
        return bank

    def load_pages(self, tok) -> None:
        pages, langs = DT.eval_pages_array(DT.load_eval_pages(self.a.data), EVAL_PER_LANG)
        teach_idx, judge_idx = P1.split_by_language(langs, REF_PER_LANG)
        self.eval_pages, self.teach_idx, self.judge_eval_pos = pages, np.asarray(teach_idx), np.asarray(judge_idx)
        self.judge_pages = pages[judge_idx]
        self.judge_langs = [str(langs[i]) for i in judge_idx]
        self.pool = self.cached_pages(tok)

    def load_yardstick(self) -> None:
        """The writer's own tables (writer_train.build_model), on the same pages, cross-checked against its file."""
        guard_never(self.pool, self.eval_pages)
        train_idx, held_idx = split_pool(len(self.pool))
        bank = self.cached_codes(np.concatenate([self.pool, self.eval_pages]))
        self.codes_pool, self.codes_eval = bank[: len(self.pool)], bank[len(self.pool):]
        self.pages_train, self.codes_train = self.pool[train_idx], self.codes_pool[torch.as_tensor(train_idx, device=self.dev)]
        self.pages_held, self.codes_held = self.pool[held_idx], self.codes_pool[torch.as_tensor(held_idx, device=self.dev)]
        self.train_idx, self.held_idx = train_idx, held_idx
        ref_bank, bank_judge = self.codes_eval[torch.as_tensor(self.teach_idx, device=self.dev)], self.codes_eval[torch.as_tensor(self.judge_eval_pos, device=self.dev)]
        self.ent = P1.level_entropy(ref_bank, self.levels, self.n_codes)
        self.top = P1.majority_codes(ref_bank, self.levels, self.n_codes)
        self.floor = P1.floor_level({}, TG.split_codes(bank_judge, self.levels),
                                    [P1.unit_rows(L, FRAME, JUDGE_HOLE) for L in self.levels], self.top)
        self.baseline = {"level_entropy": [round(float(x), 4) for x in self.ent], "floor_pct": self.floor,
                         "judge_pages": len(self.judge_pages), "ref_pages": len(self.teach_idx), "taught": list(TAUGHT)}
        if WRITER_BASELINE.exists():
            check_baseline(self.baseline, json.loads(WRITER_BASELINE.read_text()))
        (self.out / "baseline.json").write_text(json.dumps(self.baseline, indent=1))

    def frames(self, pages_np: np.ndarray, spans) -> torch.Tensor:
        x = torch.as_tensor(np.asarray(pages_np, dtype=np.int64), device=self.dev)
        with autocast_ctx(self.dev, self.amp):
            return PD.frames_of(self.rel.model._encode_pre_quant, x, spans, self.pad_id)

    def inputs(self, codes: torch.Tensor, pages_np: np.ndarray, spans, full: bool = False) -> dict:
        """What the predictor sees for a batch: every page with its own hole. `full`: all the levels (the exam's
        picture, coarse and fine); else the 40 a lesson ever reads."""
        levels = self.levels if full else self.levels_up
        masks = PD.level_masks_batch(spans, levels, FRAME)
        used = codes if full else codes[:, : self.sum_up]
        return PD.page_inputs(self.vq, used, self.frames(pages_np, spans), masks, levels)

    def teacher_of(self, codes: torch.Tensor, full: bool = False) -> list:
        return TG.split_codes(codes, self.levels)[: len(self.levels) if full else self.up]

    def step(self, model, opt, plan, lr: float) -> tuple[float, dict]:
        idx = torch.tensor([p for p, _ in plan], device=self.dev)
        spans = [s for _, s in plan]
        model.train()
        codes = self.codes_train[idx]
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)                # BEFORE the loss: the backward runs inside it, a level at a time
        inp = self.inputs(codes, self.pages_train[idx.cpu().numpy()], spans)   # the inputs in full precision: the teacher's side
        with autocast_ctx(self.dev, self.amp):         # the small net in half precision, as the writer trains; the exam reads in full
            loss, info = PD.band_loss(model, inp, self.teacher_of(codes), which=TAUGHT, backward_each=True)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        return float(loss.detach()), info

    @torch.no_grad()
    def forced(self, model, pages_np: np.ndarray, codes: torch.Tensor, which: list, batch: int = 16, full: bool | None = None) -> tuple[dict, dict]:
        """T1 and T3 by teacher forcing, every page at the judge's hole: the writer's judge row. Levels finer
        than a lesson reads are judged when they are asked for (full inputs)."""
        model.eval()
        full = len(which) > self.up if full is None else full
        parts = []
        for s in range(0, len(pages_np), batch):
            sl = slice(s, s + batch)
            inp = self.inputs(codes[sl], pages_np[sl], [JUDGE_HOLE] * len(pages_np[sl]), full=full)
            parts.append(PD.forced_readings(model, inp, self.teacher_of(codes[sl], full), which, top=self.top))
        r = {k: torch.cat([p[k] for p in parts]) for k in ("ce", "hits", "units", "hard", "hard_n")}
        r["which"] = list(which)
        return PD.readings(which, r, self.baseline, self.levels, TAUGHT, PD.MARK), r

    def by_language(self, r: dict) -> dict:
        which = r["which"]
        c32, band = which.index(PD.MARK), [which.index(k) for k in TAUGHT if k in which]
        out = {}
        for lang in sorted(set(self.judge_langs)):
            rows = [i for i, g in enumerate(self.judge_langs) if g == lang]
            out[lang] = {"level32_pct": round(100.0 * float(r["hits"][rows, c32].sum()) / max(1, int(r["units"][rows, c32].sum())), 2),
                         "band_ce": round(float(r["ce"][rows][:, band].nan_to_num().mean()), 3), "pages": len(rows)}
        return out

    @torch.no_grad()
    def free_write(self, model) -> dict:
        """T4, the writer's own free writing: levels 28 to 40, the predictor's own codes on the hole's units feed the
        next level, the hole is read out and its tokens counted. Every second judge page, four at a time."""
        model.eval()
        pick = slice(None, None, 2)
        pages, codes = self.judge_pages[pick], self.codes_eval[torch.as_tensor(self.judge_eval_pos, device=self.dev)][pick]
        right, units = [0] * len(TAUGHT), [0] * len(TAUGHT)
        own, teach = [], []
        for s in range(0, len(pages), 4):
            sl = slice(s, s + 4)
            teacher = self.teacher_of(codes[sl])
            out = PD.walk(model, self.vq, self.inputs(codes[sl], pages[sl], [JUDGE_HOLE] * len(pages[sl])), teacher, TAUGHT)
            truth = torch.as_tensor(np.asarray(pages[sl], dtype=np.int64), device=self.dev)
            with autocast_ctx(self.dev, self.amp):
                o, t = PD.free_tokens(self.rel.model, out["z_hat"], P1.cum_latent(self.vq, teacher, TAUGHT[-1]), truth, JUDGE_HOLE)
            own += o.tolist()
            teach += t.tolist()
            right = [a + int(b) for a, b in zip(right, out["right"], strict=True)]
            units = [a + int(b) for a, b in zip(units, out["units"], strict=True)]
        return {"own": own, "teacher": teach, "right": right, "units": units}

    def exam(self, model, full: bool = True) -> dict:
        """The whole exam. `full`: with the free writing, the 240 held-out pages and the 240 training pages."""
        t = time.time()
        which = list(range(1, len(self.levels) + 1))
        row, r = self.forced(model, self.judge_pages, self.codes_eval[torch.as_tensor(self.judge_eval_pos, device=self.dev)], which)
        res = {"row": {k: v for k, v in row.items() if k != "gain_pages"}, **exam_marks(row, r), "by_lang": self.by_language(r)}
        if full:
            n = len(self.held_idx)
            held, _ = self.forced(model, self.pages_held, self.codes_held, list(TAUGHT))
            seen, _ = self.forced(model, self.pages_train[:n], self.codes_train[:n], list(TAUGHT))
            res["held240"] = {k: v for k, v in held.items() if k != "gain_pages"}
            res["held240"]["gain"] = PD.spread(held["gain_pages"])
            res["train240"] = {k: v for k, v in seen.items() if k != "gain_pages"}
            res["memorise_gap"] = memorise_gap(self.baseline, seen, held)
            res["free"] = exam_marks(row, r, self.free_write(model))["free"]
        res["seconds"] = round(time.time() - t, 1)
        return res

    def rung_zero(self, model) -> dict:
        """The floor, measured: the same network with every learned part zeroed but the frequency bias (predictor.
        to_frequency_head), judged like any rung, and cross-checked against what the banks alone say it must
        score (predictor.floor_gain_expected). On this yardstick the floor is NOT 0: codes the reference pages
        never showed are charged 20.7 nats each by the floor's own smoothing. Its level 32 is the floor itself."""
        m = copy.deepcopy(model)
        ref = self.codes_eval[torch.as_tensor(self.teach_idx, device=self.dev)]
        judged = self.codes_eval[torch.as_tensor(self.judge_eval_pos, device=self.dev)]
        PD.to_frequency_head(m, ref, self.levels)
        row, _ = self.forced(m, self.judge_pages, judged, list(range(1, len(self.levels) + 1)))
        out = {k: v for k, v in row.items() if k != "gain_pages"}
        out["expected"] = PD.floor_gain_expected(ref.cpu(), judged.cpu(), self.levels, JUDGE_HOLE, FRAME, TAUGHT, self.n_codes)
        return out

    def crossed(self, model, step: int, cut: int, window: list, t_start: float, pace: float | None, log: Log) -> float | None:
        """What happens on a boundary: a row, the pace at step 100, the budget cut, an exam."""
        if step % self.a.row_every == 0 and window:
            log.row({"step": step, "loss": sum(w[0] for w in window) / len(window),
                     "right_pct": 100.0 * sum(w[1] for w in window) / max(1, sum(w[2] for w in window)),
                     "s_per_step": None if pace is None else round(pace, 4), "gpu": gpu_state(),
                     "elapsed_s": round(time.time() - t_start, 1)})
            window.clear()
        if step == 100:
            pace = (time.time() - t_start) / step
            gateway(f"pace measured over 100 steps: {pace:.3f} s a step", run=self.run)
        wanted = pace is not None and self.a.budget_minutes > 0 and step % self.a.row_every == 0
        fit = fit_steps(pace, self.a.budget_minutes * 60.0, cut) if wanted else cut
        if fit < cut:
            gateway(f"STEPS CUT to {fit}: the budget is {self.a.budget_minutes:g} minutes and the pace {pace:.3f} s a step", run=self.run)
            cut = fit
        if step % self.a.judge_every == 0 or step == cut:
            rec = {"step": step, **self.exam(model, full=False)}
            log.exam(rec)
            gateway(f"exam at step {step}: gain {rec['row']['gain']} (writer {WRITER['gain']}), level 32 "
                    f"{rec['row']['level32_pct']} (writer {WRITER['level32']}, floor {rec['row']['floor32']})", run=self.run)
        return pace, cut

    def train(self, model, opt, steps: int, log: Log) -> dict:
        """Steps 1 to steps, or fewer when the budget cuts them: a lesson plan a step, every level of the band
        taught in it. The learning rate's fall is scaled to the steps that will run."""
        start = time.time()
        rec = {"step": 0, **self.exam(model, full=False)}
        log.exam(rec)
        gateway(f"before the first step: gain {rec['row']['gain']}, level 32 {rec['row']['level32_pct']} "
                f"(floor {rec['row']['floor32']})", run=self.run)
        window, pace, cut = [], None, steps
        for step in range(1, steps + 1):
            if step > cut:
                break
            plan = lesson_plan(self.a.seed, step, len(self.pages_train), self.a.pages)
            loss, info = self.step(model, opt, plan, lr_at(step, self.a.warmup, self.a.lr, cut))
            window.append((loss, info["right"], info["units"]))
            pace, cut = self.crossed(model, step, cut, window, start, pace, log)
        return {"steps_run": min(step, cut), "pace_s_per_step": None if pace is None else round(pace, 4)}


def band_ce(baseline: dict, row: dict) -> float:
    """A judge row's mean cross-entropy over the taught band, nats a unit: the reference entropy of a level less
    the level's gain (predictor.readings keeps the gain, not the entropy)."""
    ent = baseline["level_entropy"]
    return float(np.mean([float(ent[k - 1]) - float(row["level_gain"][k - 1]) for k in TAUGHT]))


def memorise_gap(baseline: dict, seen: dict, held: dict) -> float:
    """Nats a held-out page costs more than a trained page over the taught band: 0 is nothing memorised."""
    return round(band_ce(baseline, held) - band_ce(baseline, seen), 4)


def open_mlflow(a, spec: dict, S: Ladder):
    """MLflow for a long run (the owner's rule), the writer's own store and a new experiment."""
    import mlflow

    from src.tracking import git_sha
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'runs' / 'mlflow.db'}")
    mlflow.set_experiment(EXPERIMENT)
    run = mlflow.start_run(run_name=f"predictor.rung{a.rung}.{spec['ffn']}")
    mlflow.log_params({"rung": a.rung, **spec, "lr": a.lr, "warmup": a.warmup, "seed": a.seed, "pages": a.pages,
                       "n_pages": a.n_pages, "release_sha256": S.rel.sha256, "git": git_sha(),
                       "contract": "docs/design/PREDICTOR_LADDER_PLAN_2026-12-11.md"})
    (S.out / "mlflow_run.json").write_text(json.dumps({"run_id": run.info.run_id, "experiment": EXPERIMENT}))
    return mlflow, run


def exam_marks(row: dict, r: dict, fw: dict | None = None) -> dict:
    """The three marks of one exam, in the WRITER'S units: the gain in nats, level 32 and the free writing in
    PERCENT (codes right, tokens right), each with its spread over pages (predictor.spread). The plan's bars
    (50.89 + 15, 21.19 + 10) are in these units; a fraction here would make no reading ever fire."""
    c = r["which"].index(PD.MARK)
    out = {"gain": PD.spread(row["gain_pages"]),
           "l32": PD.spread(100.0 * r["hits"][:, c].float() / r["units"][:, c].clamp(min=1))}
    if fw is None:
        return out
    return {**out, "free": {**PD.spread(100.0 * torch.as_tensor(fw["own"], dtype=torch.float32)),
                            "teacher": PD.spread(100.0 * torch.as_tensor(fw["teacher"], dtype=torch.float32)),
                            "pages": len(fw["own"]),
                            "codes_right_pct": round(100.0 * sum(fw["right"]) / max(1, sum(fw["units"])), 3),
                            "level_codes_right_pct": [round(100.0 * a / max(1, b), 2) for a, b in zip(fw["right"], fw["units"], strict=True)]}}


def final_marks(final: dict) -> dict:
    """The three marks an exam is read by, each with its spread (no free writing: the bars cannot be reached)."""
    empty = {"low": -1.0, "mean": -1.0, "high": -1.0, "n": 0}
    return {"gain": final["gain"], "l32": final["l32"], "free": final.get("free") or empty}


def log_mlflow(mlflow, marks: dict, rows: list, steps: int, summary_file: Path) -> None:
    """A long run's marks to MLflow: the exam's three, the last training loss when a row exists, the summary."""
    if mlflow is None:
        return
    mlflow.log_metrics({"gain48": marks["gain"]["mean"], "level32_pct": marks["l32"]["mean"],
                        "free_own_tokens": marks["free"]["mean"]}, step=steps)
    if rows:
        mlflow.log_metric("last_train_loss", rows[-1]["loss"], step=steps)
    mlflow.log_artifact(str(summary_file))
    mlflow.end_run()


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    if a.smoke:     # a fast learner for the smoke only: 30 steps must show that a step teaches
        a.n_pages, a.steps, a.judge_every, a.row_every, a.mlflow, a.budget_minutes = 256, 30, 30, 10, False, 0.0
        a.warmup, a.lr = 5, 2e-3
    t0 = time.time()
    S = Ladder(a)
    spec = rung_of(a)
    torch.manual_seed(a.seed)
    model = PD.CodePredictor(S.levels, S.n_codes, [e.weight for e in S.vq.embeddings], width=spec["width"],
                             layers=spec["layers"], heads=spec["heads"], ffn=spec["ffn"]).to(S.dev)
    gateway(f"rung {a.rung} starts: {spec}, {model.n_parameters():,} parameters, {len(S.pages_train)} training "
            f"pages, {len(S.pages_held)} held out, {len(S.judge_pages)} judge pages, release {(S.rel.sha256 or 'noverify')[:12]}",
            run=S.run)
    log = Log(S.out)
    floor = S.rung_zero(model)
    said = floor["expected"]
    if abs(floor["gain"] - said["gain"]) > 0.02:
        raise SystemExit(f"the floor scores {floor['gain']} and the banks alone say {said['gain']}: the head is not the floor")
    gateway(f"rung 0, the floor measured: gain {floor['gain']} (the banks alone say {said['gain']}; {said['unseen_cost']} of it "
            f"is the cost of codes the reference pages never showed; a fair guesser reads {said['fair_gain']}), level 32 "
            f"{floor['level32_pct']} against its floor {floor['floor32']}", run=S.run)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
    ml = open_mlflow(a, spec, S) if a.mlflow else (None, None)
    try:
        ran = S.train(model, opt, spec["steps"], log)
        final = {"step": ran["steps_run"], **S.exam(model, full=not a.smoke)}
    except KeyboardInterrupt:
        gateway("STOPPED by a signal: nothing of this rung counts as a reading", run=S.run)
        return 1
    marks = final_marks(final)
    verdict = ["smoke: no reading"] if a.smoke else exam_verdict(marks)
    curve = [{"step": e["step"], "gain": e["row"]["gain"], "level32_pct": e["row"]["level32_pct"]}
             for e in (json.loads(line) for line in log.exams.read_text().splitlines())]
    rows = [json.loads(line) for line in log.rows.read_text().splitlines()]
    if len(rows) < 2 or not rows[-1]["loss"] < rows[0]["loss"] - 0.05:
        raise SystemExit(f"the training loss did not fall from the first row ({rows[0]['loss'] if rows else None}) to the "
                         f"last ({rows[-1]['loss'] if rows else None}): this rung taught nothing and is no reading")
    summary = plain({"rung": a.rung, "spec": spec, "parameters": model.n_parameters(), "steps_run": ran["steps_run"],
                     "pace_s_per_step": ran["pace_s_per_step"], "seconds": round(time.time() - t0, 1), "writer": WRITER,
                     "rung0": floor, "exam48": {k: final[k] for k in ("row", "gain", "l32", "by_lang")},
                     "free": final.get("free"), "held240": final.get("held240"), "train240": final.get("train240"),
                     "memorise_gap": final.get("memorise_gap"), "verdict": verdict, "curve": curve,
                     "last_train_loss": rows[-1]["loss"] if rows else None, "rows": rows,
                     "baseline": S.baseline, "args": vars(a)})
    (S.out / "exam_final.json").write_text(json.dumps(plain(final), indent=1))
    (S.out / "summary.json").write_text(json.dumps(summary, indent=1))
    if not a.smoke:
        torch.save(model.state_dict(), S.out / "model.pt")
    log_mlflow(ml[0], marks, rows, ran["steps_run"], S.out / "summary.json")
    free = marks["free"]
    held = (final.get("held240") or {"gain": {"mean": None}})["gain"]["mean"]
    gateway(f"rung {a.rung} DONE, {ran['steps_run']} steps in {(time.time() - t0) / 60:.1f} min: gain "
            f"{marks['gain']['mean']} (writer {WRITER['gain']}), level 32 {marks['l32']['mean']} "
            f"(writer {WRITER['level32']}, floor {final['row']['floor32']}), free writing {free['mean']} "
            f"(writer {WRITER['free']}, teacher {WRITER['teacher_free']}), held-out gain {held}; reading {verdict}",
            run=S.run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
