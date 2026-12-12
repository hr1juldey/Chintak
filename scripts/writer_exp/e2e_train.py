"""B, the card script: the end-to-end run with nothing handed (docs/design/E2E_NO_HELP_PLAN_2026-12-12.md).

WHAT RUNS. The frozen body Qwen/Qwen2.5-Coder-1.5B with a fresh LoRA (r 64, alpha 128, as the writer of record) and
a fresh head over the codebook's codes. The lessons are what a coding agent eats (e2e_pool): the pool of F1 to F4
lessons, the exam's apart. One function is the road of both, e2e.walk.

A LESSON (nothing handed). The context is read once. The written levels under k are the model's own, each read over
the text its own codes below decode to (no gradient); at k one pass keeps its gradient and the hole's real units are
scored against the codebook's codes. The taught level cycles through the written ones: 1, 25, ..., 40.

THE EXAM (before the first lesson, every --judge-every steps, and at the end), each lesson walked once:
  A  the exam's lessons: F2 on judge pages, F3 and F4 on rows the pool never looked at.
  B  the judge pages with the judge's hole (the middle 256 of 1,024 tokens), no instruction: the record's own exam.
THE LINES beside THE ANSWER: the blind guess (the head that knows only the code frequencies), the ceiling (the
written levels' true codes), the codebook's own reading of all 48 codes of the frame, the writer of record's number.
THE NUMBER: holes filled exactly right, divided by the holes judged; tokens right; a level's own codes right.
WHAT IS WATCHED, NEVER FED BACK: what the model wrote at each level.

BEFORE THE FIRST LESSON the whole cost of the dropped levels (2 to 24) is measured again on the judge pages (the
codebook's reading of all 48 codes less its reading of the written ones); over --drop-cost-max the run stops.
A run whose training loss did not fall is no reading and does not finish as one.

The trainer never talks to the network (the owner's rule): the datasets are read from disk.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import codec_v2_data as D
from scripts.writer_exp import data as DT
from scripts.writer_exp import e2e as EE
from scripts.writer_exp import e2e_pool as EP
from scripts.writer_exp import feed_lessons as LS
from scripts.writer_exp import p1_codes as P1
from scripts.writer_exp import predictor as PD
from scripts.writer_exp import predictor_train as PT
from scripts.writer_exp import release as R
from scripts.writer_exp import targets as TG
from scripts.writer_exp.body import Body, autocast_ctx
from scripts.writer_exp.t1_think import lr_at
from scripts.writer_exp.writer_train import BODY, FRAME

READINGS = ("answer above the blind guess", "every sketch level above its floor", "a right answer")
SKETCH = (25, 32)                  # the levels of the second reading: the coarsest written sketch level and the record's own
JUDGE_BATCH = 8                    # lessons walked together at an exam
EXAM_HOLE = 256                    # exam B's hole: the middle 256 tokens of a judge page (the record's own)
N_PAGES, EVAL_PER_LANG, REF_PER_LANG = 6240, 208, 192      # as the predictor ladder: 16 judge pages and 64 reference pages a language
EXPERIMENT = "chintak.e2e"
MLFLOW_DB = ROOT / "runs" / "mlflow.db"            # the writer's own store; a test points this at its own folder


class Ml:
    """What MLflow gets as a run goes (the owner's rule: a long run is tracked live): every row and every exam at
    its own step. Sends nothing when MLflow is off."""

    def __init__(self, ml):
        self.ml = ml

    def row(self, row: dict) -> None:
        """A training row: the loss (the mean over every taught level since the row before), the own codes right, the pace."""
        if self.ml is not None:
            self.ml.log_metrics({"train_loss": float(row["loss"]), "own_codes_right_pct": float(row["right_pct"]),
                                 "s_per_step": float(row["s_per_step"])}, step=int(row["step"]))

    def exam(self, rec: dict) -> None:
        """An exam: the judge holes and the exam's lessons, the tokens right and the holes exact, each at the exam's step."""
        if self.ml is not None:
            a, b = rec["A"]["answer"], rec["B"]["answer"]
            self.ml.log_metrics({"judge_tokens_right": float(b["tokens_right"]["mean"]), "judge_holes_exact": int(b["holes_exact"]),
                                 "examA_tokens_right": float(a["tokens_right"]["mean"]), "examA_holes_exact": int(a["holes_exact"])},
                                step=int(rec["step"]))


def close_ml(ml, status: str) -> None:
    """End this process's MLflow run with how it ended. Nothing is sent when MLflow is off."""
    if ml is not None:
        ml.end_run(status)
PRED_CACHE = ROOT / "runs" / "predictor" / "cache"          # the ladder's own pages and codes, read only
CONTRACT = "docs/design/E2E_NO_HELP_PLAN_2026-12-12.md"


# ---- pure parts: functions of their arguments ------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="its own folder, runs/e2e/<name>")
    p.add_argument("--release", default=str(ROOT / "runs" / "exports" / "codebook" / "v2.0"))
    p.add_argument("--data", default=str(ROOT / "data" / "stack_v2"))
    p.add_argument("--edits", default=str(ROOT / "data" / "stack_v2_write" / "transit_edits"),
                   help="the edit rows, read where they lie (never copied, never released)")
    p.add_argument("--cache", default=str(ROOT / "runs" / "e2e" / "cache"), help="the pages and the pool, made once")
    p.add_argument("--steps", type=int, default=3600, help="optimizer steps planned (the time budget may cut them)")
    p.add_argument("--pages", type=int, default=4, help="lessons a step")
    p.add_argument("--written", default="1,25-40", help="the levels the model writes itself; the others are dropped, never handed")
    p.add_argument("--n-each", type=int, default=1500, help="rounds of the pool: a round gives an F1, an F2, an F3 and an F4 lesson")
    p.add_argument("--n-judge", type=int, default=4, help="exam rows a (source, language): the exam's F3 and F4 lessons")
    p.add_argument("--max-hole", type=int, default=EP.MAX_HOLE, help="a hole longer than this is left out of the pool")
    p.add_argument("--lr", type=float, default=1e-4, help="the LoRA's learning rate (the writer of record's)")
    p.add_argument("--new-lr", type=float, default=1e-3, help="the head's learning rate (the writer of record's)")
    p.add_argument("--warmup", type=int, default=375)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--judge-every", type=int, default=900, help="the exam every this many steps")
    p.add_argument("--row-every", type=int, default=100, help="a row in rows.jsonl every this many steps; the pace is measured at the first")
    p.add_argument("--budget-minutes", type=float, default=0.0,
                   help="cut the planned steps to this much lesson time once the pace is measured; 0 = no cut")
    p.add_argument("--drop-cost-max", type=float, default=1.0,
                   help="the stop: the dropped levels (2 to 24) cost more than this many points of tokens right")
    p.add_argument("--loss-fall", type=float, default=0.05, help="the stop: the training loss did not fall by this many nats")
    p.add_argument("--examples", type=int, default=4, help="exam lessons shown as they are in examples.txt")
    p.add_argument("--pool-k", type=int, default=0, help="the overfit check: only the first K lessons of the pool's order are taught, again and again (0: the whole pool)")
    p.add_argument("--mlflow", action="store_true", help="a long run: MLflow on (the owner's rule). Off, json files")
    p.add_argument("--smoke", action="store_true",
                   help="the whole road in 12 steps on a small pool: proves the road, reads nothing, keeps no model")
    p.add_argument("--device", default="cuda")
    p.add_argument("--r", type=int, default=64, help="the LoRA's rank (the owner: 64, fixed)")
    p.add_argument("--alpha", type=int, default=128)
    p.add_argument("--no-lora", action="store_true", help="the head alone learns (the tests)")
    p.add_argument("--markers", default="", help="prefix,suffix,middle,pad token ids (the tests); else the body tokenizer's FIM tokens")
    return p


def smoke_of(a):
    """--smoke: the whole road in 12 steps on a small pool. Proves the road; reads nothing. main() applies it BEFORE
    the release, the pages and the pool are built (so the pool is built small); run() applies it again for a caller
    that hands it --smoke directly. Applied once however many call: a second pass changes nothing."""
    if int(a.steps) < 1 or int(a.pages) < 1 or int(a.row_every) < 1 or int(a.judge_every) < 1:
        raise ValueError("--steps, --pages, --row-every and --judge-every are 1 or more")
    if int(a.pool_k) < 0:
        raise ValueError("--pool-k is 0 (the whole pool) or more")
    if a.smoke and not getattr(a, "smoked", False):
        a.steps, a.judge_every, a.row_every, a.n_each, a.n_judge, a.warmup = 12, 12, 4, 12, 1, 2
        a.lr, a.new_lr, a.mlflow, a.budget_minutes, a.examples = a.lr * 10, a.new_lr * 10, False, 0.0, 2
        a.smoked = True
    return a


def verdict(answer: dict, watched: dict, lines: dict) -> list:
    """The readings of an exam, by their letter (the plan's section 4, read by its letter):
    1  THE ANSWER's tokens right stands above the blind guess's: its LOW bound over the blind's HIGH bound.
    2  every sketch level (25 and 32) writes more of its own codes right than its frequency floor (both must be written).
    3  a right answer: more holes exact than the blind guess's."""
    out = []
    if answer["tokens_right"]["low"] > lines["blind_guess"]["high"]:
        out.append(READINGS[0])
    if all(k in watched["levels"] and watched["codes_right_pct"][watched["levels"].index(k)] > watched["floor_pct"][watched["levels"].index(k)]
           for k in SKETCH):
        out.append(READINGS[1])
    if answer["holes_exact"] > lines["blind_holes_exact"]:
        out.append(READINGS[2])
    return out


def loss_fell(rows: list, by: float = 0.05) -> bool:
    """True when the training loss fell by `by` nats from the first row to the last (two rows needed at least). A row's
    loss is the mean of its steps since the row before, over every taught level: the first row's steps against the last
    row's. (One step's loss is a few lessons at one level: two of those compared are noise. Seen 12 Dec, 14:50.)"""
    return len(rows) >= 2 and bool(rows[-1]["loss"] < rows[0]["loss"] - float(by))


def dropped_cost(lines: dict) -> float:
    """Tokens right the dropped levels carry: the codebook's reading of all 48 codes less its reading of the written ones."""
    return round(float(lines["codebook_own"]["mean"]) - float(lines["ceiling"]["mean"]), 4)


def refuse_dropped_cost(lines: dict, most: float) -> None:
    """The help clause: levels 2 to 24 are dropped because switching them off was measured cheap (0.88 points). Measured
    again here, over `most` points, the run stops: the help is no longer proven not to matter."""
    cost = dropped_cost(lines)
    if cost > float(most):
        raise SystemExit(f"the dropped levels (2 to 24) cost {cost} points of tokens right here, more than the {most} allowed: "
                         "dropping them is help that was never proven harmless; the run stops before the first lesson")


def spread_of(values) -> dict:
    """n, mean, low, high of a reading over lessons (predictor.spread; one lesson: low = high = the value; none: None)."""
    v = torch.as_tensor(values, dtype=torch.float32).reshape(-1)
    one = round(float(v[0]), 4) if v.numel() else None
    return PD.spread(v) if v.numel() >= 2 else {"n": int(v.numel()), "mean": one, "low": one, "high": one}


def group(items: list, marks: dict, attr: str, value) -> dict:
    """One group's reading: how many of its holes are exact, how many were judged, its tokens right."""
    rows = [i for i, it in enumerate(items) if getattr(it, attr) == value]
    right = marks["tokens_right"][rows]
    return {"holes_exact": int(marks["exact"][rows].sum()), "judged": len(rows),
            "tokens_right": round(100.0 * float(right.mean()), 2) if len(rows) else None}


def sketch_text(rec: dict) -> str:
    """The sketch levels as one text: a level's own codes right against its floor (None where the reading was kept for none)."""
    w = rec["A"]["watched"]
    return ", ".join(f"{k}: {w['codes_right_pct'][w['levels'].index(k)]} of 100 right against a floor of "
                     f"{w['floor_pct'][w['levels'].index(k)]}" for k in SKETCH if k in w["levels"]) or "not written"


def judge_line(rec: dict, cost: float) -> str:
    """One line a watcher can grep: THE ANSWER of both exams with its lines, the sketch, the reading."""
    a, b, lines = rec["A"]["answer"], rec["B"]["answer"], rec["A"]["lines"]
    return (f"exam at step {rec['step']}: THE ANSWER on the exam's lessons: {a['holes_exact']} of {a['judged']} holes exact, "
            f"P(right answer) {a['p_right']:.4f}, tokens right {a['tokens_right']['mean']} (blind {lines['blind_guess']['mean']}, "
            f"ceiling {lines['ceiling']['mean']}, the codebook's own {lines['codebook_own']['mean']}); on the plain judge holes: "
            f"{b['holes_exact']} of {b['judged']} exact, tokens right {b['tokens_right']['mean']} (blind "
            f"{rec['B']['lines']['blind_guess']['mean']}, writer of record {PT.WRITER['free']}); the sketch {sketch_text(rec)}; "
            f"the dropped levels cost {cost}; reading {rec['A']['verdict']}")


# ---- shapes of a batch --------------------------------------------------------------------------------------

def spans_of(items: list) -> tuple:
    """([B], [B]): each lesson's hole [a, b) in its frame."""
    return (torch.tensor([int(it.span[0]) for it in items]), torch.tensor([int(it.span[1]) for it in items]))


def truth_of(items: list) -> torch.Tensor:
    """[B, L] the truth of each hole (the frame's own tokens), right-padded with -1 to the longest (never a token)."""
    a, b = spans_of(items)
    truth = torch.full((len(items), int((b - a).max()) if len(items) else 0), -1, dtype=torch.long)
    for i, it in enumerate(items):
        truth[i, :it.hole] = torch.as_tensor(np.asarray(it.page, dtype=np.int64)[int(it.span[0]):int(it.span[1])])
    return truth


def batch_of(items: list, codes: torch.Tensor, pad_id: int) -> dict:
    """What the walk takes from a list of lessons: the padded contexts, the codebook's codes of the frames, each hole's
    place and truth."""
    ids, pad = DT.collate_contexts([np.asarray(it.ctx, dtype=np.int64) for it in items], pad_id)
    a, b = spans_of(items)
    return {"ids": ids, "pad": pad, "a": a, "b": b, "truth": truth_of(items), "codes": codes,
            "forms": [it.form for it in items], "langs": [it.lang for it in items], "rids": [it.rid for it in items]}


def plain_lessons(judge_pages: np.ndarray, judge_langs: list, hole: DT.Span, markers) -> list:
    """Exam B as lessons: every judge page with the judge's hole and no instruction (its id says which page)."""
    return [EP.Item("", lang, "pages", f"examB|{lang}|{i}|0", DT.build_context(pg, "span", markers, span=hole)[0], pg,
                    (hole.a, hole.b), "", True, i, "judge")
            for i, (pg, lang) in enumerate(zip(np.asarray(judge_pages), judge_langs, strict=True))]


def judge_hole(page_len: int) -> DT.Span:
    """Exam B's hole in a judge page: its middle 256 tokens when the page has them (384 to 640 in a page of 1,024), else
    the middle two eighths (the tests' page of 32: 12 to 20)."""
    size = min(EXAM_HOLE, page_len // 4)
    return DT.Span((page_len - size) // 2, (page_len + size) // 2)


class Pages:
    """The pages of the stack with the codebook's codes of each: the pool (F1 and F2 lessons), the judge pages, the
    reference pages (the head's start and the floors). `hole`: exam B's hole in a judge page."""

    def __init__(self, pool, bank_pool, judge_pages, bank_judge, judge_langs, ref_bank, markers, levels, n_codes,
                 page_len: int = FRAME, hole=None, pool_langs=None):
        self.pool, self.bank_pool = np.asarray(pool), bank_pool
        self.pool_langs = list(pool_langs) if pool_langs is not None else None      # a language a pool page (the feed's rules read it)
        self.judge_pages, self.bank_judge, self.judge_langs, self.ref_bank = np.asarray(judge_pages), bank_judge, list(judge_langs), ref_bank
        self.markers, self.levels, self.n_codes, self.page_len = markers, list(levels), int(n_codes), int(page_len)
        self.hole = hole or judge_hole(self.page_len)


class Encoder:
    """The release's encoder over frames already padded to a page (what e2e_pool.codes_of hands it)."""

    def __init__(self, rel, device):
        self.rel, self.dev = rel, torch.device(device)

    def __call__(self, frames) -> torch.Tensor:
        return P1.encode_bank(self.rel, np.asarray(frames, dtype=np.int64), self.dev, self.dev.type == "cuda")


class Readout:
    """The codebook's readout (CALL 2): the codes so far become the text the body reads at the next level."""

    def __init__(self, model):
        self.model = model

    def __call__(self, rows) -> torch.Tensor:
        return TG.readout_tokens(self.model, rows)


# ---- the card ------------------------------------------------------------------------------------------

class E2E:
    """One run's whole world: the body with its LoRA and head, the pages, the pool, the two exams."""

    def __init__(self, a, body=None, release=None, pages=None, pool=None, page_len: int = FRAME):
        self.a = a
        self.out = Path(a.out).resolve()
        self.run = self.out.name
        if (self.out / "summary.json").exists():
            raise SystemExit(f"{self.out} holds a finished run: nothing is written over it")
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "args.json").write_text(json.dumps(vars(a), indent=1, default=str))
        self.dev = torch.device(a.device)
        self.amp = self.dev.type == "cuda"
        self.page_len = int(page_len)
        self.rel = release if release is not None else R.load_release(a.release, verify_sha=True, device=a.device)
        self.levels = [int(x) for x in self.rel.levels]
        self.n_codes = int(self.rel.config["model"]["codes"])
        self.written = EE.check_written(EE.parse_written(a.written), len(self.levels))
        self.vq = self.rel.model.vq
        self.readout = Readout(self.rel.model)            # CALL 2: the codebook's readout
        self.markers, self.tok = markers_of(a), self.rel.tokenizer
        self.P = pages if pages is not None else load_pages(a, self.rel, self.markers)
        self.pool = pool if pool is not None else load_pool(a, self.rel, self.markers, self.P)
        self.order = self.pool.order(a.seed)
        self.order = self.order[: int(a.pool_k)] if int(a.pool_k) > 0 else self.order      # the overfit check: K lessons, again and again
        torch.manual_seed(a.seed)
        self.body = body if body is not None else load_body(a)
        self.base = self.body.m.model
        self.loras = [] if a.no_lora else inject(a, self.body.m)
        self.head = P1.CodeHead(int(self.base.get_input_embeddings().embedding_dim), self.n_codes, len(self.levels)).to(self.dev)
        self.top = P1.majority_codes(self.P.ref_bank, self.levels, self.n_codes)
        P1.init_head_bias(self.head, self.P.ref_bank, self.levels)
        self.blind = copy.deepcopy(self.head)
        EE.blind_head(self.blind, self.P.ref_bank, self.levels)
        lora_params = [q for m in self.loras for q in m.parameters() if q.requires_grad]
        self.lrs = [a.new_lr] + ([a.lr] if lora_params else [])       # a learning rate a group, in the groups' order
        self.opt = torch.optim.AdamW([{"params": list(self.head.parameters()), "lr": a.new_lr}]
                                     + ([{"params": lora_params, "lr": a.lr}] if lora_params else []),
                                     weight_decay=0.0, betas=(0.9, 0.95))
        self.items_b, self.codes_b = plain_lessons(self.P.judge_pages, self.P.judge_langs, self.P.hole, self.markers), self.P.bank_judge
        self.floor_a = self.floors_of(self.pool.judge, self.pool.judge_codes)
        self.floor_b = self.floors_of(self.items_b, self.codes_b)
        self.last_exam, self.said_exam = None, None

    def n_trainable(self) -> int:
        return sum(q.numel() for q in self.trainables())

    def trainables(self) -> list:
        return [q for g in self.opt.param_groups for q in g["params"]]

    def floors_of(self, items: list, codes: torch.Tensor) -> list:
        """A frequency floor a level for these holes: the share of their units whose codebook's code is the most frequent one."""
        a, b = spans_of(items)
        tab = EE.unit_tables(self.levels, a.to(self.dev), b.to(self.dev))
        return EE.floors(tab, TG.split_codes(torch.as_tensor(codes, device=self.dev).long(), self.levels), self.top, self.levels)

    def walk_batch(self, bt: dict, head=None, teach_at: int | None = None):
        """The walk (or, with `teach_at`, the lesson) over one batch: the context read once, then e2e.walk."""
        kv, clen, valid = EE.context(self.base, bt["ids"].to(self.dev), bt["pad"].to(self.dev), self.amp)
        teacher = TG.split_codes(bt["codes"].to(self.dev).long(), self.levels)
        args = (self.base, head if head is not None else self.head, self.readout, self.vq, kv, clen, valid,
                bt["a"].to(self.dev), bt["b"].to(self.dev), teacher, self.levels)
        if teach_at is None:
            return EE.walk(*args, self.written, truth=bt["truth"].to(self.dev), amp=self.amp)
        return EE.lesson(*args, teach_at, self.written, amp=self.amp)

    def the_answer(self, marks: dict, items: list) -> dict:
        """THE NUMBER: holes filled exactly right over the holes judged, with tokens right, the right starts, and the
        reading by form and by language."""
        if not items:
            raise SystemExit("an exam with no lesson to judge: the pool or the store is empty")
        lens = sorted(it.hole for it in items)
        return {"holes_exact": int(marks["exact"].sum()), "judged": len(items),
                "p_right": int(marks["exact"].sum()) / len(items),
                "tokens_right": spread_of(100.0 * marks["tokens_right"]),
                "right_start": {str(c): int((marks["right_start"] >= c).sum()) for c in (1, 16, 32, 64, 128, 256)},
                "by_form": {f: group(items, marks, "form", f) for f in sorted({it.form for it in items if it.form})},
                "by_lang": {g: group(items, marks, "lang", g) for g in sorted({it.lang for it in items})},
                "hole_len": {"min": lens[0], "median": lens[len(lens) // 2], "max": lens[-1]}}

    def exam_of(self, items: list, codes: torch.Tensor, floor: list, head=None) -> dict:
        """One exam on a list of lessons, each walked once with nothing handed: THE ANSWER and WATCHED. Lessons go
        through in batches sorted by form and hole length (a batch then pads little)."""
        order = sorted(range(len(items)), key=lambda i: (items[i].form, items[i].hole))
        acc, marks, keep = {}, [], []
        for s in range(0, len(order), JUDGE_BATCH):
            kept = [items[i] for i in order[s:s + JUDGE_BATCH]]
            bt = batch_of(kept, codes[order[s:s + JUDGE_BATCH]], self.markers.pad)
            out = self.walk_batch(bt, head)
            EE.watched_add(acc, out)
            marks.append(EE.answer_marks(out["tokens"], bt["truth"].to(self.dev), out["in_hole"]))
            keep.append((kept, out))
        m = {key: torch.cat([x[key] for x in marks]) for key in marks[0]}
        return {"answer": self.the_answer(m, items), "watched": EE.watched_table(acc, floor, len(items)), "keep": keep}

    def lines_of(self, items: list, codes: torch.Tensor) -> dict:
        """Two of the lines, through the same readout: the ceiling (the written levels' true codes) and the codebook's
        own reading of all 48 codes of the frame; and the writer of record's number, as it stands in the record."""
        a, b = spans_of(items)
        a, b = a.to(self.dev), b.to(self.dev)
        teacher = TG.split_codes(torch.as_tensor(codes, device=self.dev).long(), self.levels)
        truth, real = truth_of(items).to(self.dev), EE.in_hole(a, b)
        with torch.no_grad(), autocast_ctx(self.dev, self.amp):
            ceil = self.readout(EE.hole_rows(EE.latent_of(teacher, self.vq, self.written), a, b))
            book = self.readout(EE.hole_rows(TG.codes_to_z_q(self.vq, teacher, self.levels), a, b))
        return {"ceiling": spread_of(100.0 * EE.answer_marks(ceil, truth, real)["tokens_right"]),
                "codebook_own": spread_of(100.0 * EE.answer_marks(book, truth, real)["tokens_right"]),
                "writer_of_record_given_1_to_27": dict(PT.WRITER)}

    def exam_all(self, step: int) -> dict:
        """Both exams at a step, each with its lines and its reading: exam A (the exam's lessons) and exam B (the
        judge pages, the judge's hole). The blind guess is the same walk with the head that knows only the frequencies."""
        t = time.time()
        out = {"step": int(step), "taken_at": int(step)}      # the step this exam was taken at (the last one is new)
        for name, items, codes, floor in (("A", self.pool.judge, self.pool.judge_codes, self.floor_a),
                                          ("B", self.items_b, self.codes_b, self.floor_b)):
            exam = self.exam_of(items, codes, floor)
            blind = self.exam_of(items, codes, floor, head=self.blind)
            lines = {**self.lines_of(items, codes), "blind_guess": blind["answer"]["tokens_right"],
                     "blind_holes_exact": blind["answer"]["holes_exact"],
                     "blind_is_blind": bool(float(self.blind.w.weight.abs().sum()) == 0.0)}
            out[name] = {"answer": exam["answer"], "watched": exam["watched"], "lines": lines, "keep": exam["keep"],
                         "floor": [float(x) for x in floor], "verdict": verdict(exam["answer"], exam["watched"], lines)}
        out["seconds"] = round(time.time() - t, 1)
        self.last_exam = out
        return out

    def exam_row(self, rec: dict) -> dict:
        """An exam record for the files: without the walks kept for the examples."""
        return PT.plain({**{k: v for k, v in rec.items() if k not in ("A", "B")},
                         **{name: {k: v for k, v in rec[name].items() if k != "keep"} for name in ("A", "B")}})

    def lesson(self, r: int, k: int) -> tuple:
        """One lesson of the pool at level k, walked on its own (no lesson sees another's hole): (the loss, the walk).
        Nothing is handed: the written levels under k are the model's own codes over their own text."""
        return self.walk_batch(batch_of([self.pool.train[r]], self.pool.codes[[r]], self.markers.pad), teach_at=k)

    def step(self, it: int, total: int) -> dict:
        """One optimizer step: `pages` lessons in the pool's order, each at the level of its turn."""
        window = [(it - 1) * self.a.pages + j for j in range(self.a.pages)]
        rows = [int(r) for r in self.order[np.asarray(window) % len(self.order)]]
        k = self.written[(it - 1) % len(self.written)]
        for g, lr in zip(self.opt.param_groups, self.lrs, strict=True):
            g["lr"] = lr_at(it, self.a.warmup, lr, total)
        self.opt.zero_grad(set_to_none=True)
        loss, right, units, forms = 0.0, 0, 0, []
        for r in rows:
            one, out = self.lesson(r, k)
            (one / len(rows)).backward()
            hits, n = EE.hits(out, k)
            loss, right, units, forms = loss + float(one.detach()), right + hits, units + n, forms + [self.pool.train[r].form]
        norm = torch.nn.utils.clip_grad_norm_(self.trainables(), 1.0)
        self.opt.step()
        return {"step": it, "level": k, "loss": round(loss / len(rows), 4), "right_pct": round(100.0 * right / max(1, units), 2),
                "units": units, "gnorm": round(float(norm), 4), "lr": [g["lr"] for g in self.opt.param_groups], "forms": forms, "rows": rows}

    def train(self, log, t0: float, track: Ml | None = None) -> dict:
        """The planned steps (the budget may cut them once the pace is measured), a row and an exam on their turns."""
        track = track or Ml(None)
        planned, taught, peak, curve, row, forms = int(self.a.steps), 0.0, 0.0, [], {}, []
        start = [q.detach().clone() for q in self.trainables()]           # how far the weights have moved since
        since, since_n = 0.0, 0          # the steps' losses since the last row, every taught level: what a row's loss is made of
        drawn: set = set()
        it = 0
        while it < planned:
            it += 1
            t = time.time()
            row = self.step(it, planned)
            taught += time.time() - t
            drawn.update(row.pop("rows"))               # how many different lessons the run has taught so far
            row["lessons"] = len(drawn)
            forms, row["forms"] = forms + row["forms"], dict(sorted(Counter(forms + row["forms"]).items()))   # since the last row
            since, since_n = since + float(row["loss"]), since_n + 1
            row["step_loss"], row["loss_steps"] = row["loss"], since_n
            row["loss"] = round(since / since_n, 4)        # the mean over every level since the row before (one step is a few lessons at one level)
            row.update({"s_per_step": round(taught / it, 4), "elapsed_s": round(time.time() - t0, 1),
                        "gpu": gpu_state() if self.dev.type == "cuda" else {"gpu_mib": None, "gpu_c": None}})
            row["moved"] = round(sum(float((q.detach() - s).abs().sum()) for q, s in zip(self.trainables(), start, strict=True)), 6)
            peak = max(peak, torch.cuda.max_memory_allocated(self.dev) / 2 ** 30) if self.dev.type == "cuda" else peak
            if it % self.a.row_every == 0:
                log.row(row)
                track.row(row)
                forms, since, since_n = [], 0.0, 0
                say(f"step {it}: loss {row['loss']} (the mean of {row['loss_steps']} steps), own codes right {row['right_pct']} of 100 at "
                    f"level {row['level']}, {row['s_per_step']} s a step, card {row['gpu']}", self.run)
                planned = cut_steps(row["s_per_step"], self.a.budget_minutes, planned) if it == self.a.row_every else planned
            if it % self.a.judge_every == 0:
                rec = self.exam_all(it)
                log.exam(self.exam_row(rec))
                track.exam(self.exam_row(rec))
                curve.append({"step": it, "A": rec["A"]["answer"], "B": rec["B"]["answer"]})
                say(judge_line(rec, dropped_cost(rec["B"]["lines"])), self.run)
                self.said_exam = it
        return {"steps_run": it, "pace_s_per_step": row["s_per_step"], "peak_gb": round(peak, 2), "taught_s": round(taught, 1),
                "curve": curve}

    def final_exam(self, steps: int) -> dict:
        """The exam at the last step (the one taken there, when a step took it)."""
        rec = self.last_exam if self.last_exam is not None and self.last_exam["step"] == steps else self.exam_all(steps)
        return {**rec, "step": int(steps)}

    def text(self, ids) -> str:
        """Tokens as text: the release's tokenizer, or the ids themselves when there is none."""
        return self.tok.decode([int(x) for x in ids]) if self.tok is not None else " ".join(str(int(x)) for x in ids)

    def one_example(self, items: list, walk: dict, i: int) -> str:
        """One exam lesson as it is, nothing left out: what the body is given, the truth, the answer after each level."""
        it, hole = items[i], int(walk["in_hole"][i].sum())
        truth = torch.as_tensor(np.asarray(it.page, dtype=np.int64)[int(it.span[0]):int(it.span[1])]).to(walk["tokens"].device)
        right = 100.0 * float((walk["tokens"][i, :hole] == truth[:hole]).float().mean())
        lines = [f"--- LESSON {it.form}: {it.lang}, {it.source}, a hole of {hole} tokens",
                 "--- WHAT THE BODY IS GIVEN (its context, the markers as they are):", self.text(it.ctx),
                 "--- THE TRUTH (the hole's own text):", self.text(it.page[int(it.span[0]):int(it.span[1])]),
                 f"--- THE ANSWER (the readout of the model's own codes; {right:.1f} of 100 tokens right), after each written level:"]
        lines += [self.after_level(walk["text"][k][i, :hole], k) for k in self.written if k in walk["text"]]
        return "\n".join(lines)

    def after_level(self, tokens, k: int) -> str:
        """The hole's text after a written level; the tokens themselves when they decode to nothing."""
        text = self.text(tokens)
        return f"after level {k}: {text}" if text.strip() else f"after level {k}: (no text) tokens {self.text(tokens[:24])}"

    def examples(self, rec: dict, n: int) -> str:
        """Some exam lessons as they are."""
        flat = [(items, walk, i) for items, walk in rec["A"]["keep"] for i in range(len(items))][:max(0, int(n))]
        head = f"THE EXAM'S LESSONS AS THEY ARE: {len(flat)} of {rec['A']['answer']['judged']} shown, exactly as the body met them"
        return "\n\n".join([head] + [self.one_example(*p) for p in flat])


def inject(a, model):
    """The writer of record's LoRA (writer_train.build_model): r, alpha, dropout 0.05, on the transformer body.
    The adapters are born on the processor (src/lora.LoRALinear): each goes where its own base weight sits, at once
    (a body already on the card would otherwise multiply the card's states by the processor's weights)."""
    from src.lora import inject_lora
    loras = inject_lora(model, a.r, a.alpha, 0.05)
    for m in loras:
        m.to(m.base.weight.device)
    return loras


def load_body(a) -> Body:
    """The frozen body in bf16 with its LoRA. It stays in eval mode (no dropout, no gradient checkpointing): the
    context is read once into a cache and every later pass reads it, on the training road as on the exam road; the
    pass that keeps a gradient is the hole's alone, short enough to need no checkpointing."""
    body = Body.load(BODY, device=a.device, dtype=torch.bfloat16)
    body.m.config.use_cache = False
    body.m.to(a.device)
    body.m.eval()
    return body


def markers_of(a) -> DT.Markers:
    """The FIM markers: four token ids given on the command line (the tests), else the body tokenizer's own."""
    if not a.markers:
        from transformers import AutoTokenizer
        return DT.markers_from_tokenizer(AutoTokenizer.from_pretrained(BODY))
    ids = [int(x) for x in a.markers.split(",")]
    if len(ids) != 4:
        raise ValueError(f"--markers is four token ids, prefix,suffix,middle,pad; not {a.markers!r}")
    return DT.Markers(*ids)


def say(text: str, run: str) -> str:
    return PT.gateway(text, run=run)


def cut_steps(s_per_step: float, budget_minutes: float, planned: int) -> int:
    """The steps that fit the budget, never more than planned (predictor_train.fit_steps)."""
    return PT.fit_steps(s_per_step, float(budget_minutes) * 60.0, planned) if budget_minutes > 0 else planned


def gpu_state(wait: float = 3.0) -> dict:
    """The card's memory and heat, read beside the road. `nvidia-smi` hung once for 45 s under the tests (12 Dec,
    13:03) although its own timeout is 10 s: the reading is waited for `wait` seconds and no longer. A card that
    does not answer reads None and the lessons go on."""
    box: dict = {}
    reader = threading.Thread(target=lambda: box.update(PT.gpu_state()), daemon=True)
    reader.start()
    reader.join(wait)
    return {"gpu_mib": box.get("gpu_mib"), "gpu_c": box.get("gpu_c")}


def load_codes(mine: Path, theirs: Path, rel, pages: np.ndarray, dev, amp: bool) -> torch.Tensor:
    """The codebook's codes of pages [N, sum(levels)] on the device, made once and kept: ours, or the predictor
    ladder's own file of the same release (read only)."""
    f = mine if mine.exists() else theirs
    if f.exists():
        return torch.load(f, map_location=dev, weights_only=True).to(torch.int64)
    bank = P1.encode_bank(rel, pages, dev, amp)
    tmp = mine.with_suffix(".tmp.pt")
    torch.save(bank.cpu(), tmp)
    tmp.replace(mine)
    return bank


def load_pages(a, rel, markers: DT.Markers) -> Pages:
    """The pages of the stack and their codes: 6,240 pool pages, a third a language and woven (B's own cut: the
    ladder's pages are all Python), the 624 eval pages (192 reference, 16 judge a language). No eval page sits in
    the pool (A25). Made once and kept under the cache."""
    from transformers import AutoTokenizer
    dev, amp = torch.device(a.device), torch.device(a.device).type == "cuda"
    cache = Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    kept = cache / f"pages_mixed_{N_PAGES}.npz"
    if kept.exists():
        names, pool = [str(x) for x in np.load(kept)["langs"]], np.load(kept)["pages"]
    else:
        names = []
        pool = DT.stack_pages_mixed(a.data, AutoTokenizer.from_pretrained(BODY), FRAME, D.SEP_ID, N_PAGES, langs_out=names)
        np.savez(kept, pages=pool, langs=np.asarray(names))
        say(f"the pool pages are cut, a page of each language in turn, and kept as {kept.name}: {dict(Counter(names))}", "e2e")
    pages_eval, langs = DT.eval_pages_array(DT.load_eval_pages(a.data), EVAL_PER_LANG)
    name = f"codes_{(rel.sha256 or 'noverify')[:12]}_{len(pool) + len(pages_eval)}_mixed.pt"   # B's own pages, never the ladder's file
    bank = load_codes(cache / name, cache / name, rel, np.concatenate([pool, pages_eval]), dev, amp)
    return page_world(a, rel, markers, pool, names, pages_eval, langs, bank)


def page_world(a, rel, markers: DT.Markers, pool, pool_langs: list, pages_eval, langs: list, bank: torch.Tensor,
               per_lang: int = EVAL_PER_LANG, ref: int = REF_PER_LANG, page_len: int = FRAME) -> Pages:
    """The pages as the run keeps them, from what was read: the pool with its codes and a language a page, the judge
    pages (the pages of each language after the first `ref`), the reference pages (the first `ref` of a language:
    the head's start and the floors), exam B's hole. Nothing is read here."""
    dev = torch.device(a.device)
    pool, pages_eval = np.asarray(pool), np.asarray(pages_eval)
    PT.guard_never(pool, pages_eval)
    teach_idx, judge_idx = P1.split_by_language(list(langs), ref)

    def rows(idx) -> torch.Tensor:
        return bank[len(pool) + torch.as_tensor(list(idx), device=dev)]
    return Pages(pool, bank[:len(pool)], pages_eval[judge_idx], rows(judge_idx), [str(langs[i]) for i in judge_idx], rows(teach_idx),
                 markers, rel.levels, int(rel.config["model"]["codes"]), page_len, judge_hole(page_len), pool_langs=list(pool_langs))


def load_pool(a, rel, markers: DT.Markers, pages: Pages) -> EP.Pool:
    """The pool of what a coding agent eats, made once under the cache and kept with the codes of every frame."""
    f = Path(a.cache) / f"pool_v{EP.VERSION}_{a.n_each}_{a.n_judge}_{a.max_hole}_s{a.seed}.pt"
    if f.exists():
        pool = EP.load(f)
        EP.guard_apart(pool)
        return pool
    train, judge, dropped = EP.make_pool(LS.LessonMaker(rel.tokenizer, markers), pages.pool, pages.pool_langs,
                                         EP.EditRows(a.edits), a.n_each, pages.judge_pages, pages.judge_langs, a.seed,
                                         n_judge=a.n_judge, page_len=FRAME, max_hole=a.max_hole)
    pool = EP.Pool.finish(train, judge, Encoder(rel, a.device), markers.pad, FRAME,
                          {"pool": pages.bank_pool, "judge": pages.bank_judge},
                          {"dropped": dropped, "seed": a.seed, "n_each": a.n_each, "n_judge": a.n_judge, "max_hole": a.max_hole})
    pool.save(f)
    say(f"the pool is made and kept as {f.name}: {pool.counts()}; not fitted: {dropped}", "e2e")
    return pool


def open_mlflow(a, S: E2E):
    """MLflow for a long run (the owner's rule): the writer's own store, an experiment of B's own."""
    import mlflow

    from src.tracking import git_sha
    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB}")
    mlflow.set_experiment(EXPERIMENT)
    run = mlflow.start_run(run_name=f"e2e.{S.run}")
    mlflow.log_params({"out": str(S.out), "steps": a.steps, "pages": a.pages, "written": list(S.written), "lr": a.lr, "new_lr": a.new_lr,
                       "warmup": a.warmup, "seed": a.seed, "n_each": a.n_each, "n_judge": a.n_judge, "max_hole": a.max_hole,
                       "release_sha256": S.rel.sha256, "git": git_sha(), "contract": CONTRACT})
    (S.out / "mlflow_run.json").write_text(json.dumps({"run_id": run.info.run_id, "experiment": EXPERIMENT}))
    return mlflow, run


def run(a, body=None, release=None, pages=None, pool=None, page_len: int = FRAME) -> dict | None:
    """One whole run: the world, the exam before the first lesson (and the dropped levels' cost), the lessons, the
    final exam, the files. Returns the final exam; None when a signal stopped it."""
    t0 = time.time()
    a = smoke_of(a)
    S = E2E(a, body=body, release=release, pages=pages, pool=pool, page_len=page_len)
    log = PT.Log(S.out)
    EP.guard_apart(S.pool)
    say(f"B starts: {len(S.pool.train)} lessons in the pool ({S.pool.counts()['forms']}), {len(S.pool.judge)} exam lessons, "
        f"{len(S.items_b)} judge pages; written levels {list(S.written)}; {S.n_trainable():,} parameters learn; release "
        f"{(S.rel.sha256 or 'noverify')[:12]}", S.run)
    before = S.exam_all(0)
    log.exam(S.exam_row(before))
    say(judge_line(before, dropped_cost(before["B"]["lines"])), S.run)
    refuse_dropped_cost(before["B"]["lines"], a.drop_cost_max)
    ml = open_mlflow(a, S) if a.mlflow else (None, None)
    track = Ml(ml[0])
    track.exam(S.exam_row(before))
    try:
        ran = S.train(log, t0, track)
    except KeyboardInterrupt:
        say("STOPPED by a signal: nothing of this run counts as a reading", S.run)
        close_ml(ml[0], "KILLED")
        return None
    final = S.final_exam(ran["steps_run"])
    rows = [json.loads(line) for line in log.rows.read_text().splitlines()]
    (S.out / "exam_final.json").write_text(json.dumps(S.exam_row(final), indent=1))     # the exam is kept whatever the loss did
    (S.out / "examples.txt").write_text(S.examples(final, a.examples) + "\n")
    if not loss_fell(rows, a.loss_fall):
        say(f"NO READING: the training loss did not fall from the first row ({rows[0]['loss'] if rows else None}) to the last "
            f"({rows[-1]['loss'] if rows else None}) by {a.loss_fall}; the final exam is kept in exam_final.json", S.run)
        close_ml(ml[0], "FAILED")
        raise SystemExit(f"the training loss did not fall from the first row ({rows[0]['loss'] if rows else None}) to the last "
                         f"({rows[-1]['loss'] if rows else None}) by {a.loss_fall}: this run taught nothing and is no reading")
    if ran["steps_run"] % a.judge_every != 0:
        log.exam(S.exam_row(final))
        track.exam(S.exam_row(final))
    if getattr(S, "said_exam", None) != ran["steps_run"]:
        say(judge_line(final, dropped_cost(final["B"]["lines"])), S.run)
    summary = PT.plain({"written": list(S.written), "parameters": S.n_trainable(), "steps_planned": a.steps, "steps_run": ran["steps_run"],
                        "lessons": {**S.pool.counts(), "dropped": S.pool.meta.get("dropped")}, "pace_s_per_step": ran["pace_s_per_step"],
                        "peak_gb": ran["peak_gb"], "taught_s": ran["taught_s"], "seconds": round(time.time() - t0, 1),
                        "exam": S.exam_row(final), "exam_before": S.exam_row(before), "dropped_cost": dropped_cost(final["B"]["lines"]),
                        "curve": ran["curve"], "last_train_loss": rows[-1]["loss"] if rows else None, "rows": rows, "args": vars(a)})
    (S.out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    if not a.smoke:
        from src.lora import lora_state_dict
        torch.save({"schema": "e2e", "step": ran["steps_run"], "written": list(S.written), "lora": lora_state_dict(S.body.m),
                    "head": S.head.state_dict()}, S.out / "model.pt")
    if ml[0] is not None:
        for name in ("summary.json", "exam_final.json", "examples.txt", "rows.jsonl", "exams.jsonl"):
            ml[0].log_artifact(str(S.out / name))          # the run's own files: what it read and what it wrote
        ml[0].end_run()
    a, b = final["A"]["answer"], final["B"]["answer"]
    say(f"B DONE: {ran['steps_run']} steps in {(time.time() - t0) / 60:.1f} min ({ran['pace_s_per_step']} s a step, peak "
        f"{ran['peak_gb']} GB); THE NUMBER: {a['holes_exact']} of {a['judged']} holes filled exactly right, P(right answer) "
        f"{a['p_right']:.4f}, tokens right {a['tokens_right']['mean']} on the exam's lessons and {b['tokens_right']['mean']} on the "
        f"plain judge holes; reading {final['A']['verdict']}", S.run)
    return final


def main(argv=None) -> int:
    a = smoke_of(build_parser().parse_args(argv))       # the smoke's small pool, BEFORE anything is built
    markers = markers_of(a)
    rel = R.load_release(a.release, verify_sha=True, device=a.device)
    pages = load_pages(a, rel, markers)
    pool = load_pool(a, rel, markers, pages)
    return 0 if run(a, release=rel, pages=pages, pool=pool) is not None else 1


if __name__ == "__main__":
    sys.exit(main())
