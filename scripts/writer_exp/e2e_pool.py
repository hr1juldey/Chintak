"""What a coding agent eats, as lessons: the write feed's own forms from the edit rows on disk, a fixed pool and an
exam held apart (docs/design/E2E_NO_HELP_PLAN_2026-12-12.md, section 3).

THE FORMS are the feed's (feed_lessons.LessonMaker makes every lesson; this module never builds one itself):
  F1  a plain hole in a page of the stack. No instruction.
  F2  a function broken by one recorded mutation; the body sees the broken function and the instruction.
  F3  the old text of the changed region and the instruction; the answer is the new region.
  F4  the instruction alone; the answer is the first tokens of the new code.
From pages come F1 and F2 (half each), from edit rows F3 and F4 (half each): the shares of the feed's R4.
No disturbances here (B1): every instruction is the true one, no noisy code.

THE ROWS are read where they lie (data/stack_v2_write/transit_edits) through feed_sources' own readers: no thread,
no copy, nothing released (a release deletes a file, and these files are the only copies left). A language's rows of
a source form ONE sequence: its datasets woven in turn until the shorter ones run out. The FRONT of the sequence
teaches, the TAIL of every dataset judges, and they never meet.

A lesson that does not fit is counted by its reason and never taught: the maker's own reason, a hole longer than the
card's pass allows, a frame longer than a page.

The codebook's codes of every frame are made once and kept with the pool (`Pool`).
"""
from __future__ import annotations

import itertools
import random
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from scripts.writer_exp import feed_sources as SRC
from scripts.writer_exp import feed_types as FT

VERSION = 2                 # 2: a synthetic row counts for a language only when its own prompt names it; F2 on every judge page
MAX_HOLE = 256                  # a hole longer than this is left out: the pass that keeps a gradient must fit the card
JUDGE_HOLE = 64                 # the exam's F3 and F4 lessons: the first 64 tokens of the new code
EXAM_F2_EVERY = 1               # the exam's F2 lessons: every judge page (a page with no function gives none)
EDIT_SOURCES = ("synthetic", "real")
CHUNK = 256                     # positions of a sequence read at a time
TRIES = 200                     # rows looked at, at most, for one lesson of a form
FILES = (".parquet", ".arrow")


@dataclass(frozen=True)
class Item:
    """One lesson. `ctx`: what the body sees (tokens, with the instruction lines in front when there is one).
    `page`: the answer frame (tokens, at most a page). `span`: the hole [a, b) in it.
    A lesson on a page of the stack names its page (`page_no`) and its bank ("pool" teaches, "judge" exams) and takes
    that page's own codes."""
    form: str
    lang: str
    source: str
    rid: str
    ctx: np.ndarray
    page: np.ndarray
    span: tuple
    instruction: str
    judge: bool
    page_no: int | None = None
    bank: str = ""

    @property
    def hole(self) -> int:
        return int(self.span[1]) - int(self.span[0])


# ---- reading the rows ------------------------------------------------------------------------------------

def row_of(source: str, spec: dict, lang: str, raw: dict) -> FT.Row:
    """A raw row as the feed's Row, as feed_sources.Reader.row_of builds it (the same id from the same place)."""
    base = {"rid": f"{source}|{lang}|{spec['repo'].replace('/', '--')}/{raw['file']}|{raw['row']}", "lang": lang,
                "source": source, "pass_no": 1}
    if spec["kind"] == "arrow":
        instruction, old, new = SRC.split_nextcoder(raw["old"], raw["new"])
        return FT.Row(instruction=instruction, old_code=old, new_code=new, **base)
    return FT.Row(new_code=raw["new"], old_code=raw["old"], instruction=raw["instr"], **base)


def _parquet_files(base: Path, names: list, spec: dict, lang: str) -> list:
    out = [(base / n, np.asarray(SRC.language_rows(base / n, spec["lang"], lang), dtype=np.int64)) for n in names]
    mine = [(p, idx) for p, idx in out if len(idx)]
    if not mine:
        raise FileNotFoundError(f"no row of {lang} under {base}")
    return mine


def _arrow_files(base: Path, names: list, spec: dict, lang: str) -> list:
    pinned = SRC.LANG_FILES.get(spec["repo"], {}).get(lang)
    if pinned is not None and pinned not in names:
        raise FileNotFoundError(f"the file pinned for {lang} in {spec['repo']} is not under {base}: {pinned}")
    want = [pinned] if pinned is not None else names
    keep = [n for n in want if SRC.arrow_head_language(base / n) == lang]
    if not keep:
        raise FileNotFoundError(f"no file of {spec['repo']} under {base} holds {lang} code")
    return [(base / n, np.arange(_n_rows(base / n))) for n in keep]


def files_of(root, spec: dict, lang: str) -> list:
    """[(path, the language's rows in it)] of one dataset for one language, in the feed's file order. An arrow file
    is NAMED by the fence of its first prompt (or pinned a language): deeper rows may be other languages, which
    EditRows passes over (measured 12 Dec 13:44: the file named python holds 26,090 Python rows, then 19,194 Rust,
    then 18,237 of other languages)."""
    base = Path(root) / spec["repo"].replace("/", "--") / spec["folder"]
    names = sorted(p.name for p in base.iterdir() if p.suffix in FILES) if base.exists() else []
    if spec["kind"] == "arrow":
        return _arrow_files(base, names, spec, lang)
    return _parquet_files(base, names, spec, lang)


def _n_rows(path: Path) -> int:
    return sum(b.num_rows for b in SRC.arrow_batches(path))


def locate(files: list, first: int, count: int) -> list:
    """Where rows `first` to `first + count` of a language lie in a dataset: [(path, its rows in that file)], in order."""
    out, g = [], int(first)
    for path, idx in files:
        lo, hi = max(int(first), g), min(int(first) + int(count), g + len(idx))
        if lo < hi:
            out.append((path, idx[lo - g:hi - g].tolist()))
        g += len(idx)
    return out


def read_file(path: Path, spec: dict, rows: list) -> list[dict]:
    """Some rows of one file, raw, as the feed's Reader._read_rows hands them: old, new, the instruction or "", the
    file's name, the row. The rows need not be neighbours (an arrow file is read over their span and picked)."""
    if spec["kind"] == "arrow":
        raw = SRC.arrow_rows(path, rows[0], rows[-1] - rows[0] + 1)
        return [{"old": raw[r - rows[0]]["prompt"], "new": raw[r - rows[0]]["completion"], "instr": "", "file": path.name, "row": r} for r in rows]
    got = SRC.read_parquet_rows(path, rows, [spec["new"], spec["old"], spec["instr"]])
    return [{"old": r[spec["old"]] or "", "new": r[spec["new"]] or "", "instr": r[spec["instr"]] or "", "file": path.name, "row": w}
            for r, w in zip(got, rows, strict=True)]


def raw_rows(root, spec: dict, lang: str, first: int, count: int) -> list[dict]:
    """Raw rows `first` to `first + count` of a language in a dataset, in file order."""
    return [raw for path, rows in locate(files_of(root, spec, lang), first, count) for raw in read_file(path, spec, rows)]


def of_language(spec: dict, lang: str, raw: dict) -> bool:
    """Whether a raw row is of the language it was asked for. The real datasets say so in a column. A synthetic
    (arrow) row says so in its own prompt, by the feed's reading (feed_sources.fence_language)."""
    return spec["kind"] != "arrow" or SRC.fence_language(raw["old"]) == lang


class EditRows:
    """The edit rows of the store on disk. A language's rows of a source form one sequence (its datasets woven in
    turn). The front of the sequence teaches (`take`), the tail of every dataset judges (`last`), and `apart` says
    whether the ids of the two still meet nowhere. A synthetic row of another language is passed over, wherever it
    sits, and counted in `other`."""

    def __init__(self, root, repositories=None):
        self.root, self.repositories = Path(root), repositories or SRC.REPOSITORIES
        self._files: dict = {}
        self._flat: dict = {}         # (source, lang) -> (the dataset of each position, the row in that dataset, reserved?)
        self.front: dict = {}         # (source, lang) -> positions read so far from the front
        self.waiting: dict = {}       # (source, lang) -> [(position, Row)] read and not yet handed out
        self.given: dict = {}         # (source, lang) -> the ids handed out (the pool's)
        self.kept: dict = {}          # (source, lang) -> the ids kept for the exam
        self.other: dict = {}         # (source, lang) -> the positions of another language, passed over (each counted once)

    def files(self, source: str, lang: str) -> list:
        """[(spec, path, the language's rows in the path)] of a source, its datasets in turn. Listed once."""
        if (source, lang) not in self._files:
            self._files[(source, lang)] = [(spec, path, idx) for spec in self.repositories[source]
                                           for path, idx in files_of(self.root, spec, lang)]
        return self._files[(source, lang)]

    def flat(self, source: str, lang: str) -> tuple:
        """(dataset [N], row in that dataset [N], reserved [N]) of a language's sequence in a source: the datasets
        woven in turn until the shorter ones run out. Made once."""
        if (source, lang) not in self._flat:
            files = self.files(source, lang)
            turns = list(itertools.zip_longest(*[range(len(idx)) for _, _, idx in files]))
            ds = np.array([d for turn in turns for d in range(len(files)) if turn[d] is not None], dtype=np.int64)
            loc = np.array([turn[d] for turn in turns for d in range(len(files)) if turn[d] is not None], dtype=np.int64)
            self._flat[(source, lang)] = (ds, loc, np.zeros(len(ds), dtype=bool))
        return self._flat[(source, lang)]

    def count(self, source: str, lang: str) -> int:
        """The rows a language has in a source."""
        return len(self.flat(source, lang)[0])

    def _run(self, source: str, lang: str, start: int, stop: int) -> list:
        """The Rows at the neighbouring positions `start` to `stop` of the sequence, in that order. A dataset's rows
        of that stretch lie together in its file and are read in one go."""
        files = self.files(source, lang)
        ds, loc, _ = self.flat(source, lang)
        part = {int(d): files[d][2][loc[np.flatnonzero(ds[start:stop] == d) + start]].tolist() for d in np.unique(ds[start:stop])}
        got = {d: read_file(files[d][1], files[d][0], rows) for d, rows in part.items()}
        raws = [got[int(d)].pop(0) for d in ds[start:stop]]
        specs = [files[int(d)][0] for d in ds[start:stop]]
        self.other.setdefault((source, lang), set()).update(
            int(p) for p, spec, raw in zip(range(start, stop), specs, raws, strict=True) if not of_language(spec, lang, raw))
        return [row_of(source, spec, lang, raw) if of_language(spec, lang, raw) else None
                for spec, raw in zip(specs, raws, strict=True)]      # None: a row of another language, at its place

    def _at(self, source: str, lang: str, picks: list) -> list:
        """The Rows at the sequence's positions `picks` (sorted), in that order; None where the row is of another
        language."""
        if not picks:
            return []
        runs = np.split(np.asarray(picks, dtype=np.int64), np.flatnonzero(np.diff(picks) > 1) + 1)
        return [r for run in runs for r in self._run(source, lang, int(run[0]), int(run[-1]) + 1)]

    def _fill(self, source: str, lang: str, want: int) -> None:
        """Read the next `want` positions from the front (the exam's reserved rows, and rows of another language, are
        passed over)."""
        key = (source, lang)
        start = self.front.get(key, 0)
        stop = min(start + int(want), self.count(source, lang))
        reserved = self.flat(source, lang)[2]
        rows = self._at(source, lang, list(range(start, stop)))
        self.front[key] = stop
        self.waiting[key] = self.waiting.get(key, []) + [(p, r) for p, r in zip(range(start, stop), rows, strict=True)
                                                         if not reserved[p] and r is not None]

    def take(self, source: str, lang: str, n: int) -> list:
        """The next n rows of a language from the front of a source, its datasets in turn; fewer when it runs dry."""
        key = (source, lang)
        while len(self.waiting.get(key, [])) < n and self.front.get(key, 0) < self.count(source, lang):
            self._fill(source, lang, max(int(n), CHUNK))
        rows = self.waiting.get(key, [])
        out, self.waiting[key] = rows[:n], rows[n:]
        self.given[key] = self.given.get(key, set()) | {r.rid for _, r in out}
        return [r for _, r in out]

    def _tail(self, source: str, lang: str, d: int, per: int, reserved: np.ndarray) -> list:
        """The last `per` unreserved positions of dataset `d` whose row is of the language, read backwards in chunks."""
        ds = self.flat(source, lang)[0]
        open_ = np.flatnonzero((ds == d) & ~reserved)[::-1]
        found: list = []
        step = max(4 * per, 32)
        for s in range(0, len(open_), step):
            seen = sorted(int(p) for p in open_[s:s + step])               # the reader takes positions in order
            found += [p for p, r in zip(seen, self._at(source, lang, seen), strict=True) if r is not None][::-1]
            if len(found) >= per:
                break
        return found[:per]                                                    # the latest first

    def last(self, source: str, lang: str, n: int) -> list:
        """The last n rows of a language in a source, each dataset's own tail kept for the exam (the same number of
        rows from every dataset); they are never handed out afterwards. A row of another language is passed over."""
        key = (source, lang)
        reserved = self.flat(source, lang)[2]
        per = -(-int(n) // len(self.files(source, lang)))
        picks = sorted(p for d in range(len(self.files(source, lang))) for p in self._tail(source, lang, d, per, reserved.copy()))
        reserved[picks] = True
        rows = [r for r in self._at(source, lang, picks) if r is not None]
        self.waiting[key] = [w for w in self.waiting.get(key, []) if not reserved[w[0]]]
        self.kept[key] = self.kept.get(key, set()) | {r.rid for r in rows}
        return rows

    def apart(self) -> bool:
        """True while no id handed out was also kept for the exam."""
        return all(not (self.given.get(k, set()) & self.kept.get(k, set())) for k in set(self.given) | set(self.kept))


# ---- making the lessons -------------------------------------------------------------------------------------

def page_row(tokens, lang: str, i: int, bank: str) -> FT.Row:
    """A page of the stack as a Row: its tokens as they are, and an id that says which page of which bank."""
    return FT.Row(rid=f"pages|{lang}|{bank}/{i}|0", lang=lang, source="pages", page_tokens=tuple(int(x) for x in tokens))


def fitted(dropped: Counter, form: str, maker, row: FT.Row, hole: int, seed: int, t: int, *, judge: bool, page_no=None,
           bank: str = "", page_len: int = FT.MAX_PAGE, max_hole: int = MAX_HOLE) -> Item | None:
    """The lesson of one row under one form, or None with the reason counted: the maker's own reason, a hole too long
    for the card (`hole_long`), a frame longer than a page (`frame_long`). The lesson's randomness is a pure function
    of (seed, t, form, row)."""
    lesson = maker.make(row, 0, hole, form, random.Random(f"{seed}|{t}|{form}|{row.rid}"))
    if not lesson.ok:
        dropped[lesson.reason] += 1
        return None
    a, b = int(lesson.span[0]), int(lesson.span[1])
    if b - a > max_hole:
        dropped["hole_long"] += 1
        return None
    if len(lesson.page) > page_len:
        dropped["frame_long"] += 1
        return None
    return Item(form, row.lang, row.source, row.rid, np.asarray(lesson.ctx, dtype=np.int32),
                np.asarray(lesson.page, dtype=np.int32), (a, b), lesson.meta.get("instruction") or row.instruction, judge,
                page_no, bank)


def next_fitting(maker, edits: EditRows, form: str, source: str, lang: str, hole: int, t: int, dropped: Counter, seed: int,
                 **kw) -> Item | None:
    """The first lesson of a form that fits among the next rows of (source, lang); None when the source runs dry."""
    for _ in range(TRIES):
        rows = edits.take(source, lang, 1)
        if not rows:
            dropped["dry"] += 1
            return None
        item = fitted(dropped, form, maker, rows[0], hole, seed, t, judge=False, **kw)
        if item is not None:
            return item
    dropped["gave_up"] += 1
    return None


def page_lessons(maker, pages: np.ndarray, page_langs: list, order: list, t: int, dropped: Counter, seed: int,
                 **kw) -> list:
    """An F1 lesson on one page and an F2 lesson on the next of `order` (from pages, F1 or F2: half each)."""
    first, second = int(order[(2 * t) % len(order)]), int(order[(2 * t + 1) % len(order)])    # the pages in turn, again when they end
    made = [fitted(dropped, form, maker, page_row(pages[i], page_langs[i], i, "pool"), FT.HOLES[(t + f) % len(FT.HOLES)], seed, t,
                   judge=False, page_no=i, bank="pool", **kw) for f, (form, i) in enumerate((("F1", first), ("F2", second)))]
    return [x for x in made if x is not None]


def edit_lessons(maker, edits: EditRows, source: str, lang: str, hole: int, t: int, dropped: Counter, seed: int, **kw) -> list:
    """An F3 lesson and an F4 lesson from the next rows of (source, lang) that fit them (from edit rows, F3 or F4)."""
    made = [next_fitting(maker, edits, form, source, lang, hole, t, dropped, seed, **kw) for form in ("F3", "F4")]
    return [x for x in made if x is not None]


def exam_lessons(maker, edits: EditRows, source: str, lang: str, n: int, dropped: Counter, seed: int, **kw) -> list:
    """The exam's F3 and F4 lessons of (source, lang): each of the last n rows gives one of each."""
    rows = edits.last(source, lang, n)
    if len(rows) < n:
        dropped["exam_short"] += n - len(rows)
    made = [fitted(dropped, form, maker, r, JUDGE_HOLE, seed, i, judge=True, **kw)
            for i, r in enumerate(rows) for form in ("F3", "F4")]
    return [x for x in made if x is not None]


def exam_page_lessons(maker, judge_pages: np.ndarray, judge_langs: list, dropped: Counter, seed: int, **kw) -> list:
    """The exam's F2 lessons: a function of every other judge page broken by one mutation, the vague instruction."""
    picked = list(range(len(judge_pages)))
    made = [fitted(dropped, "F2", maker, page_row(judge_pages[i], judge_langs[i], i, "judge"), FT.HOLES[0], seed, i, judge=True,
                   page_no=i, bank="judge", **kw) for i in picked]
    return [x for x in made if x is not None]


def make_pool(maker, pages: np.ndarray, page_langs: list, edits: EditRows, n_each: int, judge_pages: np.ndarray,
              judge_langs: list, seed: int, n_judge: int = 4, page_len: int = FT.MAX_PAGE,
              max_hole: int = MAX_HOLE) -> tuple:
    """(the pool's lessons, the exam's lessons, the count of every lesson that did not fit).
    A pure function of its arguments: the pages in a seeded order, the rows from the tails (the exam, reserved
    first) and the front (the pool). A round `t` gives: an F1 and an F2 lesson on two pages, an F3 and an F4 lesson
    on the edit rows of one language (in turn) from one source (in turn). The exam: F2 on every other judge page,
    and F3 and F4 on the last n_judge rows of every (source, language)."""
    kw = {"page_len": page_len, "max_hole": max_hole}
    if page_langs is None or len(page_langs) != len(pages) or any(x not in FT.LANGS for x in page_langs):
        raise ValueError(f"every pool page needs one of the three languages {FT.LANGS} (the feed's rules read it; a page "
                         f"called by any other name gives no F2 lesson and nothing says so): {len(page_langs)} names for "
                         f"{len(pages)} pages")
    dropped, pool, exam = Counter(), [], []
    order = list(range(len(pages)))
    random.Random(f"pages|{seed}").shuffle(order)
    langs = list(FT.LANGS)
    cells = [(s, g) for s in EDIT_SOURCES for g in langs]
    exam += exam_page_lessons(maker, judge_pages, judge_langs, dropped, seed, **kw)
    exam += [x for cell in cells for x in exam_lessons(maker, edits, cell[0], cell[1], n_judge, dropped, seed, **kw)]
    for t in range(int(n_each)):                       # the exam's rows are reserved first: the pool never looks at them
        pool += page_lessons(maker, pages, page_langs, order, t, dropped, seed, **kw)
        pool += edit_lessons(maker, edits, EDIT_SOURCES[(t // len(langs)) % len(EDIT_SOURCES)], langs[t % len(langs)],
                             FT.HOLES[(t + 1) % len(FT.HOLES)], t, dropped, seed, **kw)
    if not edits.apart():
        raise RuntimeError("an exam row is among the taught rows: the store is too small for this pool")
    passed = sum(len(v) for v in edits.other.values())        # rows of another language, passed over where they sat
    return pool, exam, {**dict(dropped), "rows_of_another_language": passed}


# ---- the codes and the pool ----------------------------------------------------------------------------------

def codes_of(items: list, encode, pad_id: int, page_len: int, banks: dict | None = None) -> torch.Tensor:
    """[N, sum(levels)] int32: the codebook's codes of every item's frame. A page item takes its page's own row from
    `banks` when its bank is given ({bank: the bank of those pages}); every other frame is encoded once through
    `encode(frames [m, page_len]) -> [m, sum(levels)]` (the exam's F3 and F4 lessons of one row share a frame)."""
    banks = banks or {}
    frames: dict = {}
    for it in items:
        if it.page_no is None or it.bank not in banks:
            frames.setdefault((it.bank, it.page_no, it.rid), it.page)
    keys = sorted(frames)
    pad = np.full(page_len, pad_id, dtype=np.int32)
    stack = np.stack([np.concatenate([np.asarray(frames[k], dtype=np.int32), pad[:page_len - len(frames[k])]]) for k in keys]) if keys else None
    got = torch.cat([torch.as_tensor(encode(stack[s:s + 64])).to(torch.int32) for s in range(0, len(stack), 64)]) if stack is not None else None
    rows = [torch.as_tensor(banks[it.bank][it.page_no]).to(torch.int32) if it.page_no is not None and it.bank in banks
            else got[keys.index((it.bank, it.page_no, it.rid))] for it in items]
    return torch.stack(rows) if rows else torch.zeros(0, 0, dtype=torch.int32)


@dataclass
class Pool:
    """The lessons of a run: the pool with the codebook's codes of every frame, and the exam's lessons apart."""

    train: list
    codes: torch.Tensor
    judge: list
    judge_codes: torch.Tensor
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        if len(self.train) != len(self.codes) or len(self.judge) != len(self.judge_codes):
            raise ValueError(f"the codes do not follow their lessons: {len(self.train)} lessons, {len(self.codes)} code rows; "
                             f"{len(self.judge)} exam lessons, {len(self.judge_codes)} code rows")

    @classmethod
    def finish(cls, train: list, judge: list, encode, pad_id: int, page_len: int, banks: dict | None = None,
               meta: dict | None = None) -> Pool:
        """The pool of lessons already made, with the codes of every frame and what did not fit."""
        return cls(train, codes_of(train, encode, pad_id, page_len, banks), judge, codes_of(judge, encode, pad_id, page_len, banks),
                   dict(meta or {}))

    def counts(self) -> dict:
        """What the pool holds, and what the exam holds: by form, by language, by source."""
        return {"forms": dict(sorted(Counter(it.form for it in self.train).items())),
                "langs": dict(sorted(Counter(it.lang for it in self.train).items())),
                "sources": dict(sorted(Counter(it.source for it in self.train).items())),
                "exam_forms": dict(sorted(Counter(it.form for it in self.judge).items())),
                "exam_langs": dict(sorted(Counter(it.lang for it in self.judge).items()))}

    def order(self, seed: int) -> np.ndarray:
        """A seeded order of the pool: the lessons are taken in it, a page a step, and again from the start when it ends."""
        return np.random.default_rng(int(seed)).permutation(len(self.train))

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        torch.save({"version": VERSION, "train": [asdict(i) for i in self.train], "codes": self.codes,
                    "judge": [asdict(i) for i in self.judge], "judge_codes": self.judge_codes, "meta": self.meta}, part)
        part.replace(path)


def load(path) -> Pool:
    """A pool as it was saved. A file of another version is refused (its layout is not this one's)."""
    body = torch.load(Path(path), map_location="cpu", weights_only=False)
    if body.get("version") != VERSION:
        raise RuntimeError(f"the pool file {path} is of version {body.get('version')}, this code reads version {VERSION}")
    return Pool([Item(**d) for d in body["train"]], body["codes"], [Item(**d) for d in body["judge"]], body["judge_codes"],
                body.get("meta") or {})


def guard_apart(pool: Pool) -> None:
    """The rule A25 for lessons: no exam lesson (by its row, or by its page) may sit in the pool. A stop, never a
    warning. (The judge pages themselves are checked against the pool pages by predictor_train.guard_never.)"""
    shared = {it.rid for it in pool.train} & {it.rid for it in pool.judge}
    pages = {(it.bank, it.page_no) for it in pool.train if it.page_no is not None} & {(it.bank, it.page_no) for it in pool.judge}
    if shared or pages:
        raise SystemExit(f"{len(shared) + len(pages)} exam lesson(s) are in the training pool: every exam number would be "
                         "worthless; the run stops here (A25)")
