"""Tests for scripts/writer_exp/e2e_pool.py: the lessons a coding agent is given, from the edit rows on disk,
made by the write feed's own LessonMaker (B: docs/design/E2E_NO_HELP_PLAN_2026-12-12.md, section 3).

The store is three tiny fake datasets in the shape tests/test_feed_sources.py writes them, read through the same
functions the feed reads with. A character tokenizer (one id a character) stands in for the body's.

Each test names the mistake it catches in its docstring: a row read otherwise than the feed reads it, a lesson that
is not the feed's own, an exam row that was also taught, a lesson that did not fit and was taught anyway, a pool
that changes between two builds, codes that belong to another frame, a file that is read back as something else."""
from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from pyarrow import ipc
from test_body_writer import LEVELS, MARKERS, PAGE, FakeCodec, FakeRelease, V
from test_feed_sources import EDIT, NEXT, RATED

from scripts.writer_exp import e2e_pool as EP
from scripts.writer_exp import feed_lessons as LS
from scripts.writer_exp import feed_sources as SRC
from scripts.writer_exp import feed_types as FT
from scripts.writer_exp import p1_codes as P1

ROOT = Path(__file__).resolve().parents[1]
REPOS = {"synthetic": [NEXT], "real": [RATED, EDIT]}
FT_LANGS = tuple(FT.LANGS)


class CharTok:
    """Printable ASCII and newline as ids 1..96 (0 is never a token); decode skips any other id (markers, pads)."""

    def encode(self, text):
        return [96 if c == "\n" else ord(c) - 31 for c in text]

    def decode(self, ids):
        return "".join("\n" if int(i) == 96 else chr(int(i) + 31) for i in ids if 1 <= int(i) <= 96)


CHAR = CharTok()


def program(i: int, changed: bool) -> str:
    """A tiny program of three lines; `changed` moves its last line by one."""
    return f"a = {i}\nb = 2\nc = x {'+' if changed else '-'} 1\n"


def fake_store(root: Path, n: int = 30, instruction: str | None = "add one to c in {i}", foreign: dict | None = None) -> Path:
    """The three datasets as the feed's tests shape them, n rows a language each. `root` is what transit_edits is.
    `foreign`: {language: the rows, by number, of its synthetic file whose own fence names another language} (the
    real store's files hold several languages; the file is named by its first row)."""
    rows = [(lang, program(i, False), program(i, True), "" if instruction is None else instruction.format(i=i))
            for lang in FT.LANGS for i in range(n)]
    for spec, columns in ((RATED, ("language", "input", "output", "instruction")),
                          (EDIT, ("lang", "old_contents", "new_contents", "subject"))):
        path = root / spec["repo"].replace("/", "--") / spec["folder"] / "train-00000-of-00001.parquet"
        path.parent.mkdir(parents=True)
        cols = list(zip(*rows, strict=True))
        pq.write_table(pa.table(dict(zip(columns, cols, strict=True))), path, row_group_size=7)
    for lang in FT.LANGS:
        path = root / NEXT["repo"].replace("/", "--") / f"{lang}.arrow"
        path.parent.mkdir(parents=True, exist_ok=True)
        head = "" if instruction is None else instruction.format(i="{i}")
        elsewhere = set((foreign or {}).get(lang, ()))
        marks = ["kotlin" if i in elsewhere else lang for i in range(n)]
        table = pa.table({"prompt": [f"{head.format(i=i)}\n```{marks[i]}\n{program(i, False)}```\n" for i in range(n)],
                          "completion": [f"```{marks[i]}\n{program(i, True)}```" for i in range(n)]})
        with pa.OSFile(str(path), "wb") as handle, ipc.new_file(handle, table.schema) as writer:
            writer.write_table(table, max_chunksize=8)
    return root


def page_text(i: int, name: str = "f") -> str:
    """A 32-token page: one Python function whose second line a mutation can reach. Thirty different pages a name."""
    return f"def {name}(x):\n  y = x {'+-*'[i % 3]} {(i // 3) % 10}\n  return y"


def tiny_pages(n: int, name: str = "f") -> np.ndarray:
    if not n:
        return np.zeros((0, PAGE), dtype=np.int32)
    return np.stack([np.asarray(CHAR.encode(page_text(i, name)), dtype=np.int32) for i in range(n)])


def encode_tiny(rel) -> callable:
    return lambda frames: P1.encode_bank(rel, np.asarray(frames, dtype=np.int64), torch.device("cpu"), False)


def tiny_world(tmp_path: Path, n_each: int = 6, n_judge: int = 1, seed: int = 0, store_rows: int = 30,
               instruction: str | None = "add one to c in {i}", max_hole: int = PAGE) -> dict:
    """The whole tiny world of a run: the store, the pages, the pool with the codebook's codes of every frame."""
    root = fake_store(tmp_path / "store", n=store_rows, instruction=instruction)
    pages, judge_pages = tiny_pages(2 * n_each + 2), tiny_pages(2 * n_judge, name="g")
    edits = EP.EditRows(root, repositories=REPOS)
    train, judge, dropped = EP.make_pool(LS.LessonMaker(CHAR, MARKERS), pages, ["python"] * len(pages), edits, n_each,
                                         judge_pages, ["python"] * len(judge_pages), seed, n_judge=n_judge, page_len=PAGE,
                                         max_hole=max_hole)
    rel = FakeRelease(FakeCodec())
    rel.config = {"model": {"codes": V}}
    pool = EP.Pool.finish(train, judge, encode_tiny(rel), MARKERS.pad, PAGE)
    return {"root": root, "pages": pages, "judge_pages": judge_pages, "train": train, "judge": judge, "dropped": dropped,
                "pool": pool, "rel": rel, "edits": edits}


def nests(path: Path) -> list[int]:
    """The line numbers of a loop inside a loop and of a branch inside a branch (an else-if chain is one branch)."""
    out = []
    for node in ast.walk(ast.parse(path.read_text())):
        kind = ast.For if isinstance(node, ast.For) else ast.While if isinstance(node, ast.While) else None
        if kind is not None:
            inner = [n.lineno for n in ast.walk(node) if isinstance(n, (ast.For, ast.While)) and n is not node]
        elif isinstance(node, ast.If):
            chain = set()
            pick = node
            while len(pick.orelse) == 1 and isinstance(pick.orelse[0], ast.If):
                pick = pick.orelse[0]
                chain.add(id(pick))
            inner = [n.lineno for n in ast.walk(node) if isinstance(n, ast.If) and n is not node and id(n) not in chain]
        else:
            continue
        out += inner
    return sorted(out)


def test_no_loop_in_a_loop_and_no_branch_in_a_branch():
    """Catches: a nested loop or branch in the pool (the owner's rule: flat code, a named function for the inner loop)."""
    assert nests(ROOT / "scripts" / "writer_exp" / "e2e_pool.py") == []


def test_rows_are_read_as_the_feed_reads_them(tmp_path):
    """Catches: a row built otherwise than the feed's Reader builds it (the id, the NextCoder split, a lost column),
    or a language's rows taken from a file of another language."""
    root = fake_store(tmp_path, n=5)
    edits = EP.EditRows(root, repositories=REPOS)
    taken = {cell: edits.take(*cell, 6) for cell in [(s, g) for s in REPOS for g in FT.LANGS]}     # the datasets come in turn
    for source, lang, spec in [(s, g, sp) for s, sps in REPOS.items() for g in FT.LANGS for sp in sps]:
        reader = SRC.Reader(None, source, spec, lang)
        name = spec["repo"].replace("/", "--") + "/"
        mine = [r for r in taken[(source, lang)] if r.rid.split("|")[2].startswith(name)][:3]
        assert [reader.row_of(r) for r in EP.raw_rows(root, spec, lang, 0, 3)] == mine
    assert edits.count("synthetic", "rust") == 5 and edits.count("real", "c") == 10
    edits = EP.EditRows(root, repositories=REPOS)             # a fresh reader: the one above already moved on
    assert [r.lang for r in edits.take("real", "python", 4)] == ["python"] * 4
    assert [r.rid.split("|")[2].split("/")[0] for r in edits.take("real", "python", 4)] == ["test--rated", "test--edit"] * 2
    first = edits.take("synthetic", "c", 2)
    assert [r.instruction for r in first] == ["add one to c in 0", "add one to c in 1"] and first[0].source == "synthetic"
    assert first[0].new_code == program(0, True) and first[0].old_code == program(0, False)


def test_the_store_is_never_written_to(tmp_path):
    """Catches: the pool copying, moving or releasing a file of the store (a release deletes the only copy)."""
    root = fake_store(tmp_path, n=4)
    before = {p: p.stat().st_size for p in sorted(root.rglob("*")) if p.is_file()}
    edits = EP.EditRows(root, repositories=REPOS)
    tiny_world_build = EP.make_pool(LS.LessonMaker(CHAR, MARKERS), tiny_pages(8), ["python"] * 8, edits, 4, tiny_pages(2, "g"),
                                    ["python", "python"], 0, n_judge=1, page_len=PAGE)
    assert tiny_world_build[0] and tiny_world_build[1]
    assert {p: p.stat().st_size for p in sorted(root.rglob("*")) if p.is_file()} == before
    assert not (tmp_path / "transit").exists()             # no copy was made anywhere


def test_each_form_is_the_feed_s_own_lesson(tmp_path):
    """Catches: a lesson of another shape than the feed's (a context without the instruction, an answer that is not
    the hole of its own frame), or a form missing from the pool."""
    w = tiny_world(tmp_path)
    kinds = Counter(it.form for it in w["train"])
    assert kinds["F1"] == 6 and 1 <= kinds["F2"] <= 6 and kinds["F3"] >= 4 and kinds["F4"] >= 4
    assert {it.source for it in w["train"] if it.form in ("F3", "F4")} == {"synthetic", "real"}
    assert {it.lang for it in w["train"] if it.form in ("F3", "F4")} == set(FT.LANGS)
    for it in w["train"] + w["judge"]:
        text = CHAR.decode(it.ctx)
        a, b = it.span
        assert 0 <= a < b <= len(it.page) and it.ctx.dtype == np.int32
        if it.form == "F1":
            assert "INSTRUCTION" not in text and it.instruction == ""
        else:
            assert text.startswith("INSTRUCTION: " if it.form == "F4" else "BEFORE:\n"), text
            assert ("INSTRUCTION: " + it.instruction) in text
        if it.form == "F2":
            assert it.instruction == FT.VAGUE and CHAR.decode(it.page[a:b]).strip().startswith(("y = ", "return", "pass"))
        if it.form == "F4":
            assert CHAR.decode(it.page[a:b]).startswith("a = ") and text.count("BEFORE") == 0


def test_the_exam_shares_nothing_with_the_pool(tmp_path):
    """Catches: an exam row or page that was also taught (every exam number would be worthless), or exam rows that
    do not lie after the taught ones in the file."""
    w = tiny_world(tmp_path, n_each=12)
    taught_rows = [it.rid for it in w["train"]]
    exam_rows = [it.rid for it in w["judge"]]
    assert exam_rows and not set(taught_rows) & set(exam_rows)
    assert not {(it.bank, it.page_no) for it in w["train"] if it.page_no is not None} & {(it.bank, it.page_no) for it in w["judge"] if it.page_no is not None}
    by_cell: dict = {}
    for it in w["train"] + w["judge"]:
        if it.form in ("F3", "F4"):
            source, lang, where, row = it.rid.split("|")
            by_cell.setdefault((source, lang, where), {"train": [], "judge": []})["judge" if it.judge else "train"].append(int(row))
    assert by_cell and all(max(c["train"]) < min(c["judge"]) for c in by_cell.values())
    assert w["edits"].apart() and all(it.judge for it in w["judge"]) and not any(it.judge for it in w["train"])
    forms = Counter(it.form for it in w["judge"])
    assert forms["F2"] == len(w["judge_pages"]) and forms["F3"] == forms["F4"] == len(FT.LANGS) * (1 + len(REPOS["real"])) * 1
    small = tiny_world(tmp_path / "small", n_each=12, store_rows=6)      # a store the pool could drink dry
    assert small["edits"].apart() and small["judge"]
    assert not {it.rid for it in small["train"]} & {it.rid for it in small["judge"]}


def test_a_lesson_that_does_not_fit_is_counted_and_never_taught(tmp_path):
    """Catches: a lesson taught although its row had no instruction, its hole was too long for the card, or its frame
    was longer than a page; and a drop that left no count."""
    blank = tiny_world(tmp_path / "a", instruction=None)
    assert not [it for it in blank["train"] + blank["judge"] if it.form in ("F3", "F4")]
    assert blank["dropped"]["no_change"] > 0 and blank["dropped"].get("page_short", 0) >= 0
    w = tiny_world(tmp_path / "b", n_judge=1, max_hole=16)   # a whole 32-token page is more hole than the card allows
    assert w["dropped"]["hole_long"] > 0 and not [it for it in w["train"] if it.form in ("F1", "F4")]
    assert all(it.span[1] - it.span[0] <= 16 for it in w["train"] + w["judge"])
    big = FT.Row(rid="real|python|m/0", lang="python", source="real", new_code="z = 1\n" * 20, old_code="q = 1\n",
                 instruction="write it")
    one, _, _dropped = EP.make_pool(LS.LessonMaker(CHAR, MARKERS), tiny_pages(2), ["python"] * 2, w["edits"], 0,
                                   tiny_pages(0, "g"), [], 0, n_judge=0, page_len=PAGE)
    assert one == []
    it = EP.fitted(Counter(), "F3", LS.LessonMaker(CHAR, MARKERS), big, 64, 0, 0, judge=False, page_len=PAGE)
    assert it is None


def test_the_pool_is_a_pure_function_of_its_seed(tmp_path):
    """Catches: two builds of one seed giving different lessons, or a seed that changes nothing."""
    keys = lambda w: [(it.form, it.rid, it.span) for it in w["train"] + w["judge"]]
    a, b, c = (tiny_world(tmp_path / f"store{i}", seed=s) for i, s in enumerate((0, 0, 1)))
    assert keys(a) == keys(b) and keys(a) != keys(c)


def test_a_synthetic_row_of_another_language_is_passed_over(tmp_path):
    """Catches: a synthetic row taken for the language its FILE is named by. Measured 12 Dec 13:44: the file named
    python holds 26,090 Python rows, then 19,194 Rust, then 18,237 of other languages, and the feed names a file by
    its first row. An exam cut from that file's tail would be Kotlin lessons called Python."""
    root = fake_store(tmp_path, n=30, foreign={"python": [3, 28, 29]})
    edits = EP.EditRows(root, repositories=REPOS)
    rows = edits.last("synthetic", "python", 2)
    assert [r.rid.rsplit("|", 1)[1] for r in rows] == ["26", "27"], "the exam takes the last rows that ARE Python"
    got = [r.rid.rsplit("|", 1)[1] for r in edits.take("synthetic", "python", 30)]
    assert got == [str(i) for i in range(26) if i != 3], "the pool never hands out a row of another language, front or tail"
    assert edits.apart() and {k: len(v) for k, v in edits.other.items()} == {("synthetic", "python"): 3}
    fresh = EP.EditRows(root, repositories=REPOS)
    exam = EP.exam_lessons(LS.LessonMaker(CHAR, MARKERS), fresh, "synthetic", "python", 1, Counter(), 0, page_len=PAGE, max_hole=PAGE)
    assert {it.rid.rsplit("|", 1)[1] for it in exam} == {"27"} and {it.form for it in exam} == {"F3", "F4"}
    real = EP.EditRows(root, repositories=REPOS)
    assert len(real.last("real", "rust", 4)) == 4 and not any(real.other.values()), "the real datasets say their language in a column"


def test_the_exam_s_rows_come_from_the_tail_of_a_long_store(tmp_path):
    """Catches: the exam's rows taken from the front, where the pool teaches. A store longer than one read (32 rows):
    in a 30-row store the front and the tail are the same rows, and the break cannot be seen."""
    edits = EP.EditRows(fake_store(tmp_path, n=80), repositories=REPOS)
    assert [r.rid.rsplit("|", 1)[1] for r in edits.last("synthetic", "python", 3)] == ["77", "78", "79"], "the last rows"


def test_a_page_lesson_takes_its_own_page_s_row_when_a_bank_is_handed_in(tmp_path):
    """On the card the pool's pages come already encoded (a bank), and a page lesson takes its own page's row from
    it. Catches: every page lesson taking the bank's first row, a lesson left without codes."""
    w = tiny_world(tmp_path)
    rel, cpu = w["rel"], torch.device("cpu")
    assert any(it.page_no not in (None, 0) for it in w["train"]), "lessons on more than the first page"

    def encode(frames) -> torch.Tensor:
        return P1.encode_bank(rel, np.asarray(frames, dtype=np.int64), cpu, False)
    banks = {"pool": encode(w["pages"])}                # a page keeps its number in the whole array (as on the card)
    handed = EP.codes_of(w["train"], encode, MARKERS.pad, PAGE, banks=banks)
    plain = EP.codes_of(w["train"], encode, MARKERS.pad, PAGE)
    assert handed.shape == plain.shape and torch.equal(handed, plain), "with a bank or without: each lesson its own codes"


def test_the_exam_s_f2_tries_every_judge_page(tmp_path):
    """Catches: F2 lessons skipped on judge pages that have a function (on the real judge pages 15 of 48 give one)."""
    w = tiny_world(tmp_path, n_judge=2)
    f2 = [it for it in w["judge"] if it.form == "F2"]
    assert len(f2) == len(w["judge_pages"]) == 4 and [it.page_no for it in f2] == [0, 1, 2, 3]


def test_a_page_without_a_language_stops_the_pool(tmp_path):
    """Catches: a pool page called by any word but one of the three languages. F2 then finds no function on any page
    and the pool is a whole form poorer, without one line that says so (seen on the real data, 12 Dec 13:32)."""
    w = tiny_world(tmp_path / "w", n_each=2)
    with pytest.raises(ValueError, match="language"):
        EP.make_pool(LS.LessonMaker(CHAR, MARKERS), w["pages"], ["stack"] * len(w["pages"]), w["edits"], 2, w["judge_pages"],
                     ["python"] * len(w["judge_pages"]), 0, n_judge=1, page_len=PAGE, max_hole=PAGE)


def test_the_codes_follow_their_lessons(tmp_path):
    """Catches: the codes of another frame under a lesson (a shifted index), a short frame padded with the wrong id,
    a page lesson encoded again instead of taking the page's own codes."""
    w = tiny_world(tmp_path)
    pool, rel = w["pool"], w["rel"]
    assert pool.codes.shape == (len(w["train"]), sum(LEVELS)) and pool.judge_codes.shape[0] == len(w["judge"])
    on_pages = [(i, it) for i, it in enumerate(w["train"]) if it.form in ("F1", "F2")]
    assert any(it.page_no != 0 for _, it in on_pages), "the lessons sit on more than the first page"
    for i, it in on_pages:                      # every page lesson carries its own page's codes
        want = P1.encode_bank(rel, np.asarray(w["pages"][it.page_no], dtype=np.int64)[None], torch.device("cpu"), False)[0]
        assert torch.equal(pool.codes[i].long(), want), f"{it.form} on page {it.page_no} carries another page's codes"
    short = next(it for it in w["train"] if it.form == "F4")
    frame = np.concatenate([short.page, np.full(PAGE - len(short.page), MARKERS.pad, dtype=np.int32)])
    got = P1.encode_bank(rel, np.asarray(frame, dtype=np.int64)[None], torch.device("cpu"), False)[0]
    assert torch.equal(pool.codes[w["train"].index(short)].long(), got)
    rows = {}
    for i, it in enumerate(w["judge"]):                      # the exam's F3 and F4 lessons come from one row each
        rows.setdefault(it.rid, []).append(i)
    assert any(len(v) == 2 and torch.equal(pool.judge_codes[v[0]], pool.judge_codes[v[1]]) for v in rows.values())
    assert len({it.rid for it in w["judge"]}) < len(w["judge"])


def test_the_pool_file_round_trips_and_refuses_another_version(tmp_path):
    """Catches: a pool read back different from the one saved, or an old file's layout read as the current one."""
    w = tiny_world(tmp_path)
    f = tmp_path / "pool.pt"
    w["pool"].save(f)
    back = EP.load(f)
    assert [(i.form, i.rid, tuple(i.span)) for i in back.train] == [(i.form, i.rid, tuple(i.span)) for i in w["pool"].train]
    assert torch.equal(back.codes, w["pool"].codes) and torch.equal(back.judge_codes, w["pool"].judge_codes)
    assert back.meta == w["pool"].meta and back.counts() == w["pool"].counts()
    order = w["pool"].order(3)
    assert sorted(order.tolist()) == list(range(len(w["train"])))
    assert np.array_equal(order, w["pool"].order(3)) and not np.array_equal(order, w["pool"].order(4))
    torch.save({"version": EP.VERSION - 1}, tmp_path / "old.pt")
    with pytest.raises(RuntimeError, match="version"):
        EP.load(tmp_path / "old.pt")


def test_a_pinned_dataset_is_read_from_its_pinned_file(tmp_path):
    """Catches: a NextCoder language looked for in any file but the one the feed pins, or a missing pinned file that
    passes in silence."""
    edits = EP.EditRows(tmp_path, repositories=SRC.REPOSITORIES)
    for lang, name in SRC.LANG_FILES["microsoft/NextCoderDataset"].items():
        with pytest.raises(FileNotFoundError, match=name):
            edits.count("synthetic", lang)                   # nothing of the real datasets lies under tmp_path
    with pytest.raises(FileNotFoundError):
        EP.EditRows(tmp_path, repositories=REPOS).count("synthetic", "rust")
