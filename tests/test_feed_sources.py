"""Stage S1 of the write-side feeding pipeline, `scripts/writer_exp/feed_sources.py`: each test injects a
fault, checks a hand value, or keeps a record of its own (plan v2, section 13: A2, A3, A4, A5, A7, A21, A23)."""
from __future__ import annotations

import os
import random
import sys
import threading
import time
import types
import tracemalloc
from pathlib import Path

import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import codec_v2_data as D              # noqa: E402
from scripts import codec_v2_train as T             # noqa: E402
from scripts.writer_exp import feed_sources as S    # noqa: E402
from scripts.writer_exp import feed_types as FT     # noqa: E402

RATED = dict(repo="test/rated", folder="data", kind="parquet", lang="language", new="output", old="input", instr="instruction")
NEXT = dict(repo="test/next", folder="", kind="arrow", lang=None, new="completion", old=None, instr=None)
EDIT = dict(repo="test/edit", folder="data", kind="parquet", lang="lang", new="new_contents", old="old_contents", instr="subject")
REPOS = {"synthetic": [NEXT], "real": [RATED, EDIT]}
CTX = 64


# ---- fixtures of the three datasets, as small files under a fake root ---------------------------------
def rated_file(root: Path, name: str, rows: list[tuple[str, str, str, str]]) -> None:
    """rows: (language, old, new, instruction)."""
    path = root / "test--rated" / "data" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(zip(*rows))
    pq.write_table(pa.table({"language": list(cols[0]), "input": list(cols[1]), "output": list(cols[2]),
                             "instruction": list(cols[3])}), path, row_group_size=2)


def next_file(root: Path, name: str, lang: str, n: int) -> None:
    """A NextCoder-shaped arrow file: the instruction, then the old code in a fence; the new code in a fence."""
    path = root / "test--next" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    prompt = [f"Rewrite the given {lang} program as per the following instruction.\nfix number {i}\n```{lang}\ncode {i}\n```\n"
              for i in range(n)]
    done = [f"```{lang}\nnew {i}\n```" for i in range(n)]
    table = pa.table({"prompt": prompt, "completion": done})
    with pa.OSFile(str(path), "wb") as handle:
        with ipc.new_file(handle, table.schema) as writer:
            writer.write_table(table, max_chunksize=4)


def rated_rows(lang: str, n: int, tag: str) -> list[tuple[str, str, str, str]]:
    return [(lang, f"old {tag} {i}\n", f"new {tag} {i}\n", f"do {i}") for i in range(n)]


def make_feed(tmp_path: Path, root: Path, net_dead_s: float = 900.0, buffer: Path | None = None, repos=None, pages=None):
    store = S.Store(tmp_path / "transit", fake_root=root, buffer=buffer)
    return S.Feed(pages, store, net_dead_s=net_dead_s, poll_s=0.02, repositories=repos or REPOS)


def drain(feed, lang: str, source: str, n: int, seconds: float = 20.0) -> list:
    """Take up to n rows while they come; stop at a dry source or at `seconds`."""
    out, deadline = [], time.time() + seconds
    while len(out) < n and time.time() < deadline:
        row = feed.take(lang, source, timeout=0.5)
        if row is None and not feed.have(lang, source):
            if all(r.dry for r in feed.readers if r.lang == lang and r.source == source):
                break
            continue
        if row is not None:
            out.append(row)
    return out


@pytest.fixture(autouse=True)
def one_pass(monkeypatch):
    monkeypatch.setattr(FT, "MAX_PASSES", 1)
    yield


# ---- hand values of the helpers ------------------------------------------------------------------------
def test_nextcoder_rows_split_by_hand():
    prompt = "Rewrite the given python program as per the following instruction.\nAdd a lock\n```python\nx = 1\n```\n"
    assert S.split_nextcoder(prompt, "```python\nx = 2\n```") == ("Add a lock", "x = 1\n", "x = 2\n")
    assert S.fence_language("```py\ncode") == "python" and S.fence_language("```c\nint") == "c"
    assert S.fence_language("```cpp\nx") == "" and S.fence_language("```rust\nfn") == "rust"
    assert S.fence_language("no fence here") == ""


def test_parquet_rows_are_read_by_absolute_index_in_the_order_asked(tmp_path):
    path = tmp_path / "t.parquet"
    pq.write_table(pa.table({"n": list(range(7)), "v": [f"v{i}" for i in range(7)]}), path, row_group_size=2)
    got = S.read_parquet_rows(path, [5, 0, 3], ["n", "v"])
    assert [r["n"] for r in got] == [5, 0, 3] and [r["v"] for r in got] == ["v5", "v0", "v3"]
    assert S.language_rows(path, "v", "v") == []            # the language column has no such value
    table = pa.table({"lang": ["Python", "C", "Rust", "c", "Python"], "x": [1, 2, 3, 4, 5]})
    pq.write_table(table, tmp_path / "l.parquet", row_group_size=2)
    assert S.language_rows(tmp_path / "l.parquet", "lang", "c") == [1, 3]


# ---- A5: the end of a stream, the shape of a row, the passes --------------------------------------------
def test_synthetic_rows_carry_instruction_old_new_and_an_absolute_id_then_the_source_is_dry(tmp_path):
    root = tmp_path / "hub"
    for lang in FT.LANGS:
        next_file(root, f"{lang}.arrow", lang, 3)
    feed = make_feed(tmp_path, root)
    feed.start()
    try:
        rows = drain(feed, "python", "synthetic", 5)
        assert len(rows) == 3, [r.rid for r in rows]
        first = rows[0]
        assert first.rid == "synthetic|python|test--next/python.arrow|0"
        assert (first.instruction, first.old_code, first.new_code, first.pass_no) == ("fix number 0", "code 0\n", "new 0\n", 1)
        assert sorted(r.rid.split("|")[-1] for r in rows) == ["0", "1", "2"]
        deadline = time.time() + 10
        while not all(r.dry for r in feed.readers) and time.time() < deadline:
            for lang in FT.LANGS:
                drain(feed, lang, "synthetic", 10, seconds=2)
        t0 = time.time()
        assert feed.take("python", "synthetic", timeout=5) is None and time.time() - t0 < 1.0     # dry never blocks
        assert feed.stock()[("python", "synthetic")] == 0 and feed.stats()["dry_synthetic_python"] == 1
    finally:
        feed.close()


def next_file_mixed(root: Path, name: str, langs: list[str]) -> None:
    """A NextCoder-shaped arrow file that holds rows of several languages, as the real files do (a file is named
    by its FIRST row): `langs` names the language of each row."""
    path = root / "test--next" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    prompt = [f"Rewrite the given {l} program as per the following instruction.\\nfix number {i}\\n```{l}\\ncode {i}\\n```\\n"
              for i, l in enumerate(langs)]
    done = [f"```{l}\\nnew {i}\\n```" for i, l in enumerate(langs)]
    table = pa.table({"prompt": prompt, "completion": done})
    with pa.OSFile(str(path), "wb") as handle, ipc.new_file(handle, table.schema) as writer:
        writer.write_table(table, max_chunksize=4)


def test_a_synthetic_file_is_named_by_its_first_row_so_a_row_of_another_language_is_passed_over_and_counted(tmp_path):
    """A21 (12 Dec): the real synthetic files hold three languages. A row of another language is never served
    under this file's name, or its lesson is cut with the wrong language's function finder (seen 12 Dec 13:34).
    A passed-over row is consumed like any other: the reader's place moves past it, or the reader goes back and
    serves rows twice (the counter `repeated`, which stops the real trainer)."""
    root = tmp_path / "hub"
    next_file(root, "c.arrow", "c", 2)
    next_file(root, "rust.arrow", "rust", 2)
    next_file_mixed(root, "python.arrow", ["python", "rust", "kotlin", "python", "c", "python"])
    feed = make_feed(tmp_path, root)
    feed.start()
    try:
        rows = drain(feed, "python", "synthetic", 6)
        assert sorted(r.rid.split("|")[-1] for r in rows) == ["0", "3", "5"], [r.rid for r in rows]
        assert all(r.lang == "python" for r in rows)
        assert len(drain(feed, "rust", "synthetic", 6)) == 2, "the rust file's own rows only"
        deadline = time.time() + 10
        while not all(r.dry for r in feed.readers) and time.time() < deadline:       # every reader has read to its end
            for lang in FT.LANGS:
                drain(feed, lang, "synthetic", 10, seconds=2)
        assert feed.counts["skipped_other_language"] == 3, dict(feed.counts)
        assert feed.counts["repeated"] == 0, "a row served twice: the reader went back for a row it passed over"
    finally:
        feed.close()


def test_a_reader_that_read_everything_it_may_leaves_its_waiting_rows_as_stock(tmp_path):
    """Found by the dry run of S6: readers dry with rows waiting in their reservoirs and the stock saying 0, so the
    mixer never chose them. Waiting rows are stock; a source is empty only when they are gone too."""
    root = tmp_path / "hub"
    for lang in FT.LANGS:
        next_file(root, f"{lang}.arrow", lang, 3)
    feed = make_feed(tmp_path, root)
    feed.start()
    try:
        deadline = time.time() + 10
        while not all(r.dry for r in feed.readers if r.source == "synthetic") and time.time() < deadline:
            time.sleep(0.05)
        assert all(r.dry for r in feed.readers if r.source == "synthetic")
        assert feed.stock()[("python", "synthetic")] == 3 and feed.have("python", "synthetic")
        assert feed.dry("python", "synthetic") is False
        drain(feed, "python", "synthetic", 10, seconds=3)
        assert feed.stock()[("python", "synthetic")] == 0 and feed.dry("python", "synthetic")
    finally:
        feed.close()


def test_a_real_commit_row_returns_in_later_passes_up_to_the_limit_and_never_more(tmp_path, monkeypatch):
    monkeypatch.setattr(FT, "MAX_PASSES", 2)
    root = tmp_path / "hub"
    next_file(root, "c.arrow", "c", 1)
    next_file(root, "rust.arrow", "rust", 1)
    next_file(root, "python.arrow", "python", 1)
    rated_file(root, "a.parquet", rated_rows("Python", 3, "a") + rated_rows("C", 1, "a") + rated_rows("Rust", 1, "a"))
    feed = make_feed(tmp_path, root)
    feed.start()
    try:
        mine = []
        deadline = time.time() + 20
        while time.time() < deadline and not all(r.dry for r in feed.readers if r.lang == "python" and r.source == "real"):
            row = feed.take("python", "real", timeout=0.5)
            if row is not None:
                mine.append((row.rid, row.pass_no, row.old_code, row.new_code))
        assert len(mine) == 6, mine                                              # three rows, two passes
        assert sorted(p for _, p, _, _ in mine) == [1, 1, 1, 2, 2, 2]
        assert len({(rid, p) for rid, p, _, _ in mine}) == 6 and len({(o, n) for _, _, o, n in mine}) == 3
    finally:
        feed.close()


# ---- A2: the same content in two files is served once ----------------------------------------------------
def test_a_row_planted_in_two_files_is_served_once(tmp_path):
    root = tmp_path / "hub"
    next_file(root, "c.arrow", "c", 1)
    next_file(root, "rust.arrow", "rust", 1)
    next_file(root, "python.arrow", "python", 1)
    twin = ("Python", "old twin\n", "new twin\n", "twin")
    rated_file(root, "a.parquet", [twin] + rated_rows("C", 1, "a") + rated_rows("Rust", 1, "a"))
    rated_file(root, "b.parquet", rated_rows("Python", 2, "b") + [twin])
    feed = make_feed(tmp_path, root, repos={"synthetic": [NEXT], "real": [RATED]})
    feed.start()
    try:
        mine = drain(feed, "python", "real", 10, seconds=15)
        contents = [(r.old_code, r.new_code) for r in mine]
        assert len(mine) == 3 and len(set(contents)) == 3, mine                 # two of b, one twin: once
        assert feed.stats()["c_skipped_seen"] >= 1 and feed.stats()["repeated"] == 0
    finally:
        feed.close()


# ---- A4: a reader that is not the network stops the run with its error ----------------------------------
def test_a_corrupt_file_stops_the_run_with_the_readers_error_while_the_others_flow(tmp_path):
    root = tmp_path / "hub"
    next_file(root, "python.arrow", "python", 5)
    (root / "test--next").mkdir(parents=True, exist_ok=True)
    (root / "test--next" / "rust.arrow").write_bytes(b"not an arrow file at all")
    feed = make_feed(tmp_path, root, repos={"synthetic": [NEXT]})
    feed.start()
    try:
        deadline = time.time() + 10
        while (feed.fatal is None or len(feed.reservoirs[("python", "synthetic")]) < 5) and time.time() < deadline:
            time.sleep(0.05)
        assert feed.fatal is not None and "reader synthetic" in feed.fatal and "Arrow" in feed.fatal
        assert feed.stats()["fatal"] == 1
        assert "python" not in feed.fatal                                     # it was not the one that died
        rows = drain(feed, "python", "synthetic", 5, seconds=10)
        assert len(rows) == 5                                                   # what it read is still served
    finally:
        feed.close()


# ---- A3 and A23: the buffer after fifteen minutes of a dead stream; nothing twice when the stream returns ----
def _buffer_case(tmp_path: Path):
    root, buffer = tmp_path / "hub", tmp_path / "buffer"
    next_file(root, "c.arrow", "c", 1)
    next_file(root, "rust.arrow", "rust", 1)
    next_file(root, "python.arrow", "python", 1)
    rated_file(root, "b.parquet", rated_rows("Python", 3, "b"))
    good = root / "test--rated" / "data" / "a.parquet"
    rated_file(root, "a.parquet", rated_rows("Python", 3, "a"))
    saved = good.read_bytes()
    good.unlink()
    good.symlink_to(tmp_path / "nowhere.parquet")                # listed, but the stream cannot read it
    copy = buffer / "test--rated" / "snapshots" / "rev1"
    copy.mkdir(parents=True)
    (copy / "a.parquet").write_bytes(saved)
    return root, buffer, good, saved


def test_the_buffer_is_read_only_after_fifteen_minutes_of_dead_stream(tmp_path, monkeypatch):
    root, buffer, good, saved = _buffer_case(tmp_path)
    clock = [1_000.0]
    monkeypatch.setattr(S, "now", lambda: clock[0])
    feed = make_feed(tmp_path, root, buffer=buffer, repos={"synthetic": [NEXT], "real": [RATED]})
    feed.start()
    try:
        time.sleep(0.4)                                            # the stream fails again and again
        assert feed.take("python", "real", timeout=0.0) is None
        clock[0] += 601                                            # ten minutes and one second dead
        time.sleep(0.2)
        assert feed.take("python", "real", timeout=0.0) is None and feed.stats()["from_buffer"] == 0
        clock[0] += 299                                            # fifteen minutes dead
        rows = drain(feed, "python", "real", 3, seconds=10)
        assert len(rows) == 3 and all(r.from_buffer for r in rows), [(r.rid, r.from_buffer) for r in rows]
        assert all(r.rid.endswith("|a.parquet|0") or "a.parquet" in r.rid for r in rows)
        good.unlink()
        good.write_bytes(saved)                                    # the network is back: the next file streams
        clock[0] += 1
        more = drain(feed, "python", "real", 3, seconds=10)
        assert len(more) == 3 and not any(r.from_buffer for r in more) and "b.parquet" in more[0].rid
        assert feed.stats()["from_buffer"] == 3                   # it stopped growing when the stream returned
    finally:
        feed.close()


def test_rows_served_from_the_buffer_are_skipped_when_the_stream_reaches_them(tmp_path):
    root, buffer, good, saved = _buffer_case(tmp_path)
    feed = make_feed(tmp_path, root, buffer=buffer, net_dead_s=0.0, repos={"synthetic": [NEXT], "real": [RATED]})
    feed.start()
    first = drain(feed, "python", "real", 3, seconds=10)
    assert len(first) == 3 and all(r.from_buffer for r in first)
    state = feed.state()
    feed.close()
    good.unlink()
    good.write_bytes(saved)                                        # the stream is back and holds the same file
    again = make_feed(tmp_path, root, buffer=buffer, repos={"synthetic": [NEXT], "real": [RATED]})
    again.seen = set(state["seen"])                                # what a resume restores
    again.served = __import__("collections").Counter(state["served"])
    again.start()
    try:
        second = drain(again, "python", "real", 3, seconds=10)
        served = [(r.old_code, r.new_code) for r in first] + [(r.old_code, r.new_code) for r in second]
        assert len(second) == 3 and len(set(served)) == 6, second          # nothing twice
        assert again.stats()["c_skipped_seen"] >= 3 and again.stats()["repeated"] == 0
    finally:
        again.close()


# ---- A21: memory of the reservoirs and of the served set ------------------------------------------------
def test_a_reservoir_never_holds_more_than_256_rows_and_the_served_set_stays_small(tmp_path):
    root = tmp_path / "hub"
    next_file(root, "c.arrow", "c", 1)
    next_file(root, "rust.arrow", "rust", 1)
    next_file(root, "python.arrow", "python", 1)
    rated_file(root, "big.parquet", rated_rows("Python", 3000, "g"))
    feed = make_feed(tmp_path, root, repos={"synthetic": [NEXT], "real": [RATED]})
    feed.start()
    try:
        deadline = time.time() + 15
        while time.time() < deadline and not feed.reservoirs[("python", "real")]:
            time.sleep(0.05)
        time.sleep(0.5)
        assert len(feed.reservoirs[("python", "real")]) <= 256
        assert len(drain(feed, "python", "real", 5, seconds=10)) == 5
        assert len(feed.reservoirs[("python", "real")]) <= 256
    finally:
        feed.close()
    tracemalloc.start()
    seen = set()
    for i in range(200_000):
        seen.add(S.content_key("old", f"new {i}") * 4)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak / 200_000 * 1_000_000 < 150_000_000, f"{peak / 200_000:.0f} bytes a key"


# ---- pages: one language at a time through the codebook feeder, never a judge page --------------------
def _pages(tmp_path: Path):
    hub = tmp_path / "stack"
    rnd = random.Random(3)
    for lang in FT.LANGS:
        for f in range(2):
            docs = [f"int f{f}_{d}(void) {{\n" + "".join(f"  return {100000 * f + 1000 * d + k};\n" for k in range(rnd.randint(30, 60))) + "}\n"
                    for d in range(12)]
            path = hub / "data" / lang / f"data-{f:05d}-of-00002.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.table({"content": docs}), path)

    def feeder():
        return D.Feeder(D.Road(D.catalog(fake_root=str(hub)), 1), D.Fetcher("fake", str(hub)), T.ByteTok(), CTX,
                        tmp_path / "transit", tmp_path / "dedup", tmp_path / "ledger.jsonl", lookahead=4, low=1,
                        net_dead_s=100000.0, disk_floor_gb=0.0, sep_id=0, poll_s=0.05)
    return feeder


def test_pages_come_one_language_at_a_time_and_a_judge_page_is_never_served(tmp_path):
    feeder = _pages(tmp_path)
    pages = feeder()
    feed = make_feed(tmp_path, tmp_path / "hub", repos={}, pages=pages)
    pages.start()
    try:
        rows = drain(feed, "rust", "pages", 4, seconds=20)
        assert len(rows) == 4 and all(r.lang == "rust" and r.source == "pages" and len(r.page_tokens) == CTX for r in rows)
        assert pages.pulled["rust"] == 4 and pages.pulled["python"] == 0
        assert all(r.rid.startswith("pages|rust|") for r in rows)
    finally:
        feed.close()
        pages.stop.set()
    judge = rows[0]
    pages2 = feeder()
    feed2 = make_feed(tmp_path, tmp_path / "hub", repos={}, pages=pages2)
    feed2.never.add(S.page_key(judge.page_tokens))
    pages2.start()
    try:
        again = drain(feed2, "rust", "pages", 4, seconds=20)
        assert S.page_key(again[0].page_tokens) != S.page_key(judge.page_tokens)       # the same first page, blocked
        assert feed2.stats()["c_judge_page_blocked"] == 1 and feed2.stats()["repeated"] == 0
    finally:
        feed2.close()
        pages2.stop.set()


# ---- A1 at the source: a resume serves nothing twice and loses nothing ------------------------------------
def test_a_resume_serves_nothing_twice_and_loses_nothing(tmp_path):
    root = tmp_path / "hub"
    next_file(root, "c.arrow", "c", 40)
    next_file(root, "rust.arrow", "rust", 40)
    next_file(root, "python.arrow", "python", 60)
    feed = make_feed(tmp_path, root, repos={"synthetic": [NEXT]})
    feed.start()
    before = drain(feed, "python", "synthetic", 45, seconds=20)
    waiting = [row.rid for row in feed.reservoirs[("python", "synthetic")]]
    state = feed.state()
    feed.close()
    assert len(before) == 45 and len(waiting) > 0
    again = make_feed(tmp_path, root, repos={"synthetic": [NEXT]})
    again.load(state)
    again.start()
    try:
        after = drain(again, "python", "synthetic", 100, seconds=20)
        ids = [r.rid for r in before] + [r.rid for r in after]
        assert len(ids) == 60 and len(set(ids)) == 60, (len(ids), len(set(ids)))       # all the rows, once
        assert after[:len(waiting)] and [r.rid for r in after[:len(waiting)]] == waiting   # the waiting ones first
    finally:
        again.close()


# ---- A7: never the datasets library's loader -----------------------------------------------------------
def test_the_sources_never_load_the_datasets_library():
    source = Path(S.__file__).read_text()
    assert "load_dataset" not in source and "import datasets" not in source
    assert "os.environ" not in source


# ---- a feeder that re-serves pages (found by the dry run of S6: 160 rows took four minutes) ------------------
class _TrickyFeeder:
    """A fresh page, the first page again, fresh pages, then the first page forever (a language whose stock is over)."""

    def __init__(self, ctx: int):
        self.n, self.ctx = 0, ctx
        self.buf = {"rust": [1], "python": [], "c": []}
        self.pulled = {"rust": 0, "python": 0, "c": 0}
        self.road = types.SimpleNamespace(cat={"rust": [("a", 10 * S.PAGE_BYTES)], "python": [], "c": []})

    def take(self, lang: str):
        if lang != "rust":
            return None
        self.n += 1
        self.pulled[lang] += 1
        block = tuple(range(self.ctx)) if self.n in (2, 1) or self.n > 12 else (self.n,) + (0,) * (self.ctx - 1)
        return ("stream:x", self.n, "rust", "stream", block)


def test_a_feeder_that_re_serves_pages_is_left_at_once_and_a_long_run_of_them_ends_the_source(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "PAGE_SKIP_DRY", 64)
    pages = _TrickyFeeder(CTX)
    feed = S.Feed(pages, S.Store(tmp_path / "t", fake_root=tmp_path / "hub"), repositories={}, poll_s=0.01)
    feed.never = set()
    try:
        first = feed.take("rust", "pages", timeout=20.0)
        second = feed.take("rust", "pages", timeout=20.0)
        assert first.page_tokens[0] == 0 and second.page_tokens[0] == 3          # the repeat was skipped inside the call
        assert not feed.dry("rust", "pages") and feed.stock()[("rust", "pages")] > 0   # one repeated page is not the end
        served = [feed.take("rust", "pages", timeout=20.0) for _ in range(9)]   # pages 4 to 12
        assert [r.page_tokens[0] for r in served] == list(range(4, 13))
        t0 = time.time()
        assert feed.take("rust", "pages", timeout=20.0) is None and time.time() - t0 < 2.0   # no waiting behind repeats
        assert feed.dry("rust", "pages") and not feed.have("rust", "pages") and feed.stock()[("rust", "pages")] == 0
        t0 = time.time()
        assert feed.take("rust", "pages", timeout=20.0) is None and time.time() - t0 < 0.5   # dry answers at once
        st = feed.stats()
        assert st["repeated"] == 0 and st["c_skipped_seen"] >= 64 and feed.counts["pages_done_rust"] == 1
        again = S.Feed(pages, S.Store(tmp_path / "t", fake_root=tmp_path / "hub"), repositories={}, poll_s=0.01)
        again.load(feed.state())
        assert again.dry("rust", "pages")                                          # the end survives a resume
    finally:
        feed.close()


# ---- RL-5 names the rows it serves twice (10 December: the control stopped at 30 repeats, none of them named) --------
def _quiet_feed(tmp_path):
    return S.Feed(None, S.Store(tmp_path / "t", fake_root=tmp_path / "hub"), repositories={}, poll_s=0.01)


def _row(n: int, pass_no: int = 1) -> FT.Row:
    return FT.Row(rid=f"real|rust|test--edit/data/train-00001.parquet|{n}", lang="rust", source="real",
                  old_code=f"old {n}\n", new_code=f"new {n}\n", instruction="do it", pass_no=pass_no)


def test_a_row_served_twice_is_counted_and_named_with_both_moments(tmp_path):
    feed = _quiet_feed(tmp_path)
    try:
        row = _row(431)
        assert feed.push("real", "rust", row) and feed.push("real", "rust", row)
        assert feed.take("rust", "real", timeout=0.2).rid == row.rid
        assert feed.take("rust", "real", timeout=0.2) is None                       # the copy is skipped, never returned
        st = feed.stats()
        assert st["repeated"] == 1 and feed.counts["skipped_seen"] == 0
        assert st["repeat_rows"] == ["real|rust|test--edit/data/train-00001.parquet|431 pass 1: served at 1, again at 2"]
    finally:
        feed.close()


def test_rows_served_once_leave_the_names_empty_and_a_later_pass_is_no_repeat(tmp_path, monkeypatch):
    monkeypatch.setattr(FT, "MAX_PASSES", 4)                                       # this module keeps every source to one pass
    feed = _quiet_feed(tmp_path)
    try:
        first = _row(1)
        assert feed.push("real", "rust", first) and feed.push("real", "rust", _row(2))
        assert feed.push("real", "rust", _row(1, pass_no=2))                        # the same row back in a later pass
        got = [feed.take("rust", "real", timeout=0.2) for _ in range(3)]
        assert [(r.rid, r.pass_no) for r in got] == [(first.rid, 1), ("real|rust|test--edit/data/train-00001.parquet|2", 1), (first.rid, 2)]
        st = feed.stats()
        assert st["repeated"] == 0 and st["repeat_rows"] == []
    finally:
        feed.close()


def test_the_names_stay_bounded_and_do_not_survive_a_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "REPEAT_MEMORY", 8)
    feed = _quiet_feed(tmp_path)
    try:
        for i in range(1, 11):                       # each row once, then its copy
            row = _row(i)
            assert feed.push("real", "rust", row) and feed.push("real", "rust", row)
            assert feed.take("rust", "real", timeout=0.2).rid == row.rid
            assert feed.take("rust", "real", timeout=0.2) is None
        st = feed.stats()
        assert st["repeated"] == 10 and len(feed.repeats) == 8 and len(st["repeat_rows"]) == 8
        assert st["repeat_rows"][0].endswith("|3 pass 1: served at 3, again at 4")            # the skipped copy is no serving
        assert st["repeat_rows"][-1].endswith("|10 pass 1: served at 10, again at 11")
        again = _quiet_feed(tmp_path)
        again.load(feed.state())
        assert again.stats()["repeat_rows"] == []
        feed.load(feed.state())
        assert feed.stats()["repeat_rows"] == [] and feed.returned == 0               # a resume inside one process starts empty too
    finally:
        feed.close()


class _TwiceFeeder:
    """A fresh page block, the same block again under the same number, then fresh blocks."""

    def __init__(self, ctx: int):
        self.n, self.ctx = 0, ctx
        self.buf = {"rust": [1], "python": [], "c": []}
        self.pulled = {"rust": 0, "python": 0, "c": 0}
        self.road = types.SimpleNamespace(cat={"rust": [("a", 10 * S.PAGE_BYTES)], "python": [], "c": []})

    def take(self, lang: str):
        if lang != "rust":
            return None
        self.n += 1
        self.pulled[lang] += 1
        block = tuple(range(self.ctx)) if self.n <= 2 else (self.n,) + (0,) * (self.ctx - 1)
        return ("stream:x", 1 if self.n <= 2 else self.n, "rust", "stream", block)


def test_a_page_block_served_twice_is_named_with_its_file_and_block(tmp_path):
    feed = S.Feed(_TwiceFeeder(CTX), S.Store(tmp_path / "t", fake_root=tmp_path / "hub"), repositories={}, poll_s=0.01)
    feed.never = set()
    try:
        first = feed.take("rust", "pages", timeout=20.0)
        assert first.page_tokens[0] == 0 and first.rid == "pages|rust|stream:x|1"
        assert feed.take("rust", "pages", timeout=20.0).page_tokens[0] == 3        # the copy skipped inside the call
        st = feed.stats()
        assert st["repeated"] == 1
        assert st["repeat_rows"] == ["pages|rust|stream:x|1 pass 1: served at 1, again at 2"]
    finally:
        feed.close()


# ---- 10 December 2026: a refill after a resume must not move the reader (the control's and Check 3's stop) -----
def edit_file(root: Path, name: str, n: int, tag: str) -> None:
    """An EditPackFT-shaped parquet file: n rust rows, each with its own content."""
    path = root / "test--edit" / "data" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"lang": ["rust"] * n, "new_contents": [f"def {tag}(): return {i}\n" for i in range(n)],
                             "old_contents": [f"def {tag}(): return {-1 - i}\n" for i in range(n)],
                             "subject": [f"bump {tag} {i}" for i in range(n)]}), path, row_group_size=8)


def _resume_state(rated: dict, edit: dict | None, waiting: list[str], served: list[tuple[str, str]]) -> dict:
    """A feed state as a checkpoint holds it: the RATED rust reader is the third reader, the EDIT rust reader
    (with a second dataset) the sixth. `served` rows were served before, so their content is in the seen set."""
    idle = {"file_idx": 0, "pos": 0, "pass_no": 1, "dry": True}
    readers = [dict(idle), dict(idle), rated] + ([dict(idle), dict(idle), edit] if edit else [])
    return {"readers": readers, "waiting": {"rust|real": list(waiting)}, "served": {"rust|real": len(served)},
            "seen": [S.content_key(old, new) * 4 for old, new in served], "pages_done": []}


def _start(reader) -> None:
    reader.thread = threading.Thread(target=reader.run, name=f"read-{reader.source}-{reader.lang}", daemon=True)
    reader.thread.start()


def _until(test, seconds: float = 20.0) -> None:
    deadline = time.time() + seconds
    while not test() and time.time() < deadline:
        time.sleep(0.01)
    assert test(), "the feed did not reach the expected state in time"


RATED_ON_B = {"file_idx": 1, "pos": 2, "pass_no": 1, "dry": False}        # in file b, two of its rows consumed


def _two_files(root: Path) -> tuple[list[str], list[str], list[tuple[str, str]]]:
    """File a with 30 rust rows and file b with 40. Before the checkpoint every row of a and b's first row
    were served but six of a (24 to 29) and b's second row: those wait in the queue."""
    rated_file(root, "a.parquet", rated_rows("rust", 30, "a"))
    rated_file(root, "b.parquet", rated_rows("rust", 40, "b"))
    a = [f"real|rust|test--rated/a.parquet|{i}" for i in range(30)]
    b = [f"real|rust|test--rated/b.parquet|{i}" for i in range(40)]
    served = [(f"old a {i}\n", f"new a {i}\n") for i in range(24)] + [("old b 0\n", "new b 0\n")]
    return a, b, served


def test_a_refill_leaves_the_reader_on_its_own_file_whatever_file_its_waiting_rows_lie_in(tmp_path):
    """To read a waiting row back the reader opens the row's file; that used to make it the reader's own
    file. The last waiting row lies in file a while the reader stands in file b at place 2. The queue is
    full when the last row is back, so the reader is seen where it stands before it reads one row more."""
    root = tmp_path / "hub"
    feed, _, a, b, e = _judge_pass_state(tmp_path, root, filler=249, last_in_a=True)
    try:
        reader = next(r for r in feed.readers if r.name == "test--rated" and r.lang == "rust")
        _until(lambda: len(feed.reservoirs[("rust", "real")]) == 256 and reader.opened is not None)
        assert (reader.file_idx, getattr(reader.opened, "name", None)) == (1, "b.parquet")   # file a was opened to read rows back: closed
        ids = [r.rid for r in drain(feed, "rust", "real", 400, seconds=30)]
        assert ids == e + [b[1]] + a[24:] + b[2:]           # the queue in its order: the other dataset, the waiting rows, file b
        assert feed.counts["repeated"] == 0
    finally:
        feed.close()


def _judge_pass_state(tmp_path: Path, root: Path, filler: int = 253, last_in_a: bool = False):
    """What the launcher's judge pass leaves behind. It takes no row: the other dataset has filled the
    (rust, real) queue with `filler` rows, the RATED rust reader has put waiting rows back until the queue
    was full (256 minus `filler` of them) and waits inside its next push. With `last_in_a` the last waiting
    row lies in file a. Returns the feed, the state that pass saves at its close, and the row ids."""
    a, b, served = _two_files(root)
    waiting = [b[1]] + a[24:] if last_in_a else a[24:] + [b[1]]
    edit_file(root, "e.parquet", filler, "e")
    feed = make_feed(tmp_path, root, repos={"real": [RATED, EDIT]})
    feed.load(_resume_state(RATED_ON_B, {"file_idx": 0, "pos": 0, "pass_no": 1, "dry": False}, waiting, served))
    edit_reader = next(r for r in feed.readers if r.name == "test--edit" and r.lang == "rust")
    rated_reader = next(r for r in feed.readers if r.name == "test--rated" and r.lang == "rust")
    _start(edit_reader)
    _until(lambda: len(feed.reservoirs[("rust", "real")]) == filler and edit_reader.dry)
    _start(rated_reader)
    _until(lambda: len(feed.reservoirs[("rust", "real")]) == min(256, filler + 7))
    return feed, feed.state(), a, b, [f"real|rust|test--edit/e.parquet|{i}" for i in range(filler)]


def test_a_state_saved_while_a_refill_is_still_waiting_keeps_the_reader_s_place_and_the_rows_not_back_yet(tmp_path):
    root = tmp_path / "hub"
    feed, mid, a, b, _ = _judge_pass_state(tmp_path, root)
    feed.close()
    assert mid["readers"][2] == {"file_idx": 1, "pos": 2, "pass_no": 1, "dry": False}     # file b, place 2: its own
    back = [rid for rid in mid["waiting"]["rust|real"] if rid.startswith("real|rust|test--rated/")]
    assert back == a[24:] + [b[1]]                                                      # the three in, the four waiting


def test_two_resumes_as_the_launcher_does_them_serve_nothing_twice_and_lose_nothing(tmp_path):
    """Smoke, judge pass, main run: the main run resumes from what the judge pass saved while a refill waited."""
    root = tmp_path / "hub"
    feed, mid, a, b, e = _judge_pass_state(tmp_path, root)
    feed.close()
    again = make_feed(tmp_path, root, repos={"real": [RATED, EDIT]})
    again.load(mid)
    again.start()
    try:
        ids = [r.rid for r in drain(again, "rust", "real", 400, seconds=30)]
        assert sorted(ids) == sorted(e + a[24:] + b[1:]) and len(set(ids)) == len(ids)
        assert again.counts["repeated"] == 0
    finally:
        again.close()
