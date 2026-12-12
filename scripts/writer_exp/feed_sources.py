"""The sources of the write-side feeding pipeline (plan v2, 8 December 2026; the night of 9 December).

PAGES (50 % of the lessons) come through the codebook trainer's own road, `scripts/codec_v2_data.py`: one
producer thread a language fetching the next parquet file of the-stack-dedup into a transit folder, cut to
frames of 1,024 tokens, the reserve read only after a dead network. This module takes one frame of ONE language
when the mixer asks for it (`Feeder.take`) and never hands out a judge page.

EDIT ROWS (synthetic 25 %, real 25 %) come from three public datasets on the Hub, fetched one file at a time
into a transit folder and read with pyarrow only (never the datasets library's loader; test A7):
  synthetic  microsoft/NextCoderDataset                prompt (instruction, then the old code in a fence),
                                                      completion (the new code in a fence); a file holds ONE language
  real       chargoddard/commitpack-ft-instruct-rated  input (old), output (new), instruction, language
  real       nuprl/EditPackFT-Multi                    old_contents, new_contents, subject (the instruction), lang
A reader thread a (source, dataset, language) fills a reservoir of at most 256 rows and sleeps when it is full.
A row's id is absolute (source, language, file, row). Its content is hashed: what was served once is never
served again in this run, whatever file it sits in. When every file was read, the reader starts its next pass
(up to FT.MAX_PASSES); then it is dry. The copies in the local Hub cache are a buffer: a reader falls back to
them only when its stream has been dead for `net_dead_s` seconds, and the rows keep their ids, so the stream
skips them when it returns (test A23).
A reader that fails for a reason that is not the network sets `fatal`; the trainer stops with that text (A4)."""
from __future__ import annotations

import collections
import hashlib
import re
import threading
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq

from scripts.writer_exp import feed_types as FT

REPOSITORIES = {
    "synthetic": [dict(repo="microsoft/NextCoderDataset", folder="", kind="arrow", lang=None, new="completion", old=None, instr=None)],
    "real": [dict(repo="chargoddard/commitpack-ft-instruct-rated", folder="data", kind="parquet", lang="language",
                  new="output", old="input", instr="instruction"),
             dict(repo="nuprl/EditPackFT-Multi", folder="data", kind="parquet", lang="lang",
                  new="new_contents", old="old_contents", instr="subject")],
}
FENCE = re.compile(r"```([A-Za-z0-9+#]*)\n(.*?)```", re.S)
SPELLINGS = {"py": "python"}
RESERVOIR = 256
PAGE_SKIP_DRY = 8192                    # already-seen pages in a row that end a language's pages (above any one file)
PAGE_BYTES = 4096                 # a frame of 1,024 tokens is about as many bytes of source
BIG = 10 ** 9                      # the stock of a source that has not shown its size yet
REPEAT_MEMORY = 64                 # names of the rows offered twice that the feed keeps for RL-5 (bounded)
NEXTCODER_HEAD = "Rewrite the given"
# NextCoder's arrow files hold ONE language each (measured 8 December 2026 on the first batch of every file):
# c is file 0, python file 2, rust file 5; go, kotlin and cpp hold the others. The head of a fetched file is
# checked against this before anything is read (Reader._prepare), so a changed dataset stops the run by name.
LANG_FILES = {"microsoft/NextCoderDataset": {"c": "data-00000-of-00006.arrow", "python": "data-00002-of-00006.arrow",
                                             "rust": "data-00005-of-00006.arrow"}}


def fence_language(text: str) -> str:
    """The language a NextCoder prompt names in its first code fence, in our spelling; "" when it is not ours."""
    m = re.search(r"```([A-Za-z0-9+#]+)", text)
    raw = (m.group(1) if m else "").lower()
    name = SPELLINGS.get(raw, raw)
    return name if name in FT.LANGS else ""


def split_nextcoder(prompt: str, completion: str) -> tuple[str, str, str]:
    """(instruction, old code, new code) of a NextCoder row: the instruction is the prompt's text before its
    first fence without the ready-made first line; the codes are what stands inside the fences."""
    first = prompt.find("```")
    head = prompt[:first] if first >= 0 else prompt
    lines = [ln for ln in head.split("\n") if not ln.startswith(NEXTCODER_HEAD)]
    instruction = "\n".join(lines).strip()
    old = FENCE.search(prompt)
    new = FENCE.search(completion)
    return instruction, (old.group(2) if old else ""), (new.group(2) if new else completion)


def content_key(old: str, new: str) -> int:
    """The content of a row as one integer: what was served once is recognised by it."""
    return int.from_bytes(hashlib.sha1(f"{old}\x00{new}".encode("utf-8", "ignore")).digest()[:8], "big")


def page_key(tokens) -> int:
    """The content of a page as one integer (the same hash family, on the token bytes)."""
    return int.from_bytes(hashlib.sha1(np.asarray(tokens, dtype=np.int32).tobytes()).digest()[:8], "big")


def row_key(row: FT.Row) -> int:
    """What recognises a row as served: its content and its pass. A real-commit row may return in a later
    pass (the owner, 8 December 21:50); inside one pass a content is served once, whatever file it sits in."""
    base = page_key(row.page_tokens) if row.page_tokens is not None else content_key(row.old_code, row.new_code)
    return base * 4 + (min(int(row.pass_no), FT.MAX_PASSES) - 1)


def now() -> float:
    """The clock the readers reckon a dead stream by (its own name so a test can move it)."""
    return time.time()


def rid_parts(rid: str) -> tuple[str, str, str, int]:
    """(source, language, "<dataset>/<file>", row) of a row id."""
    source, lang, where, row = rid.split("|")
    return source, lang, where, int(row)


# ---- parquet and arrow, read only where needed -------------------------------------------------------
def group_starts(pf: pq.ParquetFile) -> list[int]:
    """Where every row group of a parquet file starts (its first row's index)."""
    starts, at = [], 0
    for g in range(pf.metadata.num_row_groups):
        starts.append(at)
        at += pf.metadata.row_group(g).num_rows
    return starts


def group_of(starts: list[int], row: int) -> int:
    """The row group that holds `row`."""
    return max(i for i, s in enumerate(starts) if s <= row)


def read_parquet_rows(path: Path, rows: list[int], columns: list[str]) -> list[dict]:
    """The given rows (absolute indices, in the order given) of a parquet file, read row group by row group."""
    pf = pq.ParquetFile(path)
    starts = group_starts(pf)
    by_group: dict[int, list[int]] = collections.defaultdict(list)
    for r in rows:
        by_group[group_of(starts, r)].append(r)
    tables: dict[int, list] = {}
    for g, wanted in by_group.items():
        tables[g] = pf.read_row_group(g, columns=columns).take([r - starts[g] for r in wanted]).to_pylist()
    out: dict[int, dict] = {}
    for g, wanted in by_group.items():
        out.update(zip(wanted, tables[g]))
    return [out[r] for r in rows]


def language_rows(path: Path, column: str, lang: str) -> list[int]:
    """The rows of a parquet file whose language column names `lang` (case ignored)."""
    pf = pq.ParquetFile(path)
    out, at = [], 0
    for g in range(pf.metadata.num_row_groups):
        vals = pf.read_row_group(g, columns=[column]).column(0).to_pylist()
        out += [at + i for i, v in enumerate(vals) if str(v).lower() == lang]
        at += len(vals)
    return out


def arrow_batches(path: Path) -> list:
    """The record batches of an arrow file, in order (a memory map; nothing is copied but what is read).
    The Hub's arrow files come as a stream; a file-format reader is accepted too (the tests write that)."""
    src = pa.memory_map(str(path))
    try:
        return list(ipc.open_stream(src))
    except pa.lib.ArrowInvalid:
        reader = ipc.open_file(src)
        return [reader.get_batch(i) for i in range(reader.num_record_batches)]


def arrow_head_language(path: Path) -> str:
    """The language of an arrow file of NextCoder: the fence of its first prompt."""
    return fence_language(arrow_batches(path)[0].column("prompt")[0].as_py())


def arrow_rows(path: Path, first: int, count: int) -> list[dict]:
    """Rows `first` to `first + count` of an arrow file, as dictionaries with prompt and completion."""
    out, at = [], 0
    for batch in arrow_batches(path):
        n = batch.num_rows
        lo, hi = max(first, at), min(first + count, at + n)
        if lo < hi:
            out += batch.slice(lo - at, hi - at).to_pylist()
        at += n
        if at >= first + count:
            break
    return out


class Store:
    """Where the files come from: the Hub (fetched one file at a time into a transit folder) or, in tests,
    a fake root that is copied. `buffer` is the folder of the local Hub cache copies (the buffer)."""

    def __init__(self, transit: Path, fake_root: Path | None = None, buffer: Path | None = None):
        self.transit, self.fake_root, self.buffer = transit, fake_root, buffer
        self.revisions: dict[str, str] = {}
        self.fails = 0
        self._guard = threading.Lock()
        self._locks: dict[str, threading.Lock] = {}
        self.users: collections.Counter = collections.Counter()     # readers holding a transit copy open

    def _file_lock(self, key: str) -> threading.Lock:
        with self._guard:
            return self._locks.setdefault(key, threading.Lock())

    def release(self, local: Path) -> None:
        """A reader lets a transit copy go; it is deleted when no reader holds it (a copy is never removed
        under a reader: the same file is read by one reader a language)."""
        if self.transit not in local.parents:
            return
        with self._file_lock(str(local)):
            self.users[local] -= 1
            if self.users[local] <= 0:
                local.unlink(missing_ok=True)

    def files(self, repo: str, folder: str) -> list[str]:
        """The data files of a repository in path order (the revision is pinned the first time)."""
        if self.fake_root is not None:
            base = Path(self.fake_root) / repo.replace("/", "--") / folder
            found = [str(p.relative_to(base)) for p in base.iterdir() if p.suffix in (".parquet", ".arrow")]
            return sorted(found)
        from huggingface_hub import HfApi

        api = HfApi()
        rev = self.revisions.setdefault(repo, api.dataset_info(repo).sha)
        return sorted(f.path for f in api.list_repo_tree(repo, repo_type="dataset", revision=rev,
                                                          path_in_repo=folder or None, recursive=False)
                      if f.path.endswith((".parquet", ".arrow")))

    def _buffer_copy(self, repo: str, path: str) -> Path | None:
        if self.buffer is None:
            return None
        return next(Path(self.buffer).glob(f"{repo.replace('/', '--')}/snapshots/*/{path}"), None)

    def buffer_files(self, repo: str, folder: str) -> list[str]:
        """The data files the buffer holds, in path order (used only when the Hub cannot even be listed)."""
        name = repo.replace("/", "--")
        base = next(Path(self.buffer).glob(f"{name}/snapshots/*"), None) if self.buffer is not None else None
        if base is None:
            return []
        sub = base / folder if folder else base
        return sorted(str(p.relative_to(base)) for p in sub.iterdir() if p.suffix in (".parquet", ".arrow"))

    def fetch(self, repo: str, folder: str, path: str, buffer_allowed: bool) -> tuple[Path | None, bool]:
        """(the local file, from_buffer), held for the reader until `release`. The buffer is read only when
        `buffer_allowed` and it holds the file. (None, False) when the stream fails and the buffer has
        nothing: counted, never fatal by itself. One copier a file: a reader never opens a half-written copy."""
        name = repo.replace("/", "--")
        if buffer_allowed:
            local = self._buffer_copy(repo, path)
            if local is not None and local.exists():
                return local, True
        try:
            dst = self.transit / name / path
            with self._file_lock(str(dst)):
                local = self._stream(repo, folder, path)
                self.users[local] += 1
            return local, False
        except Exception:  # noqa: BLE001  (the network being down is a state, not an error)
            self.fails += 1
            return None, False

    def _fake_path(self, repo: str, folder: str, path: str) -> Path:
        """Where a fake root keeps a file: `<root>/<dataset with -- instead of />/<folder>/<path>`."""
        return Path(self.fake_root) / repo.replace("/", "--") / folder / path

    def _stream(self, repo: str, folder: str, path: str) -> Path:
        """Copy one file into the transit folder whole (a part file, then one rename), or reuse the copy
        another reader made a moment ago. Called under this file's lock only."""
        name = repo.replace("/", "--")
        dst = self.transit / name / path
        if dst.exists() and dst.stat().st_size > 0:
            return dst
        dst.parent.mkdir(parents=True, exist_ok=True)
        if self.fake_root is not None:
            src = self._fake_path(repo, folder, path)
            if not src.exists():
                raise FileNotFoundError(f"no {path} under the fake root")
            part = dst.with_name(dst.name + ".part")
            part.write_bytes(src.read_bytes())
            part.replace(dst)
            return dst
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(repo, path, repo_type="dataset", revision=self.revisions[repo],
                                    local_dir=str(self.transit / name)))


class Reader:
    """One (source, dataset, language): reads its rows in file order and hands them to the reservoir."""

    def __init__(self, feed, source: str, spec: dict, lang: str):
        self.feed, self.source, self.spec, self.lang = feed, source, spec, lang
        self.repo, self.folder = spec["repo"], spec["folder"]
        self.name = self.repo.replace("/", "--")
        self.files: list[str] | None = None
        self.file_idx, self.pos, self.pass_no = 0, 0, 1
        self.index: list[int] | None = None          # parquet: this language's rows in the open file
        self.file_len = 0                            # arrow: rows of the open file
        self.opened: Path | None = None
        self.chunk: list[dict] = []
        self.fails = 0
        self.prepared = False
        self.dead_since: float | None = None
        self.from_buffer = False
        self.dry = False
        self.thread: threading.Thread | None = None

    # -- state and resume ------------------------------------------------------------------------------
    def state(self) -> dict:
        return {"file_idx": self.file_idx, "pos": self.pos, "pass_no": self.pass_no, "dry": self.dry}

    def load(self, s: dict) -> None:
        """A resumed reader is not dry until it has looked again: the rows that waited in its reservoir
        come first, and a reader that truly has nothing left goes dry again by itself."""
        self.file_idx, self.pos, self.pass_no, self.dry = s["file_idx"], s["pos"], s["pass_no"], False

    def _refill(self) -> None:
        """After a resume: the rows that waited in the reservoir at the checkpoint are read again, first.
        The reader itself does not move: whatever file those rows lie in, it goes on from its own file at its
        own place once they are back, and a state saved while this refill still waits says so. (10 December
        2026: a reader that stood in file 1 was left on file 0 by this refill, a judge pass saved it in that
        moment, and the next resume read file 0 again and offered its waiting rows twice.) A file opened only
        to read rows back is released; the rows that went in are remembered, so that state keeps the ones not
        back yet."""
        own = self.file_idx
        for rid in self.feed.pending.get((self.lang, self.source), []):
            source, lang, where, row = rid_parts(rid)
            if source == self.source and where.startswith(self.name + "/") and self.feed.push(
                    self.source, self.lang, self._read_back(where.split("/", 1)[1], row)):
                self.feed.refilled.add(rid)
        if self.opened is not None and self.files is not None and own < len(self.files) and (
                self.opened.name != Path(self.files[own]).name):
            self._release()

    def _read_back(self, file: str, row: int) -> FT.Row:
        """One waiting row, read from the file it lies in. That file is opened to read it and is not where the
        reader is: the reader's own file is restored before anything can wait."""
        own = self.file_idx
        back = self.row_of(self._row_by_name(file, row))
        self.file_idx = own
        return back

    def _row_by_name(self, file: str, row: int) -> dict:
        """One row of `file` by its index (used after a resume to fill the reservoir again)."""
        if self.opened is None or self.opened.name != Path(file).name:
            if self.opened is not None:
                self._release()
            self.files = self._listing()
            if self.files is None or file not in self.files:
                raise FileNotFoundError(f"{file} is in no listing of {self.name}")
            self._open(self.files.index(file))
            self._prepare(self.opened)
        return self._read_rows([row], [(file, row)])[0]

    # -- files -----------------------------------------------------------------------------------------
    def _listing(self) -> list[str] | None:
        """The files of this reader's dataset: from the Hub, or from the buffer when the Hub cannot be
        listed and the stream has been dead long enough. None when neither works (counted, retried)."""
        try:
            files = self.feed.store.files(self.repo, self.folder)
        except Exception:  # noqa: BLE001
            dead = 0.0 if self.dead_since is None else now() - self.dead_since
            if dead >= self.feed.net_dead_s:
                listed = self.feed.store.buffer_files(self.repo, self.folder)
                if listed:
                    return self._mine(listed)
            self.dead_since = self.dead_since or now()
            self.feed.counts["net_fail"] += 1
            return None
        return self._mine(files)

    def _mine(self, files: list[str]) -> list[str]:
        """Of a dataset that holds one language a file, only this language's files; all files otherwise. A synthetic
        file is named by its FIRST row and may hold other languages after it: those rows are passed over in _next."""
        if self.spec["kind"] != "arrow":
            return files
        store = self.feed.store
        if store.fake_root is not None:
            mine = []
            for f in files:
                try:
                    if arrow_head_language(store._fake_path(self.repo, self.folder, f)) == self.lang:
                        mine.append(f)
                except Exception:  # noqa: BLE001  (a file that cannot be read is its own reader's error, in _prepare)
                    if Path(f).stem == self.lang:
                        mine.append(f)
                    continue
            return mine
        pinned = LANG_FILES.get(self.repo, {}).get(self.lang)
        if pinned is None or pinned not in files:
            raise FileNotFoundError(f"no file is pinned for {self.lang} in {self.repo}: {files}")
        return [pinned]

    def _open(self, idx: int) -> bool:
        """Fetch file `idx` of this pass; False when the stream is down and the buffer has nothing."""
        if self.files is None:
            self.files = self._listing()
        if self.files is None or idx >= len(self.files):
            self.fails += 1
            return False
        dead = 0.0 if self.dead_since is None else now() - self.dead_since
        local, from_buffer = self.feed.store.fetch(self.repo, self.folder, self.files[idx], dead >= self.feed.net_dead_s)
        self.dead_since = (self.dead_since or now()) if local is None else None
        if local is None:
            self.feed.counts["net_fail"] += 1
            self.fails += 1
            return False
        self.fails = 0
        self.opened, self.file_idx, self.from_buffer = local, idx, from_buffer
        self.index, self.file_len, self.prepared = None, 0, False
        return True

    def _prepare(self, local: Path) -> None:
        """What this reader needs to know about the open file to read its rows."""
        self.prepared = True
        if self.spec["kind"] == "parquet":
            self.index = language_rows(local, self.spec["lang"], self.lang)
            return
        head = arrow_head_language(local)
        if head != self.lang:
            raise ValueError(f"{local.name} holds {head or 'no'} code, not {self.lang}")
        self.index = None
        self.file_len = sum(b.num_rows for b in arrow_batches(local))

    def _read_rows(self, rows: list[int], where: list[tuple[str, int]]) -> list[dict]:
        """Raw rows: each with old, new, instruction (empty for NextCoder, split later), file, row."""
        if self.spec["kind"] == "arrow":
            out = arrow_rows(self.opened, rows[0], rows[-1] - rows[0] + 1)
            return [dict(old=r["prompt"], new=r["completion"], instr="", file=self.files[self.file_idx], row=rows[0] + i)
                    for i, r in enumerate(out)]
        cols = [self.spec["new"], self.spec["old"], self.spec["instr"]]
        got = read_parquet_rows(self.opened, rows, cols)
        return [dict(old=r[self.spec["old"]] or "", new=r[self.spec["new"]] or "", instr=r[self.spec["instr"]] or "",
                     file=w[0], row=w[1]) for r, w in zip(got, where)]

    def _next_chunk(self) -> None:
        """Read up to a reservoir's worth of rows from the consumed position (arrow files; called only when
        the chunk is empty). `pos` counts the rows consumed: what was only read ahead is read again after a
        resume, and skipped by the served set."""
        last = min(self.pos + RESERVOIR, self._read_count())
        if self.pos >= last:
            return
        rows = list(range(self.pos, last))
        where = [(self.files[self.file_idx], r) for r in rows]
        self.chunk = self._read_rows(rows, where)[::-1]

    def _read_count(self) -> int:
        """How many rows this reader has in the open file (its language's rows, or all of an arrow file)."""
        return self.file_len if self.index is None else len(self.index)

    def _parquet_chunk(self) -> None:
        """Read up to a reservoir's worth of this language's rows from the consumed position (parquet)."""
        wanted = self.index[self.pos:self.pos + RESERVOIR]
        if not wanted:
            return
        where = [(self.files[self.file_idx], r) for r in wanted]
        self.chunk = self._read_rows(wanted, where)[::-1]

    def _release(self) -> None:
        """The open file is finished: the reader lets the transit copy go (the buffer copy stays)."""
        if self.opened is not None:
            self.feed.store.release(self.opened)
        self.opened, self.index, self.file_len, self.prepared = None, None, 0, False

    def _advance(self) -> bool:
        """On to the next file, or the next pass, or dry. True when a file is open."""
        if self.files is None:
            self.files = self._listing()
        if self.files is None:
            return False
        if self.file_idx + 1 < len(self.files):
            self.pos = 0                                 # a new file is read from its first row
            return self._open(self.file_idx + 1)
        if self.pass_no >= FT.MAX_PASSES:
            self.dry = True
            return False
        self.pass_no += 1
        self.pos = 0
        return self._open(0)

    def _next(self) -> FT.Row | None:
        """The next row never served; None when dry. A source whose stream is down waits here."""
        while not self.dry and not self.feed.stop.is_set():
            if self.opened is None and self.files is not None and self.file_idx >= len(self.files):
                self._advance()                    # resumed at the end of the last file of a pass
                continue
            if self.opened is None and not self._open(self.file_idx):
                time.sleep(min(2.0, self.feed.poll_s * 2 ** min(self.fails, 7)))
                continue
            if not self.prepared:
                self._prepare(self.opened)
            if not self.chunk:
                self._parquet_chunk() if self.spec["kind"] == "parquet" else self._next_chunk()
            if not self.chunk:
                self._release()
                self._advance()
                continue
            raw = self.chunk.pop()
            self.pos += 1                                     # a passed-over row is consumed too: the reader never goes back for it
            if self.spec["kind"] == "arrow" and fence_language(raw["old"]) != self.lang:
                self.feed.counts["skipped_other_language"] += 1      # a synthetic file is named by its first row (12 Dec)
                continue
            row = self.row_of(raw)
            if row_key(row) in self.feed.seen:
                self.feed.counts["skipped_seen"] += 1
                continue
            return row
        return None

    def row_of(self, r: dict) -> FT.Row:
        """The row as the pipeline's shape, with the same id from the stream and from the buffer."""
        where = f"{self.name}/{r['file']}"
        if self.spec["kind"] == "arrow":
            instruction, old, new = split_nextcoder(r["old"], r["new"])
            return FT.Row(rid=f"{self.source}|{self.lang}|{where}|{r['row']}", lang=self.lang, source=self.source,
                          new_code=new, old_code=old, instruction=instruction, from_buffer=self.from_buffer,
                          pass_no=self.pass_no)
        return FT.Row(rid=f"{self.source}|{self.lang}|{where}|{r['row']}", lang=self.lang, source=self.source,
                      new_code=r["new"], old_code=r["old"], instruction=r["instr"], from_buffer=self.from_buffer,
                      pass_no=self.pass_no)

    def run(self) -> None:
        try:
            self._refill()
            while not self.feed.stop.is_set():
                row = self._next()
                if row is None:
                    return
                if not self.feed.push(self.source, self.lang, row):
                    return
        except Exception as e:  # noqa: BLE001
            self.feed.fail(f"reader {self.source} {self.name} {self.lang}: {type(e).__name__}: {str(e)[:200]}")


class Feed:
    """Pages through the codebook feeder, edit rows through the readers; one served set for everything."""

    def __init__(self, pages, store: Store, seed: int = 0, net_dead_s: float = 900.0, poll_s: float = 0.5,
                 repositories=None):
        self.pages, self.store, self.net_dead_s, self.poll_s = pages, store, net_dead_s, poll_s
        self.repositories = repositories or REPOSITORIES
        self.lock = threading.Condition()
        self.reservoirs: dict[tuple, collections.deque] = collections.defaultdict(lambda: collections.deque(maxlen=RESERVOIR))
        self.readers: list[Reader] = []
        self.seen: set[int] = set()
        self.served_ids: set = set()                    # (id, pass): a row may return in a later pass
        self.served_at: dict = {}                       # (id, pass) -> which serving it was, since the last resume
        self.returned = 0                               # rows returned since the last resume
        self.repeats: collections.deque = collections.deque(maxlen=REPEAT_MEMORY)   # the last rows offered twice, by name
        self.served: dict[str, int] = collections.Counter()
        self.pending: dict[tuple, list] = {}
        self.refilled: set = set()                   # the waiting rows put back since the last resume
        self.never: set[int] = set()                 # the judge pages, by content
        self.pages_done: set[str] = set()            # languages whose feeder only re-serves pages (stock over)
        self.page_run: dict[str, int] = {lang: 0 for lang in FT.LANGS}     # already-seen pages in a row
        self.counts: dict[str, int] = collections.Counter()
        self.fatal: str | None = None
        self.stop = threading.Event()
        self._make_readers()

    # -- life ------------------------------------------------------------------------------------------
    def start(self) -> None:
        """The reader threads (the readers themselves exist from the start, so a state can be loaded first)."""
        for r in self.readers:
            r.thread = threading.Thread(target=r.run, name=f"read-{r.source}-{r.lang}", daemon=True)
            r.thread.start()

    def _make_readers(self) -> None:
        """One reader a (source, dataset, language)."""
        for source, specs in self.repositories.items():
            for spec in specs:
                for lang in FT.LANGS:
                    self.readers.append(Reader(self, source, spec, lang))

    def close(self) -> None:
        self.stop.set()
        with self.lock:
            self.lock.notify_all()

    def fail(self, text: str) -> None:
        with self.lock:
            self.fatal = self.fatal or text
            self.lock.notify_all()

    # -- reservoirs ------------------------------------------------------------------------------------
    def push(self, source: str, lang: str, row: FT.Row) -> bool:
        """A reader hands one row over; sleeps while the reservoir is full. False when the run is stopping."""
        while not self.stop.is_set():
            with self.lock:
                if len(self.reservoirs[(lang, source)]) < RESERVOIR:
                    self.reservoirs[(lang, source)].append(row)
                    self.lock.notify_all()
                    return True
            if self.fatal:
                return False
            time.sleep(self.poll_s)
        return False

    def have(self, lang: str, source: str) -> bool:
        if source == "pages":
            return self.pages is not None and lang not in self.pages_done and bool(self.pages.buf[lang])
        with self.lock:
            return bool(self.reservoirs[(lang, source)])

    def dry(self, lang: str, source: str) -> bool:
        """True when nothing more will come from (language, source): every reader has read everything it
        may and the reservoir is empty. Pages are never dry."""
        if source == "pages":
            return lang in self.pages_done
        with self.lock:
            left = bool(self.reservoirs[(lang, source)])
        return not left and all(r.dry for r in self.readers if r.lang == lang and r.source == source)

    def take(self, lang: str, source: str, timeout: float = 0.0) -> FT.Row | None:
        """The next row of (language, source); waits up to `timeout` for one; None when nothing came.
        A dry source answers None at once (test A5: the end of a stream never blocks)."""
        if self.dry(lang, source):
            return None
        deadline = time.time() + timeout
        if source == "pages":
            # (the dry run of S6: a feeder re-serving a page made every pages pick wait its whole timeout.) Pages are
            # waited for only while the feeder's buffer is empty; when it holds pages and every one was served
            # before, nothing can come of waiting.
            while True:
                row = self._take_now(lang, source)
                if row is not None:
                    return row
                if self.dry(lang, source) or self.fatal or self.stop.is_set() or time.time() >= deadline:
                    return None
                if self.pages.buf[lang]:
                    return None
                time.sleep(min(self.poll_s, 0.1))
        while True:
            row = self._take_now(lang, source)
            if row is not None:
                return row
            if self.dry(lang, source) or self.fatal or self.stop.is_set() or time.time() >= deadline:
                return None                     # what a dead reader left in its reservoir is served first (A4)
            time.sleep(min(self.poll_s, 0.1))

    def _take_now(self, lang: str, source: str) -> FT.Row | None:
        """One row; a row served before (by id or by content) is skipped and counted, never returned twice."""
        for _ in range(4096):
            row = self._take_page(lang) if source == "pages" else self._take_edit(lang, source)
            if row is None:
                return None
            key = row_key(row)
            twice = (row.rid, row.pass_no) in self.served_ids
            if twice or key in self.seen:
                self.counts["repeated" if twice else "skipped_seen"] += 1
                self.repeats.extend([self._twice(row)] if twice else [])        # RL-5 stops on this: the name says which row
                if source == "pages":
                    # the feeder re-serving a page (the dry run of S6: every pages pick then waited its whole
                    # timeout). A long run of them ends the language's pages; one alone is only a duplicate.
                    self.page_run[lang] += 1
                    if self.page_run[lang] >= PAGE_SKIP_DRY:
                        self.pages_done.add(lang)
                        self.counts[f"pages_done_{lang}"] += 1
                        return None
                continue
            if source == "pages":
                self.page_run[lang] = 0
            self.seen.add(key)
            self.served_ids.add((row.rid, row.pass_no))
            self.served_at[(row.rid, row.pass_no)] = self.returned + 1
            self.returned += 1
            self.served[f"{lang}|{source}"] += 1
            self.counts["from_buffer"] += int(row.from_buffer)
            return row
        return None

    def _take_page(self, lang: str) -> FT.Row | None:
        """One frame of the language through the codebook feeder; a judge page is dropped and counted."""
        item = self.pages.take(lang) if self.pages is not None else None
        if item is None:
            return None
        key, block_no, got, origin, block = item
        tokens = tuple(int(x) for x in block)
        if page_key(tokens) in self.never:
            self.counts["judge_page_blocked"] += 1
            return self._take_page(lang)
        return FT.Row(rid=f"pages|{got}|{key}|{block_no}", lang=got, source="pages", page_tokens=tokens,
                      from_buffer=origin == "reserve")

    def _take_edit(self, lang: str, source: str) -> FT.Row | None:
        with self.lock:
            q = self.reservoirs[(lang, source)]
            if not q:
                return None
            row = q.popleft()
            self.lock.notify_all()
        return row

    def _twice(self, row: FT.Row) -> str:
        """The name of a row offered again: which row, and the two moments (rows returned since the last resume)."""
        return (f"{row.rid} pass {row.pass_no}: served at {self.served_at[(row.rid, row.pass_no)]}, "
                f"again at {self.returned + 1}")

    # -- stock, state, log -----------------------------------------------------------------------------
    def stock(self) -> dict[tuple, int]:
        """Rows left a (language, source): pages by bytes not yet served; edits from the readers plus the rows
        waiting in the reservoir. A reader that read everything it may is dry; its waiting rows are still stock
        (the dry run of S6: three readers dry, 160 rows waiting in each, the stock said 0, the mixer never chose them)."""
        out: dict[tuple, int] = {}
        for lang in FT.LANGS:
            out[(lang, "pages")] = self._page_stock(lang)
            for source in self.repositories:
                out[(lang, source)] = sum(self._reader_stock(r) for r in self.readers if r.lang == lang and r.source == source)
        with self.lock:
            for (lang, source), q in self.reservoirs.items():
                out[(lang, source)] = out.get((lang, source), 0) + len(q)
        return out

    def _page_stock(self, lang: str) -> int:
        if self.pages is None or lang in self.pages_done:
            return 0
        total = sum(sz for _, sz in self.pages.road.cat[lang]) // PAGE_BYTES
        return max(1, total - self.pages.pulled[lang])

    def _reader_stock(self, r: Reader) -> int:
        if r.dry:
            return 0
        left = BIG if r.pass_no < FT.MAX_PASSES or r.files is None else BIG * max(0, len(r.files) - r.file_idx - 1)
        here = max(0, len(r.index) - r.pos) if r.index is not None else max(0, r.file_len - r.pos)
        return min(BIG, left + here)

    def served_counts(self) -> dict[tuple, int]:
        return {(k.split("|")[0], k.split("|")[1]): v for k, v in self.served.items()}

    def state(self) -> dict:
        """Plain types only: it goes into the one checkpoint file next to the weights. The waiting rows of a
        (language, source) are the ones in its queue and the ones a refill that still waits has not put back
        yet: a state saved in that moment resumes with all of them (10 December 2026)."""
        with self.lock:
            waiting = {f"{lang}|{source}": [row.rid for row in q] for (lang, source), q in self.reservoirs.items()}
        for (lang, source), rids in self.pending.items():
            waiting[f"{lang}|{source}"] = waiting.get(f"{lang}|{source}", []) + [
                rid for rid in rids if rid not in self.refilled]
        return {"readers": [r.state() for r in self.readers],
                "waiting": {key: rows for key, rows in waiting.items() if rows}, "served": dict(self.served),
                "seen": sorted(self.seen), "pages_done": sorted(self.pages_done)}

    def load(self, s: dict) -> None:
        if len(s["readers"]) != len(self.readers):
            raise ValueError(f"the checkpoint holds {len(s['readers'])} readers, this feed has {len(self.readers)}")
        for r, rs in zip(self.readers, s["readers"]):
            r.load(rs)
        self.seen = set(int(x) for x in s["seen"])
        self.pages_done = set(s.get("pages_done", []))
        self.page_run = {lang: 0 for lang in FT.LANGS}
        self.served_ids = set()
        self.served_at = {}                        # the moments count from the resume (the names of the last run are gone)
        self.returned = 0
        self.repeats.clear()
        self.served = collections.Counter({k: int(v) for k, v in s["served"].items()})
        for key, rids in s["waiting"].items():
            lang, source = key.split("|")
            self.pending[(lang, source)] = list(rids)

    def stats(self) -> dict:
        """The data part of the update line."""
        with self.lock:
            res = {f"res_{lang}_{source}": len(q) for (lang, source), q in self.reservoirs.items()}
        dry = {f"dry_{r.source}_{r.lang}": int(r.dry) for r in self.readers}
        return {**res, **dry, "repeated": self.counts["repeated"], "from_buffer": self.counts["from_buffer"],
                "repeat_rows": list(self.repeats),
                **{f"c_{k}": v for k, v in sorted(self.counts.items())}, "fatal": int(self.fatal is not None)}
