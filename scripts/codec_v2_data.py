"""Data road for codebook v2 (owner's order, 2026-12-04 23:25).

STREAM FIRST, THREE LANGUAGES AT ONCE. One producer thread per language (python, c, rust) fetches
its next parquet file from Hugging Face into a transit folder (at most one file per language,
about 0.2 GB each), tokenizes it with the Qwen2.5-Coder tokenizer, cuts it into blocks that never
cross a file boundary and appends them to that language's buffer. The trainer's batch is served
from the three buffers by largest deficit against TARGET: the next block always comes from the
language furthest below its share of the blocks served so far, so every update is close to
50 percent Python, 35 C, 15 Rust, and a language that ran dry catches up by itself.

THE RESERVE is the owner's 20 GB of complete parquet files in data/stack_v2/dedup. It is never
read while the network feeds the buffers. Only when the buffers run low AND no download has
succeeded for a while does the feeder read reserve files. Each reserve file taken is replaced when the network
is back by the next file of the same language that training has not seen (never the file already
trained on), so the reserve returns to its size. Every take and every replacement is one line in
data/stack_v2/reserve_ledger.jsonl.

Resume loses nothing: a checkpoint records which files were fetched but not yet consumed by the
trainer and from which block; on resume each language's thread produces its own unfinished file
again first.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import random
import shutil
import threading
import time
from pathlib import Path

import numpy as np

LANGS = ("python", "c", "rust")
TARGET = {"python": 0.50, "c": 0.35, "rust": 0.15}
REPO = "bigcode/the-stack-dedup"
SEP_ID = 151643                              # Qwen <|endoftext|>, between packed short files
MIN_CHARS, MAX_CHARS = 40, 400_000
PACKED_FRACTION = 0.25                       # packed short-file blocks per in-file block
EVAL_PER_LANG = 256                          # held-out whole windows per language
CTRL = set("\n\t\r\x0c\x0b")


def log(msg: str) -> None:
    print(f"[data {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def clean(s: str) -> bool:
    if len(s) < MIN_CHARS or len(s) > MAX_CHARS or "\x00" in s:
        return False
    head = s[:4000]
    return sum(1 for ch in head if ord(ch) < 32 and ch not in CTRL) <= 0.03 * len(head)


def heldout(content: str) -> bool:
    """One file in 256, by content: its windows are only ever used for measuring, never for training."""
    return int(hashlib.sha1(content.encode("utf-8", "ignore")).hexdigest()[:4], 16) % 256 == 0


def file_to_blocks(path, tok, ctx: int, eval_need: int = 0, sep_id: int = SEP_ID):
    """Blocks of `ctx` token ids from one parquet file. Returns (train_blocks, eval_blocks, stats).

    A block never crosses a file. Files of ctx tokens or more give whole in-file windows (all of
    them). Short files and remainders are packed head to tail with a separator, at most one packed
    block per three in-file blocks. The block order inside the file is a fixed shuffle by path, so
    "the first N blocks" means the same blocks on every machine and after every resume."""
    import pyarrow.parquet as pq

    inb, evalc, packed, buf = [], [], [], []
    st = collections.Counter()
    pf = pq.ParquetFile(str(path))
    for g in range(pf.metadata.num_row_groups):
        docs = pf.read_row_group(g, columns=["content"]).column("content").to_pylist()
        keep = [(d, heldout(d)) for d in docs if clean(d)]
        st["docs"] += len(docs)
        st["dropped"] += len(docs) - len(keep)
        held = [d for d, h in keep if h]
        st["heldout_docs"] += len(held)
        if eval_need > 0 and held:
            for ids in tok(held, add_special_tokens=False)["input_ids"]:
                for i in range(len(ids) // ctx):
                    if len(evalc) < eval_need:
                        evalc.append(np.array(ids[i * ctx:(i + 1) * ctx], dtype=np.int32))
        use = [d for d, h in keep if not h]
        if not use:
            continue
        for ids in tok(use, add_special_tokens=False)["input_ids"]:
            st["tokens"] += len(ids)
            n = len(ids) // ctx
            inb.extend(ids[i * ctx:(i + 1) * ctx] for i in range(n))
            piece = ids[n * ctx:]
            if piece:                              # a short file, or the tail of a long one
                buf.extend(piece)
                buf.append(sep_id)
                while len(buf) >= ctx:
                    packed.append(buf[:ctx])
                    del buf[:ctx]
    keep_packed = packed[:int(len(inb) * PACKED_FRACTION)]
    blocks = inb + keep_packed
    random.Random(str(path)).shuffle(blocks)
    st["blocks_infile"], st["blocks_packed"] = len(inb), len(keep_packed)
    st["blocks"] = len(blocks)
    arr = [np.array(b, dtype=np.int32) for b in blocks]
    return arr, evalc, dict(st)


def catalog(revision: str | None = None, fake_root: str | None = None) -> dict:
    """{lang: [(repo_path, size_bytes), ...]} in path order, plus the revision it belongs to."""
    cat = {"rev": revision or "fake"}
    if fake_root:
        for lang in LANGS:
            cat[lang] = sorted((f"data/{lang}/{p.name}", p.stat().st_size)
                               for p in (Path(fake_root) / "data" / lang).glob("*.parquet"))
        return cat
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import HfApi

    api = HfApi()
    sha = revision or api.dataset_info(REPO).sha
    cat["rev"] = sha
    for lang in LANGS:
        cat[lang] = sorted((f.path, f.size) for f in api.list_repo_tree(
            REPO, repo_type="dataset", revision=sha, path_in_repo=f"data/{lang}", recursive=False)
            if f.path.endswith(".parquet"))
    return cat


class Fetcher:
    """One file of the corpus into a local folder. `fake_root` copies instead (tests, offline)."""

    def __init__(self, rev: str, fake_root: str | None = None):
        self.rev, self.fake_root = rev, fake_root

    def fetch(self, path: str, dest: Path) -> Path:
        dest.mkdir(parents=True, exist_ok=True)
        if self.fake_root:
            dst = dest / path
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(self.fake_root) / path, dst)
            return dst
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(REPO, path, repo_type="dataset", revision=self.rev,
                                    local_dir=str(dest)))


class Road:
    """Where the stream is. Pure logic, JSON state: order, mixture, reserve takes, replacements."""

    def __init__(self, cat: dict, seed: int, state: dict | None = None):
        self.cat, self.seed = cat, seed
        self.cursor = {l: 0 for l in LANGS}
        self.epoch = {l: 0 for l in LANGS}
        self.served = {l: 0 for l in LANGS}       # catalog bytes of the files advanced per language
        self.reserved: set[str] = set()
        self.pending: list[list] = []             # [lang, taken_path, replacement_path or None]
        self.used = self.replaced = 0
        if state:
            self.load(state)

    def size(self, lang: str, path: str) -> int:
        return dict(self.cat[lang]).get(path, 0)

    def order(self, lang: str) -> list[str]:
        paths = [p for p, _ in self.cat[lang]]
        random.Random(f"{self.seed}:{lang}:{self.epoch[lang]}").shuffle(paths)
        return paths

    def pick_lang(self) -> str:
        """Whichever language is furthest below its share of what has been served so far."""
        tot = sum(self.served.values()) or 1
        return max(LANGS, key=lambda l: TARGET[l] - self.served[l] / tot)

    def _advance(self, lang: str) -> str:
        """Next file of a language in its shuffled order. Files in the reserve, and files taken from it
        and awaiting replacement, are skipped for one full sweep; if the whole language is in the
        reserve (Rust: all 21 files), the sweep ends and a reserve file is streamed like any other,
        from Hugging Face, without touching the copy in the reserve."""
        n = len(self.cat[lang])
        skip = self.reserved | {e[1] for e in self.pending}
        p = None
        for attempt in range(2 * n + 2):
            o = self.order(lang)
            if self.cursor[lang] >= len(o):
                self.epoch[lang] += 1
                self.cursor[lang] = 0
                o = self.order(lang)
            cand = o[self.cursor[lang]]
            self.cursor[lang] += 1
            if cand not in skip or (attempt >= n and cand not in {e[1] for e in self.pending}):
                p = cand
                break
        if p is None:
            raise RuntimeError(f"{lang}: every file is taken from the reserve and awaiting replacement")
        return p

    def next_file(self, lang: str) -> str:
        """Next file of one language in its shuffled order (the producer threads, one per language)."""
        p = self._advance(lang)
        self.served[lang] += self.size(lang, p)
        return p

    def next_stream(self) -> tuple[str, str]:
        """The language furthest below its byte share, and its next file (tests, the reserve)."""
        lang = self.pick_lang()
        return lang, self.next_file(lang)

    def take_reserve(self, lang: str, skip: set | frozenset = frozenset()) -> str | None:
        """The first reserved file of a language that is neither finished by training nor still being
        served. The owner's rule of 5 December 2026: the reserve never feeds one file twice."""
        c = sorted(p for p in self.reserved if p.startswith(f"data/{lang}/") and p not in skip)
        if not c:
            return None
        p = c[0]
        self.reserved.discard(p)
        self.served[lang] += self.size(lang, p)
        self.pending.append([lang, p, None])
        self.used += 1
        return p

    def take_replacement(self) -> tuple[str, str, str]:
        """The replacement is the next file of the language that is neither in the reserve nor already
        taken. A language whose every file is in the reserve has none, so the taken part itself is put
        back: the reserve is whole again, with the same file."""
        lang, old, new = self.pending[0]
        if new is None:
            olds = {e[1] for e in self.pending}
            for _ in range(len(self.cat[lang])):
                cand = self._advance(lang)
                if cand not in self.reserved and cand not in olds:
                    new = cand
                    break
            self.pending[0][2] = new or old
            self.reserved.add(new or old)
        return lang, old, self.pending[0][2]

    def state(self) -> dict:
        return {"rev": self.cat["rev"], "cursor": self.cursor, "epoch": self.epoch, "served_bytes": self.served,
                "reserved": sorted(self.reserved), "pending": self.pending, "used": self.used,
                "replaced": self.replaced}

    def load(self, s: dict) -> None:
        if s.get("rev") != self.cat["rev"]:
            raise ValueError(f"checkpoint was cut on corpus revision {s.get('rev')} but the catalog is "
                             f"{self.cat['rev']}; refusing to mix revisions")
        for k in ("cursor", "epoch", "served"):
            getattr(self, k).update(s["served_bytes" if k == "served" else k])
        self.reserved, self.pending = set(s["reserved"]), [list(x) for x in s["pending"]]
        self.used, self.replaced = s["used"], s["replaced"]


class EvalSet:
    """Held-out whole windows, 256 per language. Saved after every addition (eval_v2.npz), so a restart
    keeps the same windows and the hourly number stays comparable. Complete = frozen for good."""

    def __init__(self, data_dir: Path, per_lang: int = EVAL_PER_LANG):
        self.path = data_dir / "eval_v2.npz"
        self.per_lang = per_lang
        self.blocks: dict[str, list] = {l: [] for l in LANGS}
        if self.path.exists():
            z = np.load(self.path)
            for l in LANGS:
                if l in z.files:
                    self.blocks[l] = [z[l][i] for i in range(len(z[l]))]
            log(f"eval set loaded: " + ", ".join(f"{l} {len(self.blocks[l])}" for l in LANGS))

    @property
    def frozen(self) -> bool:
        return all(len(self.blocks[l]) >= self.per_lang for l in LANGS)

    def need(self, lang: str) -> int:
        return 0 if self.frozen else self.per_lang - len(self.blocks[lang])

    def add(self, lang: str, blocks: list) -> None:
        """Append the held-out pages this set does not hold yet, at most up to per_lang. A file that is cut a
        second time (a restart) offers its first pages again; a page already present is skipped, never counted
        twice (until 2026-12-05 it was: the Rust set held one page twice after a restart)."""
        if self.frozen or not blocks:
            return
        seen = {np.ascontiguousarray(b).tobytes() for b in self.blocks[lang]}
        room = self.per_lang - len(self.blocks[lang])
        fresh = []
        for b in blocks:
            k = np.ascontiguousarray(b).tobytes()
            if k not in seen:
                seen.add(k)
                fresh.append(b)
                if len(fresh) == room:
                    break
        if not fresh:
            return
        self.blocks[lang].extend(fresh)
        tmp = self.path.with_name("eval_v2.tmp.npz")
        np.savez(tmp, **{l: np.stack(self.blocks[l]) for l in LANGS if self.blocks[l]})
        os.replace(tmp, self.path)
        if self.frozen:
            log(f"eval set complete and frozen: {self.per_lang} windows x {len(LANGS)} languages -> {self.path}")

    def arrays(self) -> dict[str, np.ndarray]:
        return {l: np.stack(self.blocks[l]) for l in LANGS if self.blocks[l]}


class Feeder:
    """One producer thread per language (download, cut, buffer), the reserve watch, and the mixer in get()."""

    def __init__(self, road: Road, fetcher: Fetcher, tok, ctx: int, transit: Path, reserve: Path,
                 ledger: Path, evalset: EvalSet | None = None, lookahead: int = 8192, low: int = 8192,
                 net_dead_s: float = 1200.0, disk_floor_gb: float = 20.0, sep_id: int = SEP_ID,
                 poll_s: float = 5.0, warmup_s: float = 0.0):
        self.road, self.fetcher, self.tok, self.ctx = road, fetcher, tok, ctx
        self.transit, self.reserve, self.ledger, self.evalset = transit, reserve, ledger, evalset
        self.lookahead, self.low, self.net_dead_s, self.disk_floor, self.sep_id = lookahead, low, net_dead_s, disk_floor_gb, sep_id
        self.poll_s, self.ready_at = poll_s, time.time() + warmup_s
        self.buf: dict[str, collections.deque] = {l: collections.deque() for l in LANGS}   # blocks waiting, per language
        self.pulled: dict[str, int] = {l: 0 for l in LANGS}        # blocks served per language in this process
        self.dry: dict[str, int] = {l: 0 for l in LANGS}           # times the language next in line had no block
        self.finished: set[str] = set()           # files whose last block was served: never again from the reserve
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.road_lock = threading.Lock()
        self.tok_lock = threading.Lock()
        self.open: collections.OrderedDict[str, dict] = collections.OrderedDict()
        self.replay: dict[str, list[dict]] = {l: [] for l in LANGS}   # unfinished files from the checkpoint, per language
        self.last_ok, self.net_down, self.errors = time.time(), False, 0
        self.down = {l: False for l in LANGS}          # per language: is its producer failing
        self.files = collections.Counter()
        self.real = {l: 0 for l in LANGS}          # real tokens produced per language
        self.last_source = "none"
        self.last_lang = "none"
        self.last_lang_counts: dict = {}
        self.last_items: list = []                 # the items of the last batch served (file key, block number), for tests
        if not road.reserved:                      # fresh start: whatever sits in the reserve is the reserve
            known = {p for l in LANGS for p, _ in road.cat[l]}
            for p in self.reserve.glob("data/*/*.parquet"):
                path = f"data/{p.parent.name}/{p.name}"
                if path in known:
                    road.reserved.add(path)
                else:
                    log(f"reserve file {path} is not in the catalog; ignored")
        self.t_stream = {l: threading.Thread(target=self._produce, args=(l,), name=f"stream-{l}", daemon=True)
                         for l in LANGS}
        self.t_reserve = threading.Thread(target=self._reserve, name="reserve", daemon=True)

    # -- production --------------------------------------------------------------------------
    def _ledger(self, event: str, lang: str, path: str, new: str | None = None) -> None:
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        with open(self.ledger, "a") as f:
            f.write(json.dumps({"t": time.strftime("%Y-%m-%d %H:%M:%S"), "event": event, "lang": lang,
                                "path": path, "replacement": new, "reserve_gb": round(self.reserve_gb(), 3)}) + "\n")

    def reserve_gb(self) -> float:
        return sum(p.stat().st_size for p in self.reserve.glob("data/*/*.parquet")) / 1e9

    def _emit(self, lang: str, path: str, source: str, skip: int = 0) -> int:
        local = self.reserve / path if source == "reserve" else self.fetcher.fetch(path, self.transit)
        if source == "reserve" and not local.exists():
            log(f"reserve file {Path(path).name} is no longer on disk (already replaced); "
                f"{self.open.get(f'reserve:{path}', {}).get('produced', 0)} blocks skipped")
            with self.lock:
                self.open.pop(f"reserve:{path}", None)
            return 0
        need = self.evalset.need(lang) if self.evalset else 0
        with self.tok_lock:
            blocks, ev, st = file_to_blocks(local, self.tok, self.ctx, need, self.sep_id)
        if ev and self.evalset is not None:
            with self.lock:
                self.evalset.add(lang, ev)
        if source == "stream" and self.fetcher.fake_root is None:
            local.unlink(missing_ok=True)
        blocks = blocks[skip:]
        key = f"{source}:{path}"
        with self.lock:
            if blocks:
                # absolute positions in the file: a replay starts its count at `skip`, so the next checkpoint's
                # restart point is again an index into the whole file (before 2026-12-05 it was relative to the
                # replay, and a second restart on the same file re-served blocks)
                self.open[key] = dict(lang=lang, path=path, source=source, produced=skip + len(blocks), consumed=skip)
            self.files[source] += 1
            self.real[lang] += st["tokens"]
            self.buf[lang].extend((key, skip + i, lang, source, b) for i, b in enumerate(blocks))
        log(f"{source} {lang} {Path(path).name}: {st['docs']} files, {st['dropped']} dropped, "
            f"{st['heldout_docs']} held out, {st['tokens']:,} tokens, {st['blocks_infile']} in-file + "
            f"{st['blocks_packed']} packed blocks" + (f" (from block {skip})" if skip else "")
            + f", buffer {lang} {len(self.buf[lang])} blocks")
        return len(blocks)

    def _replacements(self) -> None:
        while self.road.pending and not self.stop.is_set():
            lang, old, new = self.road.pending[0]
            with self.lock:
                if f"reserve:{old}" in self.open:      # its blocks are still waiting in the queue
                    return
            with self.road_lock:
                new = self.road.take_replacement()[2]
            local, size = self.reserve / new, self.road.size(lang, new)
            if new == old:
                if not local.exists() or (size and local.stat().st_size != size):
                    self.fetcher.fetch(new, self.reserve)      # put the same part back
            else:
                self.fetcher.fetch(new, self.reserve)
            got = local.stat().st_size
            if size and got != size:
                if new != old:
                    local.unlink(missing_ok=True)
                raise IOError(f"replacement {new} is {got} bytes, catalog says {size}")
            if new != old:
                (self.reserve / old).unlink(missing_ok=True)
            with self.road_lock:
                self.road.pending.pop(0)
                self.road.replaced += 1
            self.files["replenished"] += 1
            self._ledger("replenish", lang, old, new)
            log(f"reserve replenished: {Path(old).name} was used for training, "
                + (f"replaced by {Path(new).name}" if new != old else
                   "and the same file was put back (this language has no other file)")
                + f"; reserve {self.reserve_gb():.2f} GB")

    def _produce(self, lang: str) -> None:
        """One producer per language: its unfinished file from the checkpoint first, then keep this language's
        buffer above the lookahead by fetching its next file. A failure backs off this thread only."""
        back, todo = 30.0, self.replay[lang]
        while not self.stop.is_set():
            try:
                if todo:
                    r = todo.pop(0)
                    self._emit(r["lang"], r["path"], r["source"], r["first"])
                    self.last_ok, back = time.time(), 30.0
                    continue
                while (not self.stop.is_set()
                       and shutil.disk_usage(self.transit.parent).free < self.disk_floor * 1e9):
                    log(f"disk below {self.disk_floor:.0f} GB floor, waiting")
                    time.sleep(120)
                while not self.stop.is_set() and len(self.buf[lang]) > self.lookahead:
                    time.sleep(self.poll_s)
                if self.stop.is_set():
                    return
                with self.road_lock:
                    p = self.road.next_file(lang)
                self._emit(lang, p, "stream")
                was_down, self.last_ok, back = self.down[lang], time.time(), 30.0
                self._set_down(lang, False)
                if was_down:
                    log(f"network is back ({lang})")
            except Exception as e:  # noqa: BLE001
                self.errors += 1
                self._set_down(lang, True)
                log(f"stream error [{lang}] ({type(e).__name__}: {str(e)[:160]}); retry in {back:.0f} s")
                time.sleep(back)
                back = min(back * 2, 600.0)

    def _set_down(self, lang: str, down: bool) -> None:
        """One language's producer failed or recovered; the network counts as down only when all three fail."""
        with self.lock:
            self.down[lang] = down
            self.net_down = all(self.down.values())

    def _reserve(self) -> None:
        warned = False
        while not self.stop.is_set():
            time.sleep(self.poll_s)
            self._replacements()
            starving = self.buffered() < self.low and time.time() - self.last_ok > self.net_dead_s
            if not starving:
                warned = False
                continue
            with self.lock:
                skip = self.finished | {r["path"] for r in self.open.values()}
            with self.road_lock:
                path = self.road.take_reserve(self.road.pick_lang(), skip)
                if path is None:
                    path = next((p for l in LANGS for p in [self.road.take_reserve(l, skip)] if p), None)
            if path is None:
                if not warned:
                    log("buffers low, network down, and the reserve has no file that training has not finished")
                    warned = True
                time.sleep(60.0)
                continue
            lang = path.split("/")[1]
            self._ledger("consume", lang, path)      # written before the file is read, never after
            try:
                self._emit(lang, path, "reserve")
                log(f"RESERVE USED: {Path(path).name} read for training; it is replaced when the "
                    f"network returns. Reserve {self.reserve_gb():.2f} GB")
            except Exception as e:  # noqa: BLE001
                self.errors += 1
                log(f"reserve error ({type(e).__name__}: {str(e)[:160]})")
                time.sleep(60.0)

    # -- trainer side ------------------------------------------------------------------------
    def start(self) -> None:
        for t in self.t_stream.values():
            t.start()
        self.t_reserve.start()

    def buffered(self) -> int:
        with self.lock:
            return sum(len(b) for b in self.buf.values())

    def _warm(self) -> bool:
        """Until ready_at nothing is served unless every language holds a block, so the first batch is mixed."""
        return time.time() >= self.ready_at or all(self.buf[l] for l in LANGS)

    def _due(self) -> str | None:
        """The language furthest below its share of the blocks served so far, among those holding a block.
        Called under self.lock. A language next in line with an empty buffer is counted in self.dry and
        skipped; its deficit stays, so it is served first when its blocks arrive."""
        ready = [l for l in LANGS if self.buf[l]]
        if not ready:
            return None
        tot = sum(self.pulled.values()) or 1
        deficit = {l: TARGET[l] - self.pulled[l] / tot for l in LANGS}
        want = max(LANGS, key=lambda l: deficit[l])
        if want not in ready:
            self.dry[want] += 1
        return max(ready, key=lambda l: deficit[l])

    def take(self, lang: str):
        """The next block of ONE language, for a mixer that chooses the language itself (the write side,
        8 December 2026). None when that language's buffer is empty. Counted exactly like a served block."""
        with self.lock:
            if not self.buf[lang]:
                return None
            item = self.buf[lang].popleft()
            self._served(item)
        return item

    def _served(self, item) -> None:
        """Count one served block against its file. Called under self.lock."""
        self.pulled[item[2]] += 1
        r = self.open.get(item[0])
        if r is None:
            return
        r["consumed"] += 1
        if r["consumed"] >= r["produced"]:
            self.open.pop(item[0], None)
            self.files["consumed"] += 1
            self.finished.add(r["path"])

    def get(self, n: int, timeout: float = 30.0):
        """Up to n blocks in mixture order. Waits up to `timeout` for the first block; after that, whatever is
        buffered is served. Nothing pulled is ever dropped. None means nothing was buffered in time."""
        out, deadline = [], time.time() + timeout
        while len(out) < n and not self.stop.is_set():
            with self.lock:
                lang = self._due() if self._warm() else None
                item = self.buf[lang].popleft() if lang else None
                if item is not None:
                    self._served(item)
            if item is None:
                if out or time.time() >= deadline:
                    break
                time.sleep(min(self.poll_s, 0.2))
                continue
            out.append(item)
            self.last_source, self.last_lang = item[3], item[2]
        self.last_lang_counts = dict(collections.Counter(it[2] for it in out))
        self.last_items = out
        return np.stack([it[4] for it in out]) if out else None

    def unserved(self) -> list[dict]:
        with self.lock:
            return [dict(lang=r["lang"], path=r["path"], source=r["source"], first=r["consumed"])
                    for r in self.open.values() if r["consumed"] < r["produced"]]

    def state(self) -> dict:
        return {"road": self.road.state(), "unserved": self.unserved(), "finished": sorted(self.finished)}

    def mark_finished(self, paths) -> None:
        """Files training finished before this rule existed (one list, finished_files.txt next to the run)."""
        self.finished |= set(paths)

    def resume(self, s: dict) -> None:
        self.finished |= set(s.get("finished", []))
        self.replay = {l: [dict(x) for x in s["unserved"] if x["lang"] == l] for l in LANGS}
        n = sum(len(v) for v in self.replay.values())
        log(f"resuming data: {n} file(s) were fetched but not fully consumed; they are produced again first ("
            + ", ".join(f"{l} {len(self.replay[l])}" for l in LANGS) + ")")

    def stats(self) -> dict:
        tot = sum(self.real.values()) or 1
        served = sum(self.pulled.values()) or 1
        return {"reserve_gb": round(self.reserve_gb(), 3), "queue_blocks": self.buffered(),
                **{f"buffer_{l}": len(self.buf[l]) for l in LANGS},
                **{f"served_{l}": round(self.pulled[l] / served, 4) for l in LANGS},
                **{f"dry_{l}": self.dry[l] for l in LANGS},
                "net_up": 0.0 if self.net_down else 1.0,
                "source_reserve": 1.0 if self.last_source == "reserve" else 0.0,
                "reserve_taken": self.road.used, "reserve_replaced": self.road.replaced,
                "reserve_pending": len(self.road.pending), "stream_files": self.files["stream"],
                "files_consumed": self.files["consumed"], "stream_errors": self.errors,
                "tokens_fetched": tot,
                **{f"share_{l}": round(self.real[l] / tot, 4) for l in LANGS},
                **{f"epoch_{l}": self.road.epoch[l] for l in LANGS}}
