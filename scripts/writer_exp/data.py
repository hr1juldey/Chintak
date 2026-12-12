"""Pages, spans, the three context arms and batching for W1.

A page is 1,024 token ids (the tiny arm: 64). The arms (design section 3):

  span    the old page with one contiguous span of 10 to 25 percent removed, marked with the body's own
          fill-in-the-middle markers: [fim_prefix] page[:a] [fim_suffix] page[b:] [fim_middle]
  head64  the first 64 tokens of the page followed by [fim_middle]
  none    no context at all

Held-out pages: data/stack_v2/eval_v2.npz (keys python, c, rust; [256, 1024] int32 each). Training pages:
The Stack parquet files under data/stack_v2/dedup/data/<lang>/, read read-only through
codec_v2_data.file_to_blocks, which drops the held-out files by content hash (codec_v2_data.py:57-59, 86).
"""
from __future__ import annotations

import itertools
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import codec_v2_data as D  # noqa: E402

LANGS = ("python", "c", "rust")
ARMS = ("span", "head64", "none")
SPAN_LO, SPAN_HI = 0.10, 0.25
HEAD_TOKENS = 64
HELDOUT_EVERY = 10


@dataclass(frozen=True)
class Markers:
    prefix: int
    suffix: int
    middle: int
    pad: int


# Looked up with the Qwen2.5-Coder tokenizer on 2026-12-05; markers_from_tokenizer re-checks them at run time.
QWEN_FIM = ("<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>", "<|fim_pad|>")


def markers_from_tokenizer(tok) -> Markers:
    """The body's own marker ids. A tokenizer without them (the tiny byte tokenizer) raises."""
    fn = getattr(tok, "convert_tokens_to_ids", None)
    if fn is None:
        raise ValueError("this tokenizer has no convert_tokens_to_ids; pass Markers explicitly")
    ids = [fn(t) for t in QWEN_FIM]
    bad = [t for t, i in zip(QWEN_FIM, ids) if i is None or i < 0]
    if bad:
        raise ValueError(f"tokenizer lacks the markers {bad}")
    return Markers(prefix=ids[0], suffix=ids[1], middle=ids[2], pad=ids[3])


@dataclass(frozen=True)
class Span:
    a: int
    b: int

    @property
    def len(self) -> int:
        return self.b - self.a


def seeded_rng(*key) -> random.Random:
    """A generator that depends only on the key (a string is hashed by sha512 inside CPython, so it is
    the same in every process): a (page, seed) pair always gives the same span."""
    return random.Random(":".join(str(k) for k in key))


def sample_span(page_len: int, rng: random.Random, lo: float = SPAN_LO, hi: float = SPAN_HI) -> Span:
    n = max(1, min(page_len - 1, round(rng.uniform(lo, hi) * page_len)))
    a = rng.randint(0, page_len - n)
    return Span(a, a + n)


def unit_overlaps(span: Span, levels: list, page_len: int) -> torch.Tensor:
    """[sum(levels)] bool: unit j of level k covers the page's token range [j*page_len/L_k, (j+1)*page_len/L_k)
    (level k is the area pool of the remainder at L_k positions, quant.py:399), and overlaps the span when that
    range intersects [a, b). Integer arithmetic throughout."""
    out = []
    for L in levels:
        j = torch.arange(L)
        lo = j * page_len
        hi = (j + 1) * page_len
        out.append((lo < span.b * L) & (hi > span.a * L))
    return torch.cat(out)


def build_context(page: np.ndarray, arm: str, markers: Markers, rng: random.Random | None = None,
                  span: Span | None = None, head: int = HEAD_TOKENS) -> tuple[np.ndarray, Span | None]:
    """The context ids of one page under an arm, and the span (span arm only)."""
    page = np.asarray(page, dtype=np.int64)
    if arm == "span":
        if span is None:
            if rng is None:
                raise ValueError("the span arm needs a span or a seeded rng")
            span = sample_span(len(page), rng)
        sp = span
        parts = ([markers.prefix], page[:sp.a], [markers.suffix], page[sp.b:], [markers.middle])
        return np.concatenate([np.asarray(p, dtype=np.int64) for p in parts]).astype(np.int32), sp
    if arm == "head64":
        return np.concatenate([page[:head], [markers.middle]]).astype(np.int32), None
    if arm == "none":
        return np.zeros(0, dtype=np.int32), None
    raise ValueError(f"unknown arm {arm!r}; one of {ARMS}")


def collate_contexts(ctxs: list[np.ndarray], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad with pad_id to the longest: (ids [B, T] int64, pad [B, T] bool, True at padding)."""
    B = len(ctxs)
    T = max((len(c) for c in ctxs), default=0)
    ids = torch.full((B, T), pad_id, dtype=torch.long)
    pad = torch.ones((B, T), dtype=torch.bool)
    for b, c in enumerate(ctxs):
        if len(c):
            ids[b, :len(c)] = torch.from_numpy(np.asarray(c, dtype=np.int64))
            pad[b, :len(c)] = False
    return ids, pad


def load_eval_pages(data_dir) -> dict[str, np.ndarray]:
    """{lang: [N, ctx] int32} from eval_v2.npz (EvalSet.arrays, codec_v2_data.py:301-302)."""
    z = np.load(Path(data_dir) / "eval_v2.npz")
    out = {l: np.ascontiguousarray(z[l], dtype=np.int32) for l in LANGS if l in z.files}
    if not out:
        raise ValueError(f"eval_v2.npz in {data_dir} holds none of {LANGS}")
    return out


def stack_pages(data_dir, tok, ctx: int, sep_id: int, max_pages: int, langs=LANGS, langs_out: list | None = None) -> np.ndarray:
    """Training pages from The Stack parquet files, read-only, in sorted file order, through the trainer's own
    block cutter (codec_v2_data.file_to_blocks: in-file windows, a quarter as many packed windows, held-out
    files dropped). Stops as soon as max_pages exist. Languages are interleaved by taking one file of each in
    turn so a small max_pages is still mixed. A list given as `langs_out` receives the language of every page
    returned, in order (the file each page was cut from)."""
    if langs_out is not None:
        langs_out[:] = []                                         # the list says the pages returned, whatever it held
    base = Path(data_dir) / "dedup" / "data"
    files = {l: sorted((base / l).glob("*.parquet")) for l in langs}
    if not any(files.values()):
        raise ValueError(f"no parquet files under {base}")
    out, rounds = [], 0
    while len(out) < max_pages and any(rounds < len(files[l]) for l in langs):
        for l in langs:
            if rounds < len(files[l]) and len(out) < max_pages:
                blocks, _, _ = D.file_to_blocks(files[l][rounds], tok, ctx, 0, sep_id)
                out.extend(blocks)
                if langs_out is not None:
                    langs_out.extend([l] * len(blocks))
        rounds += 1
    if not out:
        raise ValueError("the parquet files gave no pages")
    if langs_out is not None:
        langs_out[max_pages:] = []                              # the list ends with the pages returned, and no more
    return np.stack([np.asarray(b, dtype=np.int32) for b in out[:max_pages]])


def _weave(turn: list, stop: int) -> list:
    """[(language, page)] of one round's files: one page of each language in turn, until `stop` pages exist."""
    rows = itertools.zip_longest(*[[(lang, pg) for pg in blocks] for lang, blocks in turn], fillvalue=None)
    return [x for row in rows for x in row if x is not None][:stop]


def stack_pages_mixed(data_dir, tok, ctx: int, sep_id: int, max_pages: int, langs=LANGS, langs_out: list | None = None) -> np.ndarray:
    """Training pages from The Stack parquet files, read-only, a page of each language in turn, through the trainer's
    own block cutter: as near as can be to a third of the pages from each language's files in sorted order.
    `stack_pages` fills its budget with the first file's blocks before the next language's turn (measured 12 Dec
    13:34: its 6,240 pages are all Python, from one shard). A list given as `langs_out` receives a language a page."""
    base = Path(data_dir) / "dedup" / "data"
    files = {l: sorted((base / l).glob("*.parquet")) for l in langs}
    if not any(files.values()):
        raise ValueError(f"no parquet files under {base}")
    out, rounds = [], 0
    while len(out) < max_pages and any(rounds < len(files[l]) for l in langs):
        turn = [(l, D.file_to_blocks(files[l][rounds], tok, ctx, 0, sep_id)[0]) for l in langs if rounds < len(files[l])]
        out += _weave(turn, max_pages - len(out))
        rounds += 1
    if not out:
        raise ValueError("the parquet files gave no pages")
    out = out[:max_pages]
    if langs_out is not None:
        langs_out[:] = [lang for lang, _ in out]
    return np.stack([np.asarray(b, dtype=np.int32) for _, b in out])


def split_by_index(n: int, every: int = HELDOUT_EVERY) -> tuple[np.ndarray, np.ndarray]:
    """Held-out split by page index: every `every`-th page is held out and never trains."""
    idx = np.arange(n)
    return idx[idx % every != 0], idx[idx % every == 0]


def eval_pages_array(eval_pages: dict[str, np.ndarray], per_lang: int) -> tuple[np.ndarray, list[str]]:
    """The first per_lang pages of each language, stacked, with the language of each row."""
    pages, langs = [], []
    for l, arr in eval_pages.items():
        take = arr[:per_lang]
        pages.append(take)
        langs.extend([l] * len(take))
    return np.concatenate(pages), langs


@dataclass
class TrainItems:
    """The training pool: one item is (page index, span seed). The none arm has one item per page with seed 0."""
    n_pages: int
    arm: str
    span_seeds: int

    def pool(self) -> list[tuple[int, int]]:
        seeds = [0] if self.arm != "span" else list(range(self.span_seeds))
        return [(p, s) for p in range(self.n_pages) for s in seeds]

    def sample(self, batch: int, rng: random.Random) -> list[tuple[int, int]]:
        pool = self.pool()
        return [pool[rng.randrange(len(pool))] for _ in range(batch)]
