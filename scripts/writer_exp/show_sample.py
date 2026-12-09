"""--show: NCM codes as Python, C and Rust text (the plan: docs/design/SHOW_FLAG_2026-12-09.md).

The pure parts of the debugging flag of `writer_train.py --show N`: which judge pages are written, the
text of one page, the file. Nothing here touches the card, a weight or a random draw: the body's own
codes come in as they are and the readout is passed in as a call. An NCM code is never Python code; this
module only turns one into the other for a person to read, and it judges nothing."""
from __future__ import annotations

import time
from collections import deque
from itertools import groupby
from pathlib import Path

SNAP_LEVELS = (32, 36, 40)   # the picture developing: the hole read out after these levels, on the body's own codes
EDGE = 24                    # tokens of the page shown before and after the hole


def pick_pages(langs: list, nonpad: list, n: int) -> list[int]:
    """Which of the free-writing pages to show: a language at a time (in order of first appearance), the fullest
    hole first inside a language. A page whose hole is all padding waits until its language has nothing else."""
    if len(langs) != len(nonpad):
        raise ValueError(f"pick_pages: {len(langs)} languages and {len(nonpad)} counts disagree")
    want = min(max(int(n), 0), len(langs))
    order = list(dict.fromkeys(langs))
    queues = [deque(sorted((i for i, g in enumerate(langs) if g == lang), key=lambda i: (-nonpad[i], i))) for lang in order]
    picked, turn = [], 0
    while len(picked) < want:
        live = [i for i in range(len(queues)) if queues[i]]
        if not live:
            break
        turn = next(i for i in live if i >= turn) if any(i >= turn for i in live) else live[0]
        picked.append(queues[turn].popleft())
        turn += 1
    return picked


def panel(decode, ids, pad: int | None = None) -> str:
    """The text of one panel from its token ids. A run of three or more pad tokens is written once with its
    count; anything else is the decode of the whole ids, as the tokenizer gives it. A decode that raises is
    written (DECODE FAILED), never raised: a debugging file must still appear."""
    ids = [int(x) for x in ids]
    if not ids:
        return "(empty)"
    try:
        runs = [len(list(g)) for is_pad, g in groupby(ids, key=lambda t: t == pad) if is_pad]
        if not runs or max(runs) < 3:
            return decode(ids).strip()
        pad_text = decode([pad]).strip()
        parts = [f"{pad_text} x{len(list(g))}" if is_pad else decode(list(g))
                 for is_pad, g in groupby(ids, key=lambda t: t == pad)]
        return " ".join(p.strip() for p in parts if p.strip())
    except Exception as e:  # noqa: BLE001
        return f"DECODE FAILED: {type(e).__name__}: {e}"


def file_text(step: int, at: str, blocks: list[str]) -> str:
    """The whole file: one line (the step, the time, how many pages), then a block a page. The clock sits in
    that first line only, so two runs of one step differ in nothing else."""
    pages = f"{len(blocks)} page" if len(blocks) == 1 else f"{len(blocks)} pages"
    head = f"CHINTAK WRITER, step {step}, {at}: {pages} shown. NCM codes read out as text, for debugging; a judge of nothing."
    return head + "\n\n" + "\n\n".join(b.strip() for b in blocks) + "\n"


def write(out: Path, step: int, text: str) -> Path:
    """<out>/examples/show_step_<step>_<time>.txt. An earlier file of the same second keeps its place: the new
    one gets a number."""
    folder = Path(out) / "examples"
    folder.mkdir(parents=True, exist_ok=True)
    base = folder / f"show_step_{step}_{time.strftime('%Y%m%dT%H%M%S')}"
    path, n = base.with_suffix(".txt"), 1
    while path.exists():
        n += 1
        path = base.with_name(f"{base.name}_{n}.txt")
    path.write_text(text, encoding="utf-8")
    return path


def _ints(x) -> list[int]:
    return [int(v) for v in (x.tolist() if hasattr(x, "tolist") else x)]


def _row(c, j):
    one = c[j]
    return one.clone() if hasattr(one, "clone") else list(one)


def snapshots(codes_rows, span, cum, readout) -> list:
    """The hole read out after each snapshot level, on the codes given (so after level 32 the body's own codes
    of 28 to 32 and nothing above). A readout that raises is written in place of its text."""
    out = []
    for lv in SNAP_LEVELS:
        try:
            out.append(readout(cum(codes_rows, lv)[:, span.a:span.b])[0])
        except Exception as e:  # noqa: BLE001
            out.append(f"READOUT FAILED: {type(e).__name__}: {e}")
    return out


class Show:
    """What one judge keeps for the flag: the shown pages' tokens and the body's own codes, then the text.
    `free_write` calls `choose` once and `keep` a batch; it changes nothing it is given."""

    def __init__(self, n: int, span, pad: int, taught: tuple):
        self.n, self.span, self.pad, self.taught = int(n), span, int(pad), tuple(taught)
        self.langs: list[str] = []
        self.picked: list[int] = []
        self.kept: dict[int, dict] = {}

    def choose(self, pages, langs) -> None:
        """Which of the free-writing pages (the list `pages`, their languages `langs`) are shown."""
        self.langs = [str(g) for g in langs]
        nonpad = [sum(1 for t in pg[self.span.a:self.span.b] if int(t) != self.pad) for pg in pages]
        self.picked = pick_pages(self.langs, nonpad, self.n)

    def keep(self, sl: slice, pages, own_t, teach_t, codes) -> None:
        """One batch of the walk: a shown page's tokens as they were counted, and the codes as they were left."""
        for j in range(len(pages)):
            pos = sl.start + j
            if pos in self.picked:
                self.kept[pos] = {"page": _ints(pages[j]), "own": _ints(own_t[j]), "teach": _ints(teach_t[j]),
                                  "codes": [_row(c, j) for c in codes]}

    def block(self, pos: int, decode, cum, readout) -> str:
        k = self.kept[pos]
        a, b, page = self.span.a, self.span.b, k["page"]
        wide = b - a
        right = [round(100.0 * sum(x == y for x, y in zip(k[key], page[a:wide + a])) / max(1, wide), 2) for key in ("own", "teach")]
        lines = [f"PAGE {self.picked.index(pos) + 1} OF {len(self.picked)}: {self.langs[pos]}, a judge page, never served",
                 f"BEFORE THE HOLE: {panel(decode, page[max(0, a - EDGE):a], self.pad)}",
                 f"AFTER THE HOLE: {panel(decode, page[b:b + EDGE], self.pad)}",
                 f"WHAT THE BODY WROTE (its own codes, levels {self.taught[0]} to {self.taught[-1]}): {panel(decode, k['own'])}",
                 "THE PICTURE DEVELOPING (the same codes, read out earlier):"]
        lines += [f"   after level {lv}: {s if isinstance(s, str) else panel(decode, s, self.pad)}"
                  for lv, s in zip(SNAP_LEVELS, snapshots(k["codes"], self.span, cum, readout))]
        lines += [f"THE TRUTH (the page's own tokens in the hole): {panel(decode, page[a:b], self.pad)}",
                  f"THE TEACHER'S CODES READ OUT (the control; must read like the truth): {panel(decode, k['teach'])}",
                  f"TOKENS RIGHT IN THE HOLE: body {right[0]} percent, the teacher's codes {right[1]} percent"]
        return "\n".join(lines)

    def build(self, step: int, at: str, decode, cum, readout) -> str:
        """The whole file from the pages kept (a page asked for and not kept, a judge that stopped early, is left out).
        `cum(rows, level)` gives one page's latent from its codes, the whole page [1, FRAME, E]; `readout(latent)`
        gives its tokens [1, hole]; `decode(ids)` gives text."""
        return file_text(step, at, [self.block(pos, decode, cum, readout) for pos in self.picked if pos in self.kept])
