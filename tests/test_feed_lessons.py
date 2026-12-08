"""Tests for scripts/writer_exp/feed_lessons.py: the adversarial tests A14 to A18 and A20 of the plan
(docs/design/WRITE_FEED_PLAN_2026-12-08.md section 13), on a tiny byte tokenizer so they run in
milliseconds, and one slow test on the body's own tokenizer (Qwen2.5-Coder-1.5B, offline).

Each test injects a fault, checks a hand value, or keeps its own record: the inverse of a mutation
(unmutate), the expected context token by token, the expected reason of a dropped lesson."""
import ast
import inspect
import os
import random
import re
import time
from collections import Counter
from pathlib import Path

import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from scripts.writer_exp import data as D  # noqa: E402
from scripts.writer_exp import feed_types as FT  # noqa: E402
from scripts.writer_exp import feed_lessons as FL  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC = (ROOT / "scripts" / "writer_exp" / "feed_lessons.py").read_text()
MARK = D.Markers(prefix=1001, suffix=1002, middle=1003, pad=1004)     # beyond the byte ids


class ByteTok:
    """One id per byte plus one; decode is its inverse. encode and decode only, as LessonMaker's contract."""

    def encode(self, text):
        return [b + 1 for b in text.encode("utf-8")]

    def decode(self, ids):
        return bytes((int(i) - 1) % 256 for i in ids).decode("utf-8", "replace")


MAKER = FL.LessonMaker(ByteTok(), MARK)
TEN = '''def summarize(scores, limit):
    total = 0
    count = 0
    for score in scores:
        if score < limit:
            total = total + score
            count = count + 1
    average = total / count
    print("average", average)
    return count, average
'''
ROW2 = FT.Row(rid="synthetic|python|f|0", lang="python", source="synthetic",
              new_code="LIMIT = 10\n" + TEN, instruction="make the average safe")
OLD3, NEW3 = "a = 1\nb = 2\n", "a = 1\nc = 3\n"
NEW4 = "def add(a, b):\n    return a + b\n\n\ndef sub(a, b):\n    return a - b\n"
CHURN = "import os\n\n# a comment line\n\ndef f(x):\n    y = x   +  1   # trailing\n\n    # another\n    return y\n\n\n"
NOISE = "Also write a docstring for every function."


# ---- helpers of the tests ----------------------------------------------------------------------------

def enc(text):
    return ByteTok().encode(text)


def dec(ids):
    return ByteTok().decode(list(ids))


def page_row(text, lang="python"):
    return FT.Row(rid=f"pages|{lang}|f|0", lang=lang, source="pages", page_tokens=tuple(enc(text)))


def edit_row(old, new, instruction, lang="python", source="real"):
    return FT.Row(rid=f"{source}|{lang}|f|0", lang=lang, source=source, old_code=old, new_code=new,
                  instruction=instruction)


def ctx_parts(ctx, mark=MARK):
    """(the preamble ids, the ids between prefix and suffix, the ids between suffix and middle, the ids
    after the middle marker)."""
    ids = list(ctx)
    pre, rest = ids[:ids.index(mark.prefix)], ids[ids.index(mark.prefix) + 1:]
    before, rest = rest[:rest.index(mark.suffix)], rest[rest.index(mark.suffix) + 1:]
    after, tail = rest[:rest.index(mark.middle)], rest[rest.index(mark.middle) + 1:]
    return pre, before, after, tail


def text_before_middle(ctx, mark=MARK, decode=dec):
    """What the body reads before the middle marker, markers left out."""
    pre, before, after, _ = ctx_parts(ctx, mark)
    return decode(pre) + decode(before) + decode(after)


def unmutate(broken, record):
    """The tests' own inverse of a record: the before-line put back at the record's place (inserted when
    the after-line is empty)."""
    _, i, before, after = record
    lines = broken.splitlines(keepends=True)
    if after == "":
        lines.insert(i, before)
        return "".join(lines)
    assert lines[i] == after, "the record's after-line is not at the record's place"
    lines[i] = before
    return "".join(lines)


def one_line_break(func, record, broken):
    """The tests' oracle of a record: the broken text differs from the original in the record's one line
    (a C or Rust statement taken out leaves one line fewer) and the before-line is the original's."""
    _, i, before, after = record
    ol, bl = func.splitlines(keepends=True), broken.splitlines(keepends=True)
    if after == before or before != ol[i]:
        return False
    if after == "":
        return bl == ol[:i] + ol[i + 1:]
    return len(bl) == len(ol) and bl[:i] == ol[:i] and bl[i + 1:] == ol[i + 1:] and bl[i] == after


def code_lines(text):
    """The code lines of a text with runs of spaces collapsed: what D4 must leave the same."""
    return [re.sub(r" {2,}", " ", l).strip() for l in text.splitlines()
            if l.strip() and not l.strip().startswith("#")]


# ---- F1 -------------------------------------------------------------------------------------------------

def test_f1_the_answer_is_the_page_in_the_hole_and_the_context_is_everything_else():
    """A fault injected: the hole not cut out of the context, or the answer read from elsewhere, shows
    here token for token."""
    text = "def f(x):\n    return x + 1\n" * 6
    page = enc(text)
    for seed in range(20):
        lesson = MAKER.make(page_row(text), 32, 64, "F1", random.Random(seed))
        assert lesson.ok, lesson.reason
        a, b = lesson.span
        assert lesson.page.tolist() == page and lesson.hole == 64
        assert 8 <= a and b <= len(page) - 8
        assert lesson.page[a:b].tolist() == page[a:b]
        assert lesson.ctx.tolist() == [MARK.prefix] + page[:a] + [MARK.suffix] + page[b:] + [MARK.middle]
        assert lesson.level == 32 and lesson.form == "F1" and lesson.lang == "python"


def test_f1_the_margins_are_eight_tokens_when_the_frame_allows_exactly_them():
    """A fault injected: the hole placed without the margins. A frame of 80 tokens and a hole of 64 leave
    exactly 8 tokens on each side, so the span is (8, 72) for every seed."""
    row = FT.Row(rid="pages|python|f|0", lang="python", source="pages", page_tokens=tuple(range(100, 180)))
    spans = {MAKER.make(row, 32, 64, "F1", random.Random(seed)).span for seed in range(20)}
    assert spans == {(8, 72)}


def test_f1_a_hole_as_long_as_the_frame_or_longer_takes_the_whole_frame():
    page = list(range(100, 130))
    row = FT.Row(rid="pages|python|f|0", lang="python", source="pages", page_tokens=tuple(page))
    lesson = MAKER.make(row, 32, 64, "F1", random.Random(0))
    assert lesson.span == (0, 30) and lesson.hole == 30
    assert lesson.ctx.tolist() == [MARK.prefix, MARK.suffix, MARK.middle]
    short = list(range(100, 110))
    row = FT.Row(rid="pages|python|f|0", lang="python", source="pages", page_tokens=tuple(short))
    lesson = MAKER.make(row, 32, 64, "F1", random.Random(0))
    assert lesson.span == (0, 10)


def test_f1_a_frame_over_1024_tokens_is_too_long_and_under_8_is_page_short():
    big = FT.Row(rid="pages|python|f|0", lang="python", source="pages", page_tokens=tuple(range(1025)))
    lesson = MAKER.make(big, 32, 64, "F1", random.Random(0))
    assert not lesson.ok and lesson.reason == "too_long" and lesson.page is None
    edge = FT.Row(rid="pages|python|f|0", lang="python", source="pages", page_tokens=tuple(range(1024)))
    assert MAKER.make(edge, 32, 64, "F1", random.Random(0)).ok
    tiny = FT.Row(rid="pages|python|f|0", lang="python", source="pages", page_tokens=tuple(range(7)))
    lesson = MAKER.make(tiny, 32, 64, "F1", random.Random(0))
    assert not lesson.ok and lesson.reason == "page_short"
    assert MAKER.make(edit_row("", "x = 1\n" * 400, "too long"), 32, 64, "F3", random.Random(0)).reason == "too_long"


# ---- F2 -------------------------------------------------------------------------------------------------

def test_f2_by_hand_on_a_ten_line_function():
    """The record keeps its word: one line changed, the inverse gives the original (A16), the hole is that
    line's tokens in the ORIGINAL frame, the context is the BROKEN frame with that line as its hole and
    the broken function before it, and the original line is nowhere in what the body reads."""
    lengths_change = False
    for seed in range(30):
        lesson = MAKER.make(ROW2, 32, 128, "F2", random.Random(seed))
        assert lesson.ok, lesson.reason
        op, i, before, after = lesson.mutation
        broken = lesson.meta["broken"]
        assert lesson.meta["func"] == TEN and op in FL.OPERATORS
        ol, bl = TEN.splitlines(keepends=True), broken.splitlines(keepends=True)
        assert len(bl) == len(ol), "a Python statement becomes pass; no line is lost"
        assert [k for k in range(len(ol)) if ol[k] != bl[k]] == [i]
        assert one_line_break(TEN, lesson.mutation, broken)
        assert unmutate(broken, lesson.mutation) == TEN
        lengths_change = lengths_change or len(after) != len(before)
        assert lesson.page.tolist() == enc(ROW2.new_code)
        assert dec(lesson.page[lesson.span[0]:lesson.span[1]]) == before
        mid = text_before_middle(lesson.ctx)
        assert after.strip() in mid and before not in mid
        frame = ROW2.new_code.replace(TEN, broken)
        pos = frame.index(broken) + len("".join(bl[:i]))
        bids = enc(frame)
        expected = enc("BEFORE:\n" + broken + "\nINSTRUCTION: make the average safe\n")
        expected += [MARK.prefix] + bids[:pos] + [MARK.suffix] + bids[pos + len(after):] + [MARK.middle]
        assert lesson.ctx.tolist() == expected
        assert lesson.hole == lesson.span[1] - lesson.span[0]
    assert lengths_change, "the loop never met a mutation that changes the line's length"


def test_f2_vague_instruction_replaces_the_written_one():
    vague = MAKER.make(ROW2, 32, 128, "F2", random.Random(1), vague=True)
    pre = dec(ctx_parts(vague.ctx)[0])
    assert pre == "BEFORE:\n" + vague.meta["broken"] + "\nINSTRUCTION: " + FT.VAGUE + "\n"
    plain = MAKER.make(ROW2, 32, 128, "F2", random.Random(1))
    assert dec(ctx_parts(plain.ctx)[0]).endswith("INSTRUCTION: make the average safe\n")
    page = FT.Row(rid="pages|python|f|0", lang="python", source="pages", page_tokens=tuple(enc(ROW2.new_code)))
    bare = MAKER.make(page, 32, 128, "F2", random.Random(1))
    assert dec(ctx_parts(bare.ctx)[0]).endswith("INSTRUCTION: " + FT.VAGUE + "\n")


def test_f2_the_function_is_drawn_by_the_rng_and_a_text_without_one_is_no_function():
    two = edit_row("", "def a(x):\n    return x + 1\n\n\ndef b(y):\n    return y * 2\n", "fix it")
    picked = {MAKER.make(two, 32, 64, "F2", random.Random(s)).meta["func"].splitlines()[0] for s in range(40)}
    assert picked == {"def a(x):", "def b(y):"}
    assert MAKER.make(page_row("x = 1\ny = 2\n"), 32, 64, "F2", random.Random(0)).reason == "no_function"
    stub = edit_row("", 'def f(x):\n    """doc only"""\n', "fix it")
    assert MAKER.make(stub, 32, 64, "F2", random.Random(0)).reason == "no_function"
    long_row = edit_row("", "def f(x):\n" + "    y = x + 1\n" * 60 + "    return y\n", "fix " * 150)
    assert MAKER.make(long_row, 32, 64, "F2", random.Random(0)).reason == "too_long"


def pool_of_functions():
    """Thirty functions, ten a language, every mutation of the list applicable to them."""
    funcs = []
    for k in range(10):
        funcs.append(("python", f"def f{k}(a, b):\n    total = a + b\n    if total > {k}:\n        total = total - 1\n    return total\n"))
        funcs.append(("c", f"int f{k}(int a, int b) {{\n    int total = a + b;\n    if (total > {k}) {{\n        total = total - 1;\n    }}\n    return total;\n}}\n"))
        funcs.append(("rust", f"fn f{k}(a: i32, b: i32) -> i32 {{\n    let mut total = a + b;\n    if total > {k} {{\n        total = total - 1;\n    }}\n    total\n}}\n"))
    return funcs


def test_f2_two_thousand_lessons_are_one_recorded_line_that_undoes():
    """A16: over a pool of 30 functions, in at least 99.9 % of 2,000 lessons the broken text differs from
    the original and the record applied backwards gives the original."""
    funcs, lessons, dropped, ops = pool_of_functions(), [], Counter(), Counter()
    for seed in range(6000):
        lang, func = funcs[seed % 30]
        row = FT.Row(rid=f"pages|{lang}|f|{seed}", lang=lang, source="pages", new_code="HEADER = 1\n" + func)
        lesson = MAKER.make(row, 32, 128, "F2", random.Random(seed))
        if not lesson.ok:
            dropped[lesson.reason] += 1
            continue
        lessons.append((row, func, lesson))
        ops[lesson.mutation[0]] += 1
        if len(lessons) == 2000:
            break
    assert len(lessons) == 2000, f"only {len(lessons)} lessons, dropped {dict(dropped)}"
    wrong = 0
    for row, func, lesson in lessons:
        broken, record = lesson.meta["broken"], lesson.mutation
        good = broken != func and func in row.new_code and one_line_break(func, record, broken)
        good = good and unmutate(broken, record) == func
        wrong += not good
    print(f"\nF2 pool: {dict(ops)}; dropped {dict(dropped)}; wrong {wrong}")
    assert wrong <= 2
    assert set(ops) == set(FL.OPERATORS)


# ---- F3 -------------------------------------------------------------------------------------------------

def test_f3_by_hand_the_hole_is_the_changed_line_and_the_preamble_holds_the_old_one():
    row = edit_row(OLD3, NEW3, "rename b to c and set it to 3")
    lesson = MAKER.make(row, 32, 64, "F3", random.Random(0))
    assert lesson.ok, lesson.reason
    page = enc(NEW3)
    assert lesson.page.tolist() == page and lesson.span == (6, 12)
    assert dec(lesson.page[lesson.span[0]:lesson.span[1]]) == "c = 3\n"
    pre, before, after, tail = ctx_parts(lesson.ctx)
    assert dec(pre) == "BEFORE:\nb = 2\n" + "\nINSTRUCTION: rename b to c and set it to 3\n"
    assert (before, after, tail) == (page[:6], [], [])
    mid = text_before_middle(lesson.ctx)
    assert "b = 2" in mid and "c = 3" not in mid            # A18


def test_f3_identical_texts_or_a_missing_instruction_are_no_change_and_a_deletion_is_no_hole():
    same = edit_row(NEW3, NEW3, "nothing changed")
    assert MAKER.make(same, 32, 64, "F3", random.Random(0)).reason == "no_change"
    assert MAKER.make(edit_row(OLD3, NEW3, ""), 32, 64, "F3", random.Random(0)).reason == "no_change"
    deleted = edit_row("a = 1\nb = 2\nc = 3\n", NEW3, "drop the second line")
    assert MAKER.make(deleted, 32, 64, "F3", random.Random(0)).reason == "no_hole"
    tiny = edit_row("", "a = 1\n", "write one line")
    assert MAKER.make(tiny, 32, 64, "F4", random.Random(0)).reason == "page_short"


def test_f3_a_region_whose_first_new_line_stands_in_the_old_one_is_dropped():
    """A18 by attack: the old text of the region would show the answer's first line; such a lesson is
    refused (no_hole) rather than taught."""
    swapped = edit_row("x = 1\ny = 2\n", "y = 2\nx = 1\n", "swap the two lines")
    lesson = MAKER.make(swapped, 32, 64, "F3", random.Random(0))
    assert not lesson.ok and lesson.reason == "no_hole"


# ---- F4 and D2 -------------------------------------------------------------------------------------------

def test_f4_the_hole_is_the_first_tokens_and_the_preamble_the_instruction_alone():
    row = edit_row("", NEW4, "write add and sub")
    page = enc(NEW4)
    lesson = MAKER.make(row, 32, 16, "F4", random.Random(0))
    assert lesson.ok, lesson.reason
    assert lesson.span == (0, 16) and lesson.page.tolist() == page
    pre, before, after, tail = ctx_parts(lesson.ctx)
    assert dec(pre) == "INSTRUCTION: write add and sub\n"
    assert (before, after, tail) == ([], page[16:], [])
    assert "def add" not in text_before_middle(lesson.ctx)       # A18
    whole = MAKER.make(row, 32, 10_000, "F4", random.Random(0))
    assert whole.span == (0, len(page)) and ctx_parts(whole.ctx)[2] == []
    quoted = MAKER.make(edit_row("", NEW4, "write this: def add(a, b):"), 32, 16, "F4", random.Random(0))
    assert quoted.reason == "no_hole"
    huge = MAKER.make(edit_row("", NEW4, "write " * 260), 32, 16, "F4", random.Random(0))
    assert huge.reason == "too_long"
    assert MAKER.make(edit_row("", NEW4, ""), 32, 16, "F4", random.Random(0)).reason == "no_change"


def test_d2_the_noise_sentence_sits_once_at_the_end_of_the_preamble_and_the_answer_does_not_move():
    """A15: the appended sentence is not the row's own instruction and holds no new code; the answer is the
    clean lesson's answer."""
    row = edit_row("", NEW4, "write add and sub")
    clean = MAKER.make(row, 32, 16, "F4", random.Random(0))
    noisy = MAKER.make(row, 32, 16, "F4", random.Random(0), noise_sentence=NOISE)
    assert (noisy.page.tolist(), noisy.span) == (clean.page.tolist(), clean.span)
    assert NOISE not in text_before_middle(clean.ctx)
    assert text_before_middle(noisy.ctx).count(NOISE) == 1
    assert dec(ctx_parts(noisy.ctx)[0]) == "INSTRUCTION: write add and sub\nALSO: " + NOISE + "\n"
    assert NOISE not in dec(noisy.page)
    own = MAKER.make(row, 32, 16, "F4", random.Random(0), noise_sentence=row.instruction)
    assert "ALSO:" not in dec(ctx_parts(own.ctx)[0])
    leaking = MAKER.make(row, 32, 16, "F4", random.Random(0), noise_sentence="see " + NEW4.splitlines()[0])
    assert "ALSO:" not in dec(ctx_parts(leaking.ctx)[0])
    f3 = MAKER.make(edit_row(OLD3, NEW3, "rename b"), 32, 64, "F3", random.Random(0), noise_sentence=NOISE)
    assert dec(ctx_parts(f3.ctx)[0]) == "BEFORE:\nb = 2\n\nINSTRUCTION: rename b\nALSO: " + NOISE + "\n"


# ---- D4 -------------------------------------------------------------------------------------------------

def test_d4_the_churned_page_is_the_lesson_and_its_own_tokens_are_the_answer():
    """A17: under code noise the answer equals the NEW page's tokens in the hole, token for token, and
    those tokens are not in the context at that place."""
    page = enc(CHURN)
    stripped, collapsed = False, False
    for seed in range(10):
        lesson = MAKER.make(page_row(CHURN), 32, 16, "F1", random.Random(seed), code_noise=0.3)
        assert lesson.ok, lesson.reason
        new = lesson.page.tolist()
        a, b = lesson.span
        assert new != page
        assert lesson.ctx.tolist() == [MARK.prefix] + new[:a] + [MARK.suffix] + new[b:] + [MARK.middle]
        assert lesson.page[a:b].tolist() == new[a:b]
        text = dec(new)
        assert len(text.splitlines()) < len(CHURN.splitlines())
        assert set(code_lines(text)) <= set(code_lines(CHURN))
        stripped = stripped or "# a comment line" not in text
        collapsed = collapsed or "y = x + 1 # trailing" in text
    assert stripped and collapsed
    clean = MAKER.make(page_row(CHURN), 32, 16, "F1", random.Random(0), code_noise=0.0)
    assert clean.page.tolist() == page


# ---- A14 and the module's shape ----------------------------------------------------------------------

def every_form_rows():
    return [("F1", page_row(CHURN * 3), 16), ("F2", ROW2, 128), ("F3", edit_row(OLD3, NEW3, "rename b to c"), 64),
            ("F4", edit_row("", NEW4, "write add and sub"), 16)]


def test_a14_the_same_seed_gives_the_same_lesson_and_the_module_never_sees_the_code_swap():
    for form, row, hole in every_form_rows():
        first = MAKER.make(row, 32, hole, form, random.Random(7))
        second = MAKER.make(row, 32, hole, form, random.Random(7))
        assert first.ok, (form, first.reason)
        assert (first.page.tolist(), first.span, first.ctx.tolist()) == (second.page.tolist(), second.span, second.ctx.tolist())
    spans = {MAKER.make(page_row(CHURN * 3), 32, 16, "F1", random.Random(s)).span for s in range(10)}
    assert len(spans) > 1, "the rng handed in must decide the hole"
    params = list(inspect.signature(FL.LessonMaker.make).parameters)
    assert params == ["self", "row", "level", "hole", "form", "rng", "noise_sentence", "vague", "code_noise"]
    assert "swap" not in SRC.lower()
    tree = ast.parse(SRC)
    modules = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    modules |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert not modules & {"torch", "threading", "concurrent", "multiprocessing"}


def nesting_fault(node, parents):
    """A loop inside a loop, or an if inside an if (an elif chain is one level)."""
    if not isinstance(node, (ast.If, ast.For, ast.While)):
        return False
    cur = node
    while cur in parents:
        parent = parents[cur]
        if isinstance(node, (ast.For, ast.While)) and isinstance(parent, (ast.For, ast.While)):
            return True
        elif_chain = isinstance(parent, ast.If) and len(parent.orelse) == 1 and parent.orelse[0] is cur
        if isinstance(parent, ast.If) and isinstance(node, ast.If) and not elif_chain:
            return True
        cur = parent
    return False


def test_the_module_is_flat_and_every_function_says_what_it_does():
    tree = ast.parse(SRC)
    functions = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
    assert len(functions) >= 20
    assert all(ast.get_docstring(f) for f in functions)
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    faults = [f"{f.name}:{n.lineno}" for f in functions for n in ast.walk(f) if nesting_fault(n, parents)]
    assert faults == []
    assert "Forms" in ast.get_docstring(tree) or "forms" in (ast.get_docstring(tree) or "").lower()


# ---- A20 on the body's own tokenizer (slow) -----------------------------------------------------------

PY_CODE = '''"""Helpers of the test."""
import os


def clamp(value, low, high):
    if value < low:
        return low
    if value > high:
        return high
    return value


def total_of(scores, limit):
    total = 0
    count = 0
    for score in scores:
        if score < limit:
            total = total + score
            count = count + 1
    average = total / count
    return count, average


class Bag:
    def __init__(self, items):
        self.items = list(items)
        self.size = len(items)

    def take(self, n):
        taken = self.items[:n]
        self.size = self.size - len(taken)
        return taken
'''
C_CODE = '''#include <stdio.h>
#include <string.h>

#define MAX_ITEMS 64

int total_of(int *items, int n) {
    int total = 0;
    int i = 0;
    while (i < n) {
        total = total + items[i];
        i = i + 1;
    }
    return total;
}

int clamp(int value, int low, int high) {
    if (value < low) {
        return low;
    }
    if (value > high) {
        return high;
    }
    return value;
}

void show(char *label, int value) {
    printf("%s: %d\\n", label, value);
}
'''
RS_CODE = '''use std::collections::HashMap;

pub fn total_of(items: &[i32], limit: i32) -> i32 {
    let mut total = 0;
    for item in items {
        if *item < limit {
            total = total + item;
        }
    }
    total
}

fn clamp(value: i32, low: i32, high: i32) -> i32 {
    if value < low {
        return low;
    }
    if value > high {
        return high;
    }
    value
}

impl Counter {
    pub fn new(start: i32) -> Counter {
        Counter { value: start }
    }
}
'''


def real_maker():
    """(the maker on the body's tokenizer, the tokenizer, its markers); skipped when not in the cache."""
    try:
        from scripts.writer_exp import release as R
        tok = R.make_tokenizer("Qwen/Qwen2.5-Coder-1.5B")
        markers = D.markers_from_tokenizer(tok)
    except Exception as e:                                     # the tokenizer is not in the local cache
        pytest.skip(f"the body's tokenizer is not in the local cache: {e}")
    return FL.LessonMaker(tok, markers), tok, markers


def real_rows(tok):
    """A pool per form: full pages of the three languages for F1, the same for F2 behind a single-copy page
    (the hand check of F2 reads the first row of the pool: a page with the function once), edit rows for
    F3 and F4."""
    pages = {lang: tuple((tok.encode(code) * 8)[:FT.MAX_PAGE]) for lang, code in
             (("python", PY_CODE), ("c", C_CODE), ("rust", RS_CODE))}
    page_rows = [FT.Row(rid=f"pages|{lang}|f|0", lang=lang, source="pages", page_tokens=pages[lang])
                 for lang in pages]
    once = FT.Row(rid="pages|python|f|1", lang="python", source="pages", page_tokens=tuple(tok.encode(PY_CODE)))
    edit = FT.Row(rid="real|python|f|0", lang="python", source="real", old_code=PY_CODE.replace("total = total + score", "total = total - score"),
                  new_code=PY_CODE, instruction="sum the scores below the limit instead of subtracting them")
    scratch = FT.Row(rid="real|python|f|1", lang="python", source="real", new_code=PY_CODE,
                     instruction="write helpers: clamp, total_of and a Bag class")
    return {"F1": page_rows, "F2": [once] + page_rows, "F3": [edit], "F4": [scratch]}


def check_real_lesson(tok, mark, lesson, form):
    """The hand checks on the real tokenizer: the hole decodes to what the form says, the preamble is the
    form's preamble, the record undoes."""
    a, b = lesson.span
    mid = text_before_middle(lesson.ctx, mark, lambda ids: tok.decode(list(ids)))
    if form == "F1":
        assert lesson.ctx.tolist() == [mark.prefix] + list(lesson.page[:a]) + [mark.suffix] + \
            list(lesson.page[b:]) + [mark.middle]
    if form == "F2":
        assert lesson.mutation[2].strip() in tok.decode(lesson.page[a:b])
        assert mid.startswith("BEFORE:\n" + lesson.meta["broken"] + "\nINSTRUCTION: ")
        assert lesson.mutation[3].strip() in mid and lesson.mutation[2] not in mid
        assert unmutate(lesson.meta["broken"], lesson.mutation) == lesson.meta["func"]
    if form == "F3":
        assert tok.decode(lesson.page[a:b]).strip() == "total = total + score"
        assert mid.startswith("BEFORE:\n            total = total - score\n")
    if form == "F4":
        assert a == 0 and mid.startswith("INSTRUCTION: ")


@pytest.mark.slow
def test_a20_on_the_body_tokenizer_every_form_is_true_and_fast():
    maker, tok, mark = real_maker()
    rows = real_rows(tok)
    for form in FT.FORMS:
        lesson = maker.make(rows[form][0], 32, 64, form, random.Random(1))
        assert lesson.ok, (form, lesson.reason)
        assert len(lesson.page) <= FT.MAX_PAGE and len(lesson.ctx) <= FT.MAX_CONTEXT
        check_real_lesson(tok, mark, lesson, form)
    n, built = 2000, Counter()
    t0 = time.perf_counter()
    for k in range(n):
        form = FT.FORMS[k % 4]
        pool = rows[form]
        lesson = maker.make(pool[k % len(pool)], 32, FT.HOLES[(k // 4) % 4], form, random.Random(k))
        built[(form, lesson.reason or "ok")] += 1
    seconds = time.perf_counter() - t0
    print(f"\nseconds a lesson with the real tokenizer: {seconds / n:.4f} over {n} lessons; {dict(built)}")
    assert all(built[(form, "ok")] >= 400 for form in FT.FORMS)
    assert seconds < n * 0.12
