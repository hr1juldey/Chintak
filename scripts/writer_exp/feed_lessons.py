"""Lessons for the write side: a Row and the mixer's choice become a Lesson (stage S2 of the feeding
pipeline; the contract of the run is docs/design/WRITER_NIGHT_RUN_2026-12-09.md).

The forms come from docs/design/WRITE_FEED_PLAN_2026-12-08.md section 5 and the disturbances from its
section 6:
  F1  fill-in-the-middle: the page is the frame; a hole of `hole` tokens (the whole frame when it is
      shorter) is the answer; at least 8 tokens stay before it and after it when the frame allows.
  F2  fix by force: one function of the frame is broken by ONE mutation of the published list (operator
      replacement, statement removal, variable replacement, constant shift), recorded as (operator, the
      line inside the function, the line before, the line after), so the record applied backwards gives
      the original. The body sees the broken function and the instruction, then the BROKEN frame with the
      mutated line as its hole; the answer is the ORIGINAL frame's tokens in the hole over that line.
  F3  edit by instruction: the old text of the changed region and the instruction, then the new code
      with the changed region (first changed line to last changed line) as the hole.
  F4  write from scratch: the instruction alone, then the new code with its first `hole` tokens as the
      hole.
  D2  an unrelated sentence appended to the preamble as a second line; the answer never moves.
  D3  the vague text (FT.VAGUE) in place of the instruction (F2).
  D4  a share of the F1 frame's lines churned before the hole is cut (comment-only lines stripped, blank
      lines dropped, runs of spaces collapsed); the churned page's own tokens are the answer.
D1 (the codes the body reads inside the hole) is applied by the trainer to the codes it hands the body
and is not an argument of this module.

THE CONSISTENCY RULE: the answer of a lesson is the true result of the task it states. A lesson that
does not fit comes back as FT.empty_lesson(reason):
  too_long    the frame over MAX_PAGE, or preamble and context over MAX_CONTEXT;
  page_short  a frame under MIN_FRAME tokens;
  no_function F2: no function found, or no mutation of the list applies to any of its lines;
  no_change   F3: identical old and new texts, or no instruction; F4: no instruction;
  no_hole     F3: the changed region is empty in the new text, or its first line stands in the preamble;
              F4: the instruction quotes the first line of the new code.
No torch, no threads, no randomness outside the rng handed in and no set iteration order: the same
seed gives the same lesson in every process. The tokenizer is handed in: tok.encode(text) gives ids,
tok.decode(ids) gives text.
"""
from __future__ import annotations

import difflib
import random
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.writer_exp import data as D  # noqa: E402
from scripts.writer_exp import feed_types as FT  # noqa: E402

FORMS = ("F1", "F2", "F3", "F4")
MIN_FRAME = 8            # a frame with fewer tokens is page_short: no hole worth a lesson
MIN_MARGIN = 8           # F1: tokens before the hole and after it when the frame allows
OPERATORS = ("operator_replacement", "statement_removal", "variable_replacement", "constant_shift")
NAME = re.compile(r"(?<![\w.])([A-Za-z_]\w*)")
NUMBER = re.compile(r"(?<![\w.])\d+(?![\w.])")
STRING = re.compile(r'"[^"\n]*"|\'[^\'\n]*\'')
C_HEAD = re.compile(r"^[A-Za-z_][\w\s\*]*?\s+\**\s*([A-Za-z_]\w*)\s*\(.*\)\s*\{\s*$")
RUST_HEAD = re.compile(r'^\s*(?:pub(?:\([^)]*\))?\s+)?(?:const\s+)?(?:async\s+)?(?:unsafe\s+)?'
                       r'(?:extern\s+(?:"[^"]*"|\S+)\s+)?fn\s+([A-Za-z_]\w*)\s*(?:<[^>]*>)?\s*\(.*\{\s*$')
# The published list, as (language or "*", pattern, replacement). An operator is touched only when it
# stands apart from word characters and from its own family (so `Vec<u32>`, `int *p`, `x++`, `->` stay).
OPERATOR_PAIRS = (
    ("*", re.compile(r"(?<![=!<>])==(?![=>])"), "!="),
    ("*", re.compile(r"(?<![=!])!=(?![=>])"), "=="),
    ("*", re.compile(r"(?<![\w<>=!\-])<(?![<=\w])"), "<="),
    ("*", re.compile(r"(?<![\w<>=!])<=(?![=\w])"), "<"),
    ("*", re.compile(r"(?<![\w<>=!\-])>(?![>=\w])"), ">="),
    ("*", re.compile(r"(?<![\w<>=!])>=(?![=\w])"), ">"),
    ("*", re.compile(r"(?<![\w\+\-])\+(?![\+\-=\w])"), "-"),
    ("*", re.compile(r"(?<![\w\+\-])\-(?![\-\=>\w])"), "+"),
    ("*", re.compile(r"(?<![\w\*/\+\-])\*(?![\*/=\w])"), "/"),
    ("*", re.compile(r"(?<![\w/\*])/(?![/\w=])"), "*"),
    ("c", re.compile(r"&&"), "||"),
    ("c", re.compile(r"\|\|"), "&&"),
    ("rust", re.compile(r"&&"), "||"),
    ("rust", re.compile(r"\|\|"), "&&"),
    ("python", re.compile(r"\band\b"), "or"),
    ("python", re.compile(r"\bor\b"), "and"),
)
PY_BLOCK_ENDS = (":", "\\", ",", "+", "-", "*", "/", "=", "<", ">", "|", "&", "^", "%", "or", "and",
                 "if", "else", "elif")
PY_BLOCK_STARTS = ("@", "def ", "class ", "async ")
BRACKETS = (("(", ")"), ("[", "]"), ("{", "}"))
COMMENT_STARTS = {"python": ("#",), "c": ("//", "/*"), "rust": ("//", "/*")}
PY_WORDS = frozenset("""False None True and as assert async await break class continue def del elif else
    except finally for from global if import in is lambda nonlocal not or pass raise return try while with
    yield int str len float list dict set tuple bool print range self""".split())
C_WORDS = frozenset("""if else for while switch return do break continue case default goto sizeof struct
    union enum typedef static extern const signed unsigned void char short int long float double
    bool""".split())
RUST_WORDS = frozenset("""fn let mut pub const static unsafe extern async await if else for while loop match
    return break continue in as ref move box dyn trait impl struct enum type where self Self crate super
    mod use i32 i64 u32 u64 usize f64 String Vec""".split())
WORDS = {"python": PY_WORDS, "c": C_WORDS, "rust": RUST_WORDS}


class LessonMaker:
    """Turns a Row and the mixer's choice into a Lesson. The forms are F1 to F4 of the plan; the
    disturbances arrive resolved (the vague text, the noise sentence, the share of churned lines)."""

    def __init__(self, tok, markers: D.Markers):
        """The body's tokenizer (encode and decode) and its own marker ids."""
        self.tok, self.markers = tok, markers

    def make(self, row: FT.Row, level: int, hole: int, form: str, rng: random.Random,
             noise_sentence: str = "", vague: bool = False, code_noise: float = 0.0) -> FT.Lesson:
        """The lesson of one row under one choice. The level is recorded, nothing else: what the body
        reads inside the hole is the trainer's business. Nothing fits: FT.empty_lesson(reason)."""
        if form not in FORMS:
            raise ValueError(f"unknown form {form!r}; one of {FORMS}")
        noise = _noise(row, noise_sentence)
        if form == "F1":
            return self._f1(row, level, hole, rng, code_noise)
        if form == "F2":
            return self._f2(row, level, rng, vague, noise)
        if form == "F3":
            return self._f3(row, level, noise)
        return self._f4(row, level, hole, noise)

    # ---- the forms ---------------------------------------------------------------------------------

    def _f1(self, row, level, hole, rng, code_noise):
        """F1: the frame with a hole of `hole` tokens anywhere (margins when the frame allows)."""
        ids, text = self._frame(row)
        bad = _frame_bad(len(ids))
        if bad:
            return _fail(row, level, "F1", bad)
        page, bad = self._churned(ids, text, code_noise, row.lang, rng)
        if bad:
            return _fail(row, level, "F1", bad)
        span = _place_hole(len(page), max(1, min(hole, len(page))), rng)
        ctx = D.build_context(page, "span", self.markers, span=span)[0]
        return self._lesson(row, level, "F1", page, span, ctx, meta={"hole_asked": hole})

    def _f2(self, row, level, rng, vague, noise):
        """F2: a function broken by one recorded mutation; the page is the original frame."""
        ids, text = self._frame(row)
        bad = _frame_bad(len(ids))
        if bad:
            return _fail(row, level, "F2", bad)
        lines = text.splitlines(keepends=True)
        functions = _find_functions(lines, row.lang)
        if not functions:
            return _fail(row, level, "F2", "no_function")
        start, end = functions[rng.randrange(len(functions))]
        record = _break_function(lines[start:end], row.lang, rng)
        if record is None:
            return _fail(row, level, "F2", "no_function")
        instruction = FT.VAGUE if vague or not row.instruction else row.instruction
        return self._f2_lesson(row, level, ids, text, lines, start, lines[start:end], record, instruction, noise)

    def _f2_lesson(self, row, level, ids, text, lines, start, func, record, instruction, noise):
        """The F2 lesson once the mutation is made: the page, the two holes, the preamble, the context."""
        broken = _with_record(func, record)
        base = sum(len(l) for l in lines[:start])
        frame = text[:base] + "".join(broken) + text[base + len("".join(func)):]
        bids = self.tok.encode(frame)
        _, i, before, after = record
        span = _span_of_chars(self.tok, ids, _line_hole(base, func, i, before))
        bspan = _span_of_chars(self.tok, bids, _line_hole(base, broken, i, after))
        if span[1] <= span[0]:
            return _fail(row, level, "F2", "no_hole")
        ctx = D.build_context(bids, "span", self.markers, span=D.Span(*bspan))[0]
        preamble = _before_preamble("".join(broken), instruction, noise)
        full = self._context(preamble, ctx)
        if full is None:
            return _fail(row, level, "F2", "too_long")
        meta = {"func": "".join(func), "broken": "".join(broken), "instruction": instruction}
        return self._lesson(row, level, "F2", ids, span, full, meta, mutation=record)

    def _f3(self, row, level, noise):
        """F3: the old text of the changed region and the instruction, then the new code with that region
        as the hole."""
        if not row.instruction:
            return _fail(row, level, "F3", "no_change")
        ids = self.tok.encode(row.new_code)
        bad = _frame_bad(len(ids))
        if bad:
            return _fail(row, level, "F3", bad)
        region = _changed_region(row.old_code, row.new_code)
        if region is None:
            return _fail(row, level, "F3", "no_change")
        old_text, (s, e) = region
        if e <= s:
            return _fail(row, level, "F3", "no_hole")
        span = _span_of_chars(self.tok, ids, (s, e))
        if span[1] <= span[0]:
            return _fail(row, level, "F3", "no_hole")
        preamble = _before_preamble(old_text, row.instruction, noise)
        if _leaks(preamble, row.new_code[s:e]):
            return _fail(row, level, "F3", "no_hole")
        ctx = D.build_context(ids, "span", self.markers, span=D.Span(*span))[0]
        full = self._context(preamble, ctx)
        if full is None:
            return _fail(row, level, "F3", "too_long")
        meta = {"old_region": old_text, "instruction": row.instruction}
        return self._lesson(row, level, "F3", ids, span, full, meta)

    def _f4(self, row, level, hole, noise):
        """F4: the instruction alone, then the new code with its first `hole` tokens as the hole."""
        if not row.instruction:
            return _fail(row, level, "F4", "no_change")
        ids = self.tok.encode(row.new_code)
        bad = _frame_bad(len(ids))
        if bad:
            return _fail(row, level, "F4", bad)
        h = max(1, min(hole, len(ids)))
        preamble = _instruction_lines(row.instruction, noise)
        if _leaks(preamble, row.new_code):
            return _fail(row, level, "F4", "no_hole")
        ctx = D.build_context(ids, "span", self.markers, span=D.Span(0, h))[0]
        full = self._context(preamble, ctx)
        if full is None:
            return _fail(row, level, "F4", "too_long")
        meta = {"hole_asked": hole, "instruction": row.instruction}
        return self._lesson(row, level, "F4", ids, (0, h), full, meta)

    # ---- shared parts ------------------------------------------------------------------------------

    def _frame(self, row):
        """The frame of a page-form row: its tokens and its text (a page's tokens as they are, an edit
        row's new code tokenized)."""
        if row.page_tokens is not None:
            ids = [int(x) for x in row.page_tokens]
            return ids, self.tok.decode(ids)
        return self.tok.encode(row.new_code), row.new_code

    def _churned(self, ids, text, code_noise, lang, rng):
        """D4: the frame with a share of its lines churned, re-tokenized; (the page, "") or (None, reason)."""
        if code_noise <= 0:
            return ids, ""
        page = self.tok.encode(_churn(text, code_noise, lang, rng))
        return page, _frame_bad(len(page))

    def _context(self, preamble, ctx):
        """The preamble's tokens in front of the context; None when the lesson would not fit."""
        ids = np.concatenate([np.asarray(self.tok.encode(preamble), dtype=np.int32), ctx])
        return ids if len(ids) <= FT.MAX_CONTEXT else None

    def _lesson(self, row, level, form, page, span, ctx, meta=None, **extra):
        """The lesson of a fitted frame: page, span and ctx as int32 arrays, the rest as given."""
        a, b = _bounds(span)
        return FT.Lesson(ok=True, lang=row.lang, source=row.source, form=form, rid=row.rid,
                         pass_no=row.pass_no, from_buffer=row.from_buffer, level=level, hole=b - a,
                         page=np.asarray(page, dtype=np.int32), span=(a, b),
                         ctx=np.asarray(ctx, dtype=np.int32), meta=dict(meta or {}), **extra)


# ---- frames, holes and preambles --------------------------------------------------------------------

def _bounds(span):
    """(a, b) of a hole given as a data.Span or as a pair."""
    return (span.a, span.b) if isinstance(span, D.Span) else (span[0], span[1])


def _fail(row, level, form, reason):
    """A lesson the trainer drops without teaching; the reason is counted in the update line."""
    return FT.empty_lesson(reason, lang=row.lang, source=row.source, form=form, rid=row.rid,
                           pass_no=row.pass_no, from_buffer=row.from_buffer, level=level)


def _frame_bad(n):
    """Why a frame of n tokens cannot be taught: too_long over MAX_PAGE, page_short under MIN_FRAME."""
    if n > FT.MAX_PAGE:
        return "too_long"
    if n < MIN_FRAME:
        return "page_short"
    return ""


def _noise(row, sentence):
    """D2: the sentence as given, or nothing when it is the row's own instruction or holds the new code."""
    if not sentence or sentence == row.instruction:
        return ""
    if row.new_code and _leaks(sentence, row.new_code):
        return ""
    return sentence


def _leaks(preamble, hole_text):
    """True when the first non-blank line of the hole's text already stands in the preamble."""
    first = next((l.strip() for l in hole_text.splitlines() if l.strip()), "")
    return bool(first) and first in preamble


def _place_hole(n, h, rng):
    """Where an F1 hole of h tokens goes in a frame of n: at least MIN_MARGIN tokens before and after it
    when the frame allows, the whole frame when it is shorter than the hole."""
    free = n - h
    if free <= 0:
        return D.Span(0, n)
    if free < 2 * MIN_MARGIN:
        a = rng.randint(0, free)
        return D.Span(a, a + h)
    a = rng.randint(MIN_MARGIN, free - MIN_MARGIN)
    return D.Span(a, a + h)


def _tokens_before(tok, ids, char):
    """The number of tokens whose decoded text ends at or before character `char` of decode(ids); a
    token straddling the point goes to the hole, never to the context."""
    lo, hi = 0, len(ids) + 1
    while lo < hi:
        mid = (lo + hi) // 2
        if len(tok.decode(ids[:mid])) <= char:
            lo = mid + 1
        else:
            hi = mid
    return lo - 1


def _tokens_through(tok, ids, char):
    """The smallest number of tokens whose decoded text is at least `char` characters long; a token
    straddling the point is covered by the hole."""
    lo, hi = 0, len(ids)
    while lo < hi:
        mid = (lo + hi) // 2
        if len(tok.decode(ids[:mid])) < char:
            lo = mid + 1
        else:
            hi = mid
    return lo


def _span_of_chars(tok, ids, hole):
    """The token positions [a, b) of the frame `ids` that cover the characters [start, end) of its text."""
    return _tokens_before(tok, ids, hole[0]), _tokens_through(tok, ids, hole[1])


def _instruction_lines(instruction, noise):
    """The INSTRUCTION line of a preamble and, under D2, the ALSO line with the unrelated sentence."""
    lines = "INSTRUCTION: " + instruction + "\n"
    if noise:
        lines += "ALSO: " + noise + "\n"
    return lines


def _before_preamble(old_text, instruction, noise):
    """The preamble of F2 and F3: the old text of the hole region, then the instruction lines."""
    return "BEFORE:\n" + old_text + "\n" + _instruction_lines(instruction, noise)


def _changed_region(old, new):
    """(the old text of the region, [start, end) of it in the new text) from the first changed line to
    the last changed line, by lines; None when nothing changed."""
    old_lines, new_lines = old.splitlines(keepends=True), new.splitlines(keepends=True)
    matcher = difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False)
    changed = [op for op in matcher.get_opcodes() if op[0] != "equal"]
    if not changed:
        return None
    j1, j2 = min(op[3] for op in changed), max(op[4] for op in changed)
    i1, i2 = min(op[1] for op in changed), max(op[2] for op in changed)
    start = sum(len(l) for l in new_lines[:j1])
    return "".join(old_lines[i1:i2]), (start, start + sum(len(l) for l in new_lines[j1:j2]))


# ---- D4: the churn -----------------------------------------------------------------------------------

def _churn(text, share, lang, rng):
    """The text with round(share x lines) of its lines churned (at least one when share > 0): comment-only
    lines stripped, blank lines dropped, runs of spaces collapsed outside the indent and string literals."""
    lines = text.splitlines(keepends=True)
    k = min(len(lines), max(1, round(share * len(lines)))) if share > 0 and lines else 0
    picks = set(rng.sample(range(len(lines)), k))
    return "".join(_churn_line(l, lang) if i in picks else l for i, l in enumerate(lines))


def _churn_line(line, lang):
    """One churned line: nothing for a blank or comment-only line, spaces collapsed where it is safe."""
    if line.strip() == "" or _is_comment(line, lang):
        return ""
    if _collapsible(line):
        return re.sub(r"(?<=\S) {2,}", " ", line)
    return line


def _collapsible(line):
    """True when the line has a run of spaces after its indent and no string literal to protect."""
    return '"' not in line and "'" not in line and re.search(r"\S {2,}", line) is not None


def _is_comment(line, lang):
    """True for a line that is only a comment."""
    s = line.strip()
    return s.startswith(COMMENT_STARTS[lang]) or s.startswith("*/")


# ---- F2: finding functions ---------------------------------------------------------------------------

def _find_functions(lines, lang):
    """[(start, end)] of every function with at least one body line, by the language's rule."""
    return [(s, e) for s, e in ((s, _function_end(lines, s, lang)) for s in _function_heads(lines, lang))
            if e - s >= 2]


def _function_heads(lines, lang):
    """The lines a function starts on: Python `def ` at indent 0, C a type, a name, "(" and "{" on one
    line, Rust `fn name(` and "{" on one line."""
    if lang == "python":
        return [i for i, l in enumerate(lines) if l.startswith("def ") or l.startswith("async def ")]
    if lang == "c":
        return [i for i, l in enumerate(lines) if _c_head(l)]
    if lang == "rust":
        return [i for i, l in enumerate(lines) if RUST_HEAD.match(l)]
    return []


def _c_head(line):
    """A C function header: a return type, a name that is not a keyword, a parameter list and "{"."""
    m = C_HEAD.match(line)
    return m is not None and m.group(1) not in C_WORDS


def _function_end(lines, start, lang):
    """The line after the function that starts on `start`: Python the next line at indent 0, C the next
    "}" at indent 0, Rust the next "}" at the fn line's indent."""
    if lang == "python":
        return _python_end(lines, start)
    if lang == "c":
        return _c_end(lines, start)
    return _rust_end(lines, start)


def _python_end(lines, start):
    """The end of a Python function: past the indented and blank lines, trailing blank lines left out."""
    end = start + 1
    while end < len(lines) and (lines[end].strip() == "" or lines[end][0].isspace()):
        end += 1
    while end > start + 2 and lines[end - 1].strip() == "":
        end -= 1
    return end


def _c_end(lines, start):
    """The end of a C function: the line after the next "}" at indent 0."""
    end = start + 1
    while end < len(lines) and not lines[end].startswith("}"):
        end += 1
    return min(end + 1, len(lines))


def _rust_end(lines, start):
    """The end of a Rust function: the line after the next "}" at the fn line's indent."""
    indent = lines[start][:len(lines[start]) - len(lines[start].lstrip())]
    end = start + 1
    while end < len(lines) and not _closes(lines[end], indent):
        end += 1
    return min(end + 1, len(lines))


def _closes(line, indent):
    """True for a line that is exactly the indent and a closing brace."""
    return line.strip() == "}" and len(line) - len(line.lstrip()) == len(indent)


# ---- F2: the mutation list ---------------------------------------------------------------------------

def _break_function(func, lang, rng):
    """One mutation of one code line inside the function: (operator, line index, before, after) or None.
    The operator is drawn by rng; a line it does not apply to is passed over for the next one, an
    operator that applies to no line for the next operator."""
    mask = _code_mask(func, lang)
    body = [i for i in range(1, len(func)) if mask[i]]
    if not body:
        return None
    names = _identifiers("".join(func), lang)
    ops = _rotated(OPERATORS, rng.randrange(len(OPERATORS)))
    order = _rotated(body, rng.randrange(len(body)))
    for op in ops:
        hit = _first_hit(op, func, order, lang, names, rng)
        if hit is not None:
            return hit
    return None


def _first_hit(op, lines, order, lang, names, rng):
    """The first line of `order` the operator applies to, as a record; None when none."""
    for i in order:
        after = _MUTATORS[op](lines[i], lang, names, rng)
        if after is not None and after != lines[i]:
            return (op, i, lines[i], after)
    return None


def _rotated(seq, k):
    """The sequence read from position k on, then from the start to k."""
    return list(seq[k:]) + list(seq[:k])


def _with_record(func, record):
    """The function's lines with the record applied: the line replaced, or removed when the after-line
    is empty (a statement taken out of a C or Rust function)."""
    out = list(func)
    if record[3] == "":
        del out[record[1]]
    else:
        out[record[1]] = record[3]
    return out


def _line_hole(base, lines, index, line_text):
    """The characters [start, end) of the line at `index` in a function's lines that start at `base`:
    the before-line in the original function, the after-line in the broken one."""
    start = base + sum(len(l) for l in lines[:index])
    return start, start + len(line_text)


def _apply_operator(line, lang, names, rng):
    """operator_replacement: one operator on the line exchanged for its pair."""
    pairs = [(p, t) for who, p, t in OPERATOR_PAIRS if who in ("*", lang)]
    return _pick(line, pairs, rng)


def _apply_removal(line, lang, names, rng):
    """statement_removal: a simple statement taken out (Python: `pass` at the same indent)."""
    if not _simple_statement(line, lang):
        return None
    if lang != "python":
        return ""
    indent = line[:len(line) - len(line.lstrip())]
    return indent + "pass" + ("\n" if line.endswith("\n") else "")


def _apply_variable(line, lang, names, rng):
    """variable_replacement: one use of a local name on the line renamed to another name of the function."""
    if not _code_only(line, lang):
        return None
    uses = [(m.start(), m.end(), m.group()) for m in NAME.finditer(line)
            if m.group() in names and not line[m.end():].lstrip().startswith("(")]
    if not uses or len(names) < 2:
        return None
    s, e, name = rng.choice(uses)
    others = [n for n in names if n != name]
    return line[:s] + rng.choice(others) + line[e:]


def _apply_constant(line, lang, names, rng):
    """constant_shift: one integer literal n on the line changed to n + 1."""
    if not _code_only(line, lang):
        return None
    hits = [(m.start(), m.end()) for m in NUMBER.finditer(line)]
    if not hits:
        return None
    s, e = rng.choice(hits)
    return line[:s] + str(int(line[s:e]) + 1) + line[e:]


_MUTATORS = {"operator_replacement": _apply_operator, "statement_removal": _apply_removal,
             "variable_replacement": _apply_variable, "constant_shift": _apply_constant}


def _pick(line, pairs, rng):
    """The line with one of the matches of the (pattern, text) pairs, drawn by rng, replaced; None."""
    hits = []
    for pattern, text in pairs:
        hits += [(m.start(), m.end(), text) for m in pattern.finditer(line)]
    if not hits:
        return None
    s, e, text = rng.choice(hits)
    return line[:s] + text + line[e:]


def _simple_statement(line, lang):
    """True for a line that is one whole statement: a block header, a continuation or a brace line is not."""
    s = line.strip()
    if not s or _is_comment(line, lang):
        return False
    code = STRING.sub('""', line)
    if any(code.count(o) != code.count(c) for o, c in BRACKETS):
        return False
    if lang == "python":
        return not s.endswith(PY_BLOCK_ENDS) and not s.startswith(PY_BLOCK_STARTS)
    return s.endswith(";") and "{" not in code and "}" not in code and not s.startswith("else")


def _code_only(line, lang):
    """True for a line with no string literal and no comment start: safe to read names and numbers on."""
    return '"' not in line and "'" not in line and not any(c in line for c in COMMENT_STARTS[lang])


def _code_mask(lines, lang):
    """Which lines of a function are code a mutation may touch: not blank, not a comment, not inside a
    block comment or a triple-quoted string."""
    if lang == "python":
        return _python_mask(lines)
    return _block_mask(lines, lang)


def _python_mask(lines):
    """The code lines of a Python function, outside triple-quoted strings (which never count)."""
    mask, inside = [], False
    for line in lines:
        quoted = line.count('"""') + line.count("'''")
        mask.append(not inside and quoted == 0 and _code_line(line, "python"))
        inside = inside != (quoted % 2 == 1)
    return mask


def _block_mask(lines, lang):
    """The code lines of a C or Rust function, outside block comments."""
    mask, inside = [], False
    for line in lines:
        opened = line.count("/*") - line.count("*/")
        mask.append(not inside and _code_line(line, lang))
        inside = (inside and "*/" not in line) or opened > 0
    return mask


def _code_line(line, lang):
    """True for a line that is neither blank nor a comment."""
    return bool(line.strip()) and not _is_comment(line, lang)


def _identifiers(text, lang):
    """The names a variable replacement may use, in order of first appearance: every identifier of the
    function that is not a keyword and not called."""
    code = _strip_comments(text, lang)
    found = [m.group() for m in NAME.finditer(code)
             if m.group() not in WORDS[lang] and not code[m.end():].lstrip().startswith("(")]
    return list(dict.fromkeys(found))


def _strip_comments(text, lang):
    """The text with string literals emptied and comments removed, for reading names."""
    code = STRING.sub('""', text)
    if lang == "python":
        return re.sub(r"#[^\n]*", "", code)
    return re.sub(r"//[^\n]*|/\*.*?\*/", "", code, flags=re.S)
