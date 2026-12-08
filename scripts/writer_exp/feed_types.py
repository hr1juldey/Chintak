"""The shared shapes of the write-side feeding pipeline (plan v2, 8 December 2026; the night run of 9 December).

Every module of the pipeline speaks these three shapes and nothing else:
  Row      one thing to teach from: a page of the stack (tokens already cut) or an edit row (texts)
  Choice   what the mixer decided for lesson number n: language, source, form, level, hole, the disturbances
  Lesson   what the trainer receives: the answer frame (`page`, tokens), the hole in it (`span`), and what the
           body sees (`ctx`, tokens). A lesson that does not fit comes back with ok=False and a reason.

Nobody edits this file while a run or a build reads it. Add a field with a default; never change a meaning."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

LANGS = ("python", "c", "rust")
SOURCES = ("pages", "synthetic", "real")       # our pages (the stack), NextCoder, CommitPackFT-rated + EditPackFT
FORMS = ("F1", "F2", "F3", "F4")
LEVELS = tuple(range(1, 49))
HOLES = (64, 128, 256, 512)
MAX_CONTEXT, MAX_PAGE = 1400, 1024              # a lesson at most 1,400 tokens, the frame at most 1,024
MAX_PASSES = 4                                  # the owner, 8 December 21:50: a real-commit row may return, up to four passes
VAGUE = "this function is broken, find what is wrong and fix it"


@dataclass(frozen=True)
class Row:
    """One thing to teach from. `rid` is absolute: "<source>|<lang>|<file>|<row>". A page of the stack carries
    its tokens cut to the frame; an edit row carries texts (new code, old code, the written instruction)."""
    rid: str
    lang: str
    source: str
    new_code: str = ""
    old_code: str = ""
    instruction: str = ""
    page_tokens: tuple | None = None
    from_buffer: bool = False
    pass_no: int = 1


@dataclass(frozen=True)
class Choice:
    """The mixer's decision for lesson number n. The static parts are a pure function of (seed, n)."""
    n: int
    lang: str
    source: str
    form: str
    level: int
    hole: int
    d: float
    surprise: bool
    swap_levels: tuple = ()        # D1: the levels before `level` whose given codes become random
    instruction_noise: bool = False   # D2
    vague: bool = False               # D3 (F2 only)
    code_noise: float = 0.0           # D4: the share of lines churned


@dataclass
class Lesson:
    ok: bool
    reason: str = ""               # when not ok: too_long, page_short, no_function, no_change, no_hole
    lang: str = ""
    source: str = ""
    form: str = ""
    rid: str = ""
    pass_no: int = 1
    from_buffer: bool = False
    level: int = 0
    hole: int = 0
    d: float = 0.0
    surprise: bool = False
    page: np.ndarray | None = None    # the answer frame: tokens, at most MAX_PAGE
    span: tuple = (0, 0)              # the hole inside `page`
    ctx: np.ndarray | None = None     # what the body sees: tokens, at most MAX_CONTEXT
    mutation: tuple | None = None     # F2: (operator, line number, the line before, the line after)
    meta: dict = field(default_factory=dict)


def empty_lesson(reason: str, **kw) -> Lesson:
    """A lesson the trainer drops without teaching; the reason is counted in the update line."""
    known = {k: v for k, v in kw.items() if k in Lesson.__dataclass_fields__}
    return Lesson(ok=False, reason=reason, **known)
