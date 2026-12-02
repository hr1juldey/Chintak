"""Mutation-family taxonomy over unified diffs.

Labels a gold diff with typed operators, the way UltraTerminal's converted
tasks carry theirs (func_pm_flip_operators, func_pm_ctrl_invert_if,
func_pm_op_change_const). Ours are derived from real PR diffs.

Priority order defines the primary label:
    invert_control > flip_operator > change_literal > add_guard > remove_guard
Everything else is "other". ``families_for_diff`` returns every matched label
in priority order (multi-label). Pure string functions, no I/O.
"""
from __future__ import annotations

import re

_HEADER = re.compile(
    r"^(diff |index |--- a/|\+\+\+ b/|@@|similarity |rename |"
    r"new file|deleted file|Binary )")

# One simultaneous pass so == -> != is never re-flipped back.
_FLIP_TOKENS = [("==", "!="), ("!=", "=="), ("<=", ">="), (">=", "<="),
                ("&&", "||"), ("||", "&&"), ("<", ">"), (">", "<"),
                (r"\band\b", "or"), (r"\bor\b", "and")]
_FLIP_RE = re.compile("|".join(re.escape(a) if not a.startswith("\\b") else a
                             for a, _ in _FLIP_TOKENS))  # '||' must be escaped
# keyed by the TEXT a match returns (word tokens drop their \b anchors)
_FLIP_MAP = {(a.replace("\\b", "") if a.startswith("\\b") else a): b
             for a, b in _FLIP_TOKENS}

_LITERAL = re.compile(r"\b\d+(?:\.\d+)?\b|\"[^\"]*\"|'[^']*'")
_GUARD_IF = re.compile(r"^\s*(if|elif)\b.*:\s*$")
_GUARD_BODY = re.compile(r"^\s*(return\b|raise\b)")
_NOT = re.compile(r"\bnot\s+|^(\s*\w+\s*)!")


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _changed_lines(diff: str):
    minus, plus = [], []
    for ln in diff.splitlines():
        if _HEADER.match(ln):
            continue
        if ln.startswith("-"):
            minus.append(ln[1:])
        elif ln.startswith("+"):
            plus.append(ln[1:])
    return [_norm(x) for x in minus], [_norm(x) for x in plus]


def _flip(s: str) -> str:
    return _FLIP_RE.sub(lambda m: _FLIP_MAP[m.group(0)], s)


def _invert(s: str) -> str:
    m = _NOT.search(s)
    if not m:
        return s
    a, b = m.span()
    return _norm(s[:a] + s[b:])


def _strip_literals(s: str) -> str:
    return _LITERAL.sub("#", s)


def _pairs(minus, plus):
    n = min(len(minus), len(plus))
    return [(minus[i], plus[i]) for i in range(n) if minus[i] != plus[i]]


def families_for_diff(diff: str) -> list[str]:
    minus, plus = _changed_lines(diff)
    pairs = _pairs(minus, plus)
    out = []
    if any(_invert(a) == b for a, b in pairs):
        out.append("invert_control")
    if any(_flip(a) == b for a, b in pairs):
        out.append("flip_operator")
    if any(_strip_literals(a) == _strip_literals(b) and
           _LITERAL.findall(a) != _LITERAL.findall(b) for a, b in pairs):
        out.append("change_literal")
    if plus and not minus and any(_GUARD_IF.match(p) for p in plus) and \
            any(_GUARD_BODY.match(p) for p in plus):
        out.append("add_guard")
    if minus and not plus and any(_GUARD_IF.match(m) for m in minus) and \
            any(_GUARD_BODY.match(m) for m in minus):
        out.append("remove_guard")
    return out


def classify_mutation(diff: str) -> str:
    fams = families_for_diff(diff)
    return fams[0] if fams else "other"
