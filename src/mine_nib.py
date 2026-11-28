"""Nib SFT mining: shared logic (unit-tested).

episode_ok: structural filter for mined candidates. The leak law is enforced
here (banned keys = every dev/eval episode key). Full F2P audit is the
downstream stage — these are TRAINING candidates, not eval episodes.
"""
from __future__ import annotations

REPOS = [
    "fastapi/fastapi", "Textualize/rich", "pydantic/pydantic",
    "encode/httpx", "encode/starlette", "encode/uvicorn",
    "tiangolo/typer", "python-anyio/anyio", "aio-libs/aiohttp",
    "marshmallow-code/marshmallow", "psf/black", "tox-dev/tox",
    "sphinx-doc/sphinx", "urllib3/urllib3", "python-poetry/poetry",
    "pandas-dev/pandas", "huggingface/transformers", "sympy/sympy",
    "scikit-learn/scikit-learn", "matplotlib/matplotlib", "django/django",
    "pypa/pip", "twisted/twisted", "celery/celery",
    "google/python-fire", "boltons/boltons", "more-itertools/more-itertools",
    "tkem/cachetools", "jcrist/msgspec", "ijl/orjson",
    "dateutil/dateutil",
]


def episode_ok(ep, tok, banned: set) -> tuple[bool, str]:
    if (ep.repo, ep.pr_number) in banned:
        return False, "banned: dev/eval overlap (leak law)"
    if not (ep.f2p_nodes or ep.f2p_files):
        return False, "no f2p test nodes"
    from scripts.bench_base import hunk_split
    split = hunk_split(ep)
    if split is None:
        return False, "no canvas hunk"
    _, _, gold, _ = split
    if not gold.strip():
        return False, "empty gold"
    import ast
    try:
        ast.parse(gold)
    except SyntaxError:
        return False, "gold does not parse"
    n = len(tok.encode(gold))
    if n < 24:
        return False, f"gold too short ({n} tok)"
    if n > 512:
        return False, f"gold too long ({n} tok)"
    return True, "ok"
