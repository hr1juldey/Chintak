"""Repo probe -> manifest: python_requires, runner, lint, test files (GYM_DESIGN §6)."""
from __future__ import annotations
import re
from pathlib import Path


def python_requires(checkout: Path) -> str:
    py = checkout / "pyproject.toml"
    if py.exists():
        m = re.search(r'requires-python\s*=\s*"([^"]+)"', py.read_text())
        if m:
            return m.group(1)
    cfg = checkout / "setup.cfg"
    if cfg.exists():
        m = re.search(r'python_requires\s*=\s*([^\n#]+)', cfg.read_text())
        if m:
            return m.group(1).strip()
    setup = checkout / "setup.py"
    if setup.exists():
        m = re.search(r'python_requires\s*=\s*["\']([^"\']+)', setup.read_text())
        if m:
            return m.group(1)
    return ">=3.8"


def runner(checkout: Path) -> str:
    if (checkout / "noxfile.py").exists():
        return "nox"
    for fn in ("pyproject.toml", "setup.cfg", "tox.ini"):
        f = checkout / fn
        if f.exists() and "pytest" in f.read_text():
            return "pytest"
    if any(checkout.glob("test_*.py")) or (checkout / "tests").is_dir():
        return "pytest"
    return "unittest"


def lint(checkout: Path) -> list[str]:
    found = []
    for name in (".flake8", "ruff.toml", ".pre-commit-config.yaml"):
        if (checkout / name).exists():
            found.append(name)
    for name, tag in (("setup.cfg", "[flake8]"), ("pyproject.toml", "[tool.ruff")):
        f = checkout / name
        if f.exists() and tag in f.read_text():
            found.append(name)
    return found


def test_files(checkout: Path, cap: int = 500) -> list[str]:
    files = {str(p.relative_to(checkout)) for p in checkout.rglob("test_*.py")}
    files |= {str(p.relative_to(checkout)) for p in checkout.rglob("*_test.py")}
    if (checkout / "tests").is_dir():
        files |= {str(p.relative_to(checkout)) for p in (checkout / "tests").rglob("*.py")}
    return sorted(files)[:cap]


def probe(checkout: Path) -> dict:
    return {"python_requires": python_requires(checkout),
            "runner": runner(checkout),
            "lint": lint(checkout),
            "test_files": test_files(checkout)}


def era_for(merged_at: str) -> str:
    """Predetermined era mapping (plan amendment): mergedAt -> uv Python."""
    year = int(merged_at[:4])
    if year <= 2020:
        return "3.8"
    if year == 2021:
        return "3.9"
    if year == 2022:
        return "3.10"
    return "3.11"
