"""The register of answered questions is built, complete, and names only evidence that exists."""
import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT, PAGE = ROOT / "scripts/register_build.py", ROOT / "docs/REGISTER.md"


def _load():
    spec = importlib.util.spec_from_file_location("register_build", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_every_evidence_path_named_as_a_file_exists():
    mod = _load()
    missing = [w for *_, w in mod.ANSWERED if w.startswith(("docs/", "runs/")) and not (ROOT / w).exists()]
    assert missing == []


def test_the_page_on_disk_is_what_the_script_builds_today():
    before = PAGE.read_text()
    run = subprocess.run([sys.executable, str(SCRIPT)], cwd=ROOT, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-400:]
    after = PAGE.read_text()
    assert after.count("Answer:") == len(_load().ANSWERED)
    assert "## 1. Answered." in after and "## 5. Open." in after and "## 6. Every failure" in after
    assert before.splitlines()[22:] == after.splitlines()[22:], "docs/REGISTER.md on disk is stale: rebuild it"
