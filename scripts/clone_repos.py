"""Clone primary + fallback repos (overnight amendment: 6 + 3)."""
import subprocess
from pathlib import Path

DEST = Path(__file__).resolve().parent.parent / "data" / "repos"
PRIMARY = ["pallets/flask", "psf/requests", "pallets/click",
           "networkx/networkx", "sqlalchemy/sqlalchemy", "pytest-dev/pytest"]
FALLBACK = ["pallets/werkzeug", "pallets/jinja2", "python-attrs/attrs"]


def clone(slug: str) -> None:
    dest = DEST / slug.split("/")[1]
    if dest.exists():
        print(f"skip {slug}")
        return
    subprocess.run(["git", "clone", "--quiet", f"https://github.com/{slug}.git",
                    str(dest)], check=True)
    print(f"cloned {slug}")


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    for slug in PRIMARY + FALLBACK:
        clone(slug)
