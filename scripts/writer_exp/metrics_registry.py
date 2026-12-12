"""Every metric the live gym logs, with its unit and its meaning. One source: configs/metrics.toml.
A name that is not declared there is refused: no more letters without a meaning."""
from __future__ import annotations

import re
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]
WORDS = ("unit", "meaning", "high", "low")


class Registry:
    def __init__(self, path: Path = HERE / "configs" / "metrics.toml") -> None:
        doc = tomllib.loads(Path(path).read_text())
        self.m, self.patterns = doc.get("metric", {}), list(doc.get("pattern", {}).values())

    @property
    def names(self) -> list[str]:
        return sorted(self.m)

    def entry(self, name: str) -> dict:
        e = self.m.get(name) or next((p for p in self.patterns if re.search(p["regex"], name)), None)
        if e is None:
            raise KeyError(f"metric {name!r} is not declared in configs/metrics.toml: no unit, no meaning")
        for word in WORDS:
            if not e.get(word):
                raise KeyError(f"metric {name!r} has no {word} in configs/metrics.toml")
        return e

    def check(self, name: str) -> None:
        self.entry(name)

    def unit(self, name: str) -> str:
        return self.entry(name)["unit"]

    def log(self, ml, name: str, value: float, step: int) -> None:
        """One declared metric at its step. `ml` is anything with log_metrics, or None when MLflow is off."""
        self.check(name)
        if ml is not None:
            ml.log_metrics({name: float(value)}, step=step)
