"""Shares of the dictionary pull over the levels: a uniform base plus a proportional extra, or the fine levels alone.

The trainer takes `commit_weights` (32 shares, sum 1) next to `commit` (the total pull). In the quantizer the two
terms of level i are multiplied by share_i x 32 (reference/ncm/models/quant.py, the VQ loop), so a level's pull in
"uniform" units (the uniform total that would feel the same there) is total x share_i x 32.
Measured on 5 December (scratch pull_weights.json): level 1 takes 38 percent of the pull, levels 2 to 24 sixteen,
levels 25 to 32 forty-six. `uv run python scripts/pull_shares.py <dir>` writes the two files of the 6 December
test and prints their forces; and the 48 level file of the appended codebook (6 December: levels 1 to 24 at 10,
levels 25 to 48 at 20, total 15). Tests: tests/test_codec_v2_blend.py."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

LEVELS, MIDDLE, FINE = 32, 23, 8            # level 1 | levels 2..24 | levels 25..32
PROP = (0.38, 0.16, 0.46)                   # the measured shares of the three bands


def proportional() -> list[float]:
    return [PROP[0]] + [PROP[1] / MIDDLE] * MIDDLE + [PROP[2] / FINE] * FINE


def blend(alpha: float) -> list[float]:
    """Each level gets (1 - alpha) of a uniform share plus alpha of its proportional share."""
    p = proportional()
    w = [(1.0 - alpha) / LEVELS + alpha * x for x in p]
    return [x / sum(w) for x in w]


def fine_extra(extra: float, total: float = 10.0, levels: int = LEVELS, fine: int = FINE) -> tuple[list[float], float]:
    """Levels 1 to (levels - fine) stay at exactly the pull `total`; the last `fine` levels get `total + extra`.
    Returns the shares and the total they must be used with. The default is the 32 levels of the 6 December test
    (levels 1 to 24 at 10, levels 25 to 32 at 20, total 12.5); 48 levels with 24 fine ones give the total 15."""
    pulls = [total] * (levels - fine) + [total + extra] * fine
    return [p / sum(pulls) for p in pulls], sum(pulls) / levels


def forces(shares: list[float], total: float, levels: int | None = None) -> list[float]:
    """The uniform total that would feel the same on each level (in a model of `levels` levels, by default the list's)."""
    return [total * s * (len(shares) if levels is None else levels) for s in shares]


def write(path: Path, name: str, shares: list[float], total: float, design: dict) -> dict:
    body = json.dumps([round(float(x), 10) for x in shares])
    doc = {"name": name, "total": total, "weights": json.loads(body),
           "forces": [round(f, 6) for f in forces(shares, total)],
           "design": design, "sha256": hashlib.sha256(body.encode()).hexdigest()}
    path.write_text(json.dumps(doc, indent=1) + "\n")
    return doc


def main(argv: list[str]) -> int:
    out = Path(argv[1] if len(argv) > 1 else ".")
    out.mkdir(parents=True, exist_ok=True)
    fine, fine_total = fine_extra(10.0)
    files = [write(out / "weights_blend30.json", "blend30", blend(0.3), 10.0,
                   {"base": "uniform", "proportional_extra": 0.3, "bands": list(PROP)}),
             write(out / "weights_fine20.json", "fine20", fine, fine_total,
                   {"levels_1_to_24_pull": 10.0, "levels_25_to_32_pull": 20.0})]
    fine48, total48 = fine_extra(10.0, levels=48, fine=24)       # 6 December: 16 levels appended on the trained 32
    files.append(write(out / "weights_fine20_48.json", "fine20_48", fine48, total48,
                       {"levels": 48, "levels_1_to_24_pull": 10.0, "levels_25_to_48_pull": 20.0}))
    for d in files:
        print(d["name"], "total", d["total"], "| uniform-equivalent pull: level 1", d["forces"][0],
              "| levels 2-24", d["forces"][1], "| levels 25-32", d["forces"][-1], "| sha", d["sha256"][:12])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
