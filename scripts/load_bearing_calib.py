#!/usr/bin/env python
"""Load-bearing calibration for the functional judge (2026-12-03 13:20).

"Gold passes" is necessary, not sufficient: the canvas must be what makes
the F2P tests pass. For every judgeable episode this builds the workspace
exactly as the judge does — full gold diff applied — but reverts the canvas
to its BASE content (whole file for the whole-file protocol, region only for
the fragment protocol) and runs the F2P FILE tests. They must FAIL for real
(pytest exit 1). Exit 4/5 means nothing ran and is never a fail.

Why it exists: 5 of the "judgeable 72" had canvases that cannot influence the
tests on this platform (click#1591 canvas is the Windows-only _winconsole
module; click#1807 is docs/conf.py). Any candidate text passed them, and the
arena's own load-bearing check had read pytest's exit 4 ("node not found")
as red.

Output: results/load_bearing.json. The judge consumes it with
--load-bearing and counts excluded_not_load_bearing.
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import arena  # noqa: E402

BENCH = ["/home/riju279/.local/bin/uv", "run", "python", "scripts/bench_one.py"]
MODES = ("lb_whole", "lb_frag")


def calib_one(repo: str, pr: int, timeout: int = 900) -> dict:
    row = {"repo": repo, "pr": pr}
    for mode in MODES:
        try:
            r = arena.run([*BENCH, repo, str(pr), "none", "gold", "0", mode],
                          cwd=ROOT, timeout=timeout)
            lines = [l for l in (r.get("out") or "").splitlines() if l.startswith("{")]
            d = json.loads(lines[-1]) if lines else {"error": "no output"}
        except Exception as e:                           # noqa: BLE001
            d = {"error": f"{type(e).__name__}: {e}"[:200]}
        row[mode] = d
        row["path"] = d.get("path")
    row["whole"] = bool(row.get("lb_whole", {}).get("lb_fail"))
    row["frag"] = bool(row.get("lb_frag", {}).get("lb_fail"))
    return row


def main() -> None:
    src = sys.argv[1] if len(sys.argv) > 1 else "results/functional_gold_control.json"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("results/load_bearing.json")
    cal = json.loads((ROOT / src).read_text())
    keys = [(r["repo"], int(r["pr"])) for r in cal["results"] if r.get("f2p_pass")]
    print(f"load-bearing calibration on {len(keys)} judgeable episodes", flush=True)
    t0 = time.time()
    by_repo: dict[str, list] = defaultdict(list)
    for k in keys:
        by_repo[k[0]].append(k)
    rows: list[dict] = []
    with ThreadPoolExecutor(max_workers=max(1, min(3, len(by_repo)))) as ex:
        for batch in ex.map(lambda ks: [calib_one(*k) for k in ks], list(by_repo.values())):
            for row in batch:
                rows.append(row)
                print(f"  {row['repo']}#{row['pr']} {row.get('path')}: "
                      f"whole={'FAILS' if row['whole'] else 'passes(any text)'} "
                      f"frag={'FAILS' if row['frag'] else 'passes(any text)'}", flush=True)
    payload = {
        "source": src, "episodes": len(rows),
        "whole_load_bearing": sum(r["whole"] for r in rows),
        "frag_load_bearing": sum(r["frag"] for r in rows),
        "both": sum(r["whole"] and r["frag"] for r in rows),
        "wall_clock_s": round(time.time() - t0, 1),
        "results": rows,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(json.dumps({k: v for k, v in payload.items() if k != "results"}, indent=2))
    print("LOAD_BEARING_DONE", flush=True)


if __name__ == "__main__":
    main()
