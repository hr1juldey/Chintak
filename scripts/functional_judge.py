"""Functional judge: apply a candidate edit to the real base file and run
the episode's F2P tests (ruling 0b; user 09:05: "functional copy has to be
possible" — exact line matching is a copy-paste test, not a fix test).

One subprocess per episode (crash containment), N in parallel. Reports
parse_ok (the spliced file still parses), f2p_pass (the tests the gold
fix made pass now pass), error/skip counts, per-repo breakdown.

POSITIVE CONTROL: `--gens results/gold_gens.jsonl --cond gold` must pass
~100%; if it does not, the judge is invalid and every other number from
it is void. Run it first on any new corpus.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def candidates(gens: Path, cond: str, k: int) -> list[tuple[str, int]]:
    seen = []
    for line in gens.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("cond") == cond and int(r.get("k", 0)) == k:
            key = (r["repo"], int(r["pr"]))
            if key not in seen:
                seen.append(key)
    return seen


def judge_one(key, gens: Path, cond: str, k: int, timeout: int,
              modes: str = "") -> dict:
    repo, pr = key
    audit = ROOT / "runs" / "overnight" / "audit" / f"{repo}_{pr}.json"
    if not audit.exists():
        return {"repo": repo, "pr": pr, "skipped": "no_venv"}
    cmd = ["/home/riju279/.local/bin/uv", "run", "python", "scripts/bench_one.py",
           repo, str(pr), str(gens), cond, str(k)] + ([modes] if modes else [])
    try:
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                           timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"repo": repo, "pr": pr, "error": "timeout"}
    lines = (r.stdout or "").strip().splitlines()
    try:
        return json.loads(lines[-1])
    except Exception:
        return {"repo": repo, "pr": pr,
                "error": f"rc={r.returncode}: {(r.stderr or '')[-300:]}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", required=True)
    ap.add_argument("--cond", required=True)
    ap.add_argument("--k", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--out", required=True)
    ap.add_argument("--calibrate", default="",
                    help="gold-control JSON; episodes whose GOLD failed under "
                         "this judge are excluded (counted as "
                         "excluded_gold_fail), never silently dropped")
    ap.add_argument("--normalize", action="store_true",
                    help="drop candidate lines that duplicate the boundary "
                         "context (LM shape normalization; see bench_one)")
    ap.add_argument("--whole", action="store_true",
                    help="candidate is the ENTIRE canvas file (LM full-file "
                         "protocol), not a fragment to splice")
    ap.add_argument("--load-bearing", default="",
                    help="results/load_bearing.json; episodes whose canvas does "
                         "not make the tests fail when reverted are excluded "
                         "(counted as excluded_not_load_bearing): any text passes them")
    args = ap.parse_args()
    modes = ",".join(m for m, on in (("normalize", args.normalize), ("whole", args.whole)) if on)
    gens = (ROOT / args.gens) if not Path(args.gens).is_absolute() else Path(args.gens)
    keys = candidates(gens, args.cond, args.k)
    excluded = {}
    if args.calibrate and args.cond != "gold":
        cal = json.loads((ROOT / args.calibrate).read_text())
        for r in cal["results"]:
            if r.get("f2p_pass") is False:
                excluded[(r["repo"], r["pr"])] = "gold_fails_harness"
        before = len(keys)
        keys = [k for k in keys if k not in excluded]
        n_excluded = before - len(keys)
        print(f"calibration: excluded {n_excluded} episodes whose gold "
              f"fails this judge (env-flaky F2P file / invalid node ids)", flush=True)
    else:
        n_excluded = 0
    n_not_lb = 0
    if args.load_bearing and args.cond != "gold":
        lb = json.loads((ROOT / args.load_bearing).read_text())
        want = "whole" if args.whole else "frag"
        bad = {(r["repo"], int(r["pr"])) for r in lb["results"] if not r.get(want)}
        before = len(keys)
        keys = [k for k in keys if k not in bad]
        n_not_lb = before - len(keys)
        print(f"load-bearing: excluded {n_not_lb} episodes whose canvas does not "
              f"make the F2P tests fail ({want} protocol) — any candidate passes", flush=True)
    if args.limit:
        keys = keys[:args.limit]
    print(f"judging {len(keys)} candidates ({args.cond} k={args.k}) with "
          f"{args.workers} workers", flush=True)
    t0 = time.time()
    results = []
    # PARALLEL ACROSS REPOS, SERIAL WITHIN A REPO. Every episode does
    # `pip install -e <its worktree>` into the SHARED per-repo venv; two
    # same-repo episodes in flight at once overwrite each other's package
    # location and the tests import a neighbour's worktree. 09:40 control:
    # pytest gold 26/45 under 6 mixed workers, passing serially.
    by_repo = {}
    for kk in keys:
        by_repo.setdefault(kk[0], []).append(kk)

    def run_repo(kks):
        return [judge_one(kk, gens, args.cond, args.k, args.timeout, modes)
                for kk in kks]

    with ThreadPoolExecutor(max_workers=max(1, min(args.workers, len(by_repo)))) as ex:
        for batch in ex.map(run_repo, list(by_repo.values())):
            for res in batch:
                results.append(res)
                tag = ("PASS" if res.get("f2p_pass") else
                       "parse_fail" if res.get("parse_ok") is False else
                       "skip" if "skipped" in res else
                       "ERR" if "error" in res else "fail")
                print(f"  {res['repo']}#{res['pr']}: {tag} {res.get('seconds', '')}",
                      flush=True)
    judged = [r for r in results if "f2p_pass" in r]
    n = max(1, len(judged))
    per_repo = defaultdict(lambda: [0, 0])
    for r in judged:
        per_repo[r["repo"]][1] += 1
        per_repo[r["repo"]][0] += int(r["f2p_pass"])
    payload = {
        "gens": str(gens), "cond": args.cond, "k": args.k,
        "calibrated_with": args.calibrate or None,
        "excluded_gold_fail": n_excluded,
        "excluded_not_load_bearing": n_not_lb,
        "load_bearing": args.load_bearing or None,
        "modes": modes or None,
        "candidates": len(keys), "judged": len(judged),
        "skipped": dict(Counter(r.get("skipped") for r in results if "skipped" in r)),
        "errors": sum(1 for r in results if "error" in r),
        "parse_ok_rate": round(sum(1 for r in judged if r.get("parse_ok") is not False) / n, 4),
        "f2p_pass_rate": round(sum(1 for r in judged if r["f2p_pass"]) / n, 4),
        "f2p_pass_rate_parse_ok_only": round(
            sum(1 for r in judged if r["f2p_pass"]) /
            max(1, sum(1 for r in judged if r.get("parse_ok") is not False)), 4),
        "per_repo": {k: f"{v[0]}/{v[1]}" for k, v in per_repo.items()},
        "wall_clock_s": round(time.time() - t0, 1),
        "results": results,
    }
    if args.cond.startswith("gold") and payload["f2p_pass_rate"] < 0.95:
        payload["JUDGE_VALID"] = False
        print("JUDGE INVALID: gold control did not pass >= 95%", flush=True)
    else:
        payload["JUDGE_VALID"] = True
    out = ROOT / args.out
    out.write_text(json.dumps(payload, indent=2))
    print(json.dumps({k: v for k, v in payload.items() if k != "results"}, indent=2))
    print("FUNCTIONAL_JUDGE_DONE", flush=True)


if __name__ == "__main__":
    main()
