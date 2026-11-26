"""Base control-arm benchmark: the writer AS-IS (AR head intact, greedy FIM).

For each G1v-pass episode: checkout at sha_base, build prefix/suffix around
the first hunk, greedy FIM-generate the middle, write it, run F2P tests.
Output: results/base_bench.json — THE CONTROL-ARM NUMBER. No tuning here.
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import arena  # noqa: E402
from src.audit import era_venv, _pytest, WORKROOT  # noqa: E402
from src.episodes import load_episodes  # noqa: E402
from src.probe import era_for  # noqa: E402
from src.track import gate_run  # noqa: E402
from src.writer import load_writer, generate_middle  # noqa: E402


def pass_episodes(max_n: int) -> list:
    audit_dir = ROOT / "runs" / "overnight" / "audit"
    eps = {}
    for f in sorted((ROOT / "data" / "episodes").glob("*.jsonl")):
        for e in load_episodes(f):
            eps[(e.repo, e.pr_number)] = e
    out = []
    for f in sorted(audit_dir.glob("*.json")):
        rec = json.loads(f.read_text())
        if rec.get("g1v_status") == "pass":
            ep = eps.get((rec["repo"], rec["pr"]))
            if ep:
                out.append((ep, rec))
    return out[:max_n]


def hunk_split(ep) -> tuple[str, str, str, str] | None:
    """First NON-TEST hunk -> (path, prefix, middle_gold, suffix). Test-file
    canvases would let the model game the reward by writing its own tests."""
    import re as _re
    import subprocess
    from src.miner import TEST_RE
    h = next((h for h in ep.hunks if not TEST_RE.search(h.path)), None)
    if h is None:
        return None
    base_file = subprocess.run(
        ["git", "-C", str(ROOT / "data" / "repos" / ep.repo), "show",
         f"{ep.sha_base}:{h.path}"], capture_output=True
    ).stdout.decode(errors="replace")
    lines = base_file.splitlines()
    start = max(0, h.old_start - 1)
    end = start + len(h.old_lines)
    prefix = "\n".join(lines[:start])
    suffix = "\n".join(lines[end:])
    gold = "\n".join(h.new_lines)
    return h.path, prefix, gold, suffix


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", default="results/base_bench.json")
    args = ap.parse_args()

    eps = pass_episodes(args.n)
    if not eps:
        print(json.dumps({"error": "no g1v-pass episodes available"}))
        return
    model, tok = load_writer()
    results = []
    t0 = time.time()
    for ep, rec in eps:
        split = hunk_split(ep)
        if split is None:                       # test-only episode: skip bench
            continue
        path, prefix, gold, suffix = split
        wd = WORKROOT / f"bench_{ep.repo}_{ep.pr_number}"
        try:
            arena.cleanup(ROOT / "data" / "repos" / ep.repo, wd)
        except Exception:
            pass
        try:
            t_ep = time.time()
            gen = generate_middle(model, tok, prefix[-1500:], suffix[:1500])
            arena.checkout(ROOT / "data" / "repos" / ep.repo, ep.sha_base, wd)
            new_content = prefix + "\n" + gen.strip("\n") + "\n" + suffix
            (wd / path).parent.mkdir(parents=True, exist_ok=True)
            (wd / path).write_text(new_content)
            venv = Path(rec.get("venv") or "")
            if not venv.exists():                 # fallback: era heuristic
                venv = era_venv(ep.repo, era_for(ep.merged_at))
            targets = ep.f2p_nodes or ep.f2p_files
            res = _pytest(venv, wd, targets)
            results.append({
                "repo": ep.repo, "pr": ep.pr_number, "path": path,
                "f2p_pass": res["exit"] == 0, "gen_chars": len(gen),
                "gold_chars": len(gold), "seconds": round(time.time() - t_ep, 1)})
            print(f"{ep.repo}#{ep.pr_number}: pass={res['exit'] == 0}", flush=True)
        except Exception as e:
            results.append({"repo": ep.repo, "pr": ep.pr_number,
                            "error": f"{type(e).__name__}: {str(e)[:200]}"})
        finally:
            try:
                arena.cleanup(ROOT / "data" / "repos" / ep.repo, wd)
            except Exception:
                pass
    n = max(1, len(results))
    payload = {"episodes": len(results),
               "f2p_pass_rate": round(sum(1 for r in results
                                          if r.get("f2p_pass")) / n, 4),
               "error_rate": round(sum(1 for r in results
                                       if "error" in r) / n, 4),
               "wall_clock_s": round(time.time() - t0, 1),
               "results": results}
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(json.dumps({k: v for k, v in payload.items() if k != "results"}))
    with gate_run("bench_base", params={"writer": "Qwen2.5-Coder-1.5B-Base",
                                        "dtype": "bfloat16",
                                        "decode": "greedy-fim",
                                        "n": len(results)}) as r:
        r.log_metrics({k: payload[k] for k in
                       ("episodes", "f2p_pass_rate", "error_rate")})
        r.log_artifact_json(args.out, payload)


if __name__ == "__main__":
    main()
