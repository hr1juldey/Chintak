"""Harness self-test v2 + canvas discovery — validates the bench protocol.

A canvas hunk is VALID for an episode iff:
  null   (gold applied, canvas hunk reverted to base)  FAILS the f2p nodes
  oracle (null + gold middle spliced in)               PASSES the f2p nodes

Episodes where no hunk is load-bearing are not benchable under single-hunk
holdout (counted + skipped, reason recorded). Output: canvas map (per episode:
hunk path, line span, token counts) -> results/canvas_map.json, and the
harness self-test verdict -> results/harness_selftest.json.
"""
from __future__ import annotations
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import arena  # noqa: E402
from src.audit import _pytest  # noqa: E402
from src.episodes import load_episodes  # noqa: E402
from scripts.bench_base import WORKROOT, pass_episodes, prepare_workspace  # noqa: E402
from src.miner import TEST_RE  # noqa: E402


def candidate_hunks(ep):
    per_file: dict[str, int] = {}
    for h in ep.hunks:
        per_file[h.path] = per_file.get(h.path, 0) + 1
    # non-test hunks in single-hunk files first, then non-test in multi files
    singles = [h for h in ep.hunks if not TEST_RE.search(h.path) and per_file[h.path] == 1]
    multis = [h for h in ep.hunks if not TEST_RE.search(h.path) and per_file[h.path] > 1]
    return singles + multis


def count_tokens(text: str) -> int:
    try:
        from transformers import AutoTokenizer
        global _TOK
        if "_TOK" not in globals():
            _TOK = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-1.5B")
        return len(_TOK.encode(text))
    except Exception:
        return -1


def probe_hunk(ep, rec, hunk, venv) -> dict | None:
    wd = WORKROOT / f"canvasprobe_{ep.repo}_{ep.pr_number}"
    middle_gold = "\n".join(hunk.new_lines)
    # null: gold minus canvas (empty middle = base region restored)
    arena.cleanup(ROOT / "data" / "repos" / ep.repo, wd)
    if prepare_workspace(ep, "", wd, venv, hunk=hunk) is None:
        return None
    null_res = _pytest(venv, wd, ep.f2p_nodes or ep.f2p_files)
    null_fail = null_res["exit"] != 0
    # oracle: gold middle spliced in
    arena.cleanup(ROOT / "data" / "repos" / ep.repo, wd)
    if prepare_workspace(ep, middle_gold, wd, venv, hunk=hunk) is None:
        return None
    oracle_res = _pytest(venv, wd, ep.f2p_nodes or ep.f2p_files)
    oracle_pass = oracle_res["exit"] == 0
    arena.cleanup(ROOT / "data" / "repos" / ep.repo, wd)
    return {"null_fail": null_fail, "oracle_pass": oracle_pass}


def main(n: int = 12):
    eps = pass_episodes(n)
    canvas_map, verdicts = {}, []
    t0 = time.time()
    for ep, rec in eps:
        venv = Path(rec.get("venv") or "")
        if not venv.exists():
            verdicts.append({"repo": ep.repo, "pr": ep.pr_number, "skip": "no venv"})
            continue
        found = None
        for hunk in candidate_hunks(ep)[:4]:          # probe up to 4 hunks
            r = probe_hunk(ep, rec, hunk, venv)
            if r and r["null_fail"] and r["oracle_pass"]:
                found = hunk
                break
        if found is None:
            # report why (probe first hunk's result for diagnostics)
            r0 = probe_hunk(ep, rec, candidate_hunks(ep)[0], venv) if candidate_hunks(ep) else None
            verdicts.append({"repo": ep.repo, "pr": ep.pr_number, "benchable": False,
                             "first_probe": r0,
                             "reason": "no load-bearing single hunk"})
            print(f"{ep.repo}#{ep.pr_number}: NOT benchable ({r0})", flush=True)
            continue
        gold_mid = "\n".join(found.new_lines)
        canvas_map[f"{ep.repo}_{ep.pr_number}"] = {
            "path": found.path, "old_start": found.old_start,
            "gold_tokens": count_tokens(gold_mid),
            "context_tokens": count_tokens(
                "\n".join(found.old_lines[:3] + found.old_lines[-3:])),
        }
        verdicts.append({"repo": ep.repo, "pr": ep.pr_number, "benchable": True,
                         "canvas": found.path})
        print(f"{ep.repo}#{ep.pr_number}: canvas {found.path} "
              f"({canvas_map[f'{ep.repo}_{ep.pr_number}']['gold_tokens']} tok)",
              flush=True)
    out = ROOT / "results"
    (out / "canvas_map.json").write_text(json.dumps(canvas_map, indent=2))
    benchable = [v for v in verdicts if v.get("benchable")]
    summary = {"episodes_probed": len(eps), "benchable": len(benchable),
               "not_benchable": len(verdicts) - len(benchable),
               "mean_canvas_tokens": (sum(c["gold_tokens"] for c in canvas_map.values())
                                      / max(1, len(canvas_map))),
               "wall_s": round(time.time() - t0, 1)}
    (out / "harness_selftest.json").write_text(
        json.dumps({"summary": summary, "verdicts": verdicts}, indent=2))
    print("SELFTEST:", json.dumps(summary))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 12)
