"""Task-unit measurement: how long are functions and gold edit hunks in OUR
data, in GPT-2 tokens (the codec's tokenizer)? Decides whether the codec
window (48, inherited from the paper's XSum recipe) matches the natural edit
unit, or whether a 128-token window is the right target.

Measures:
  1. function token lengths across our 9 repos (ast-parsed)
  2. gold edit-middle token lengths across the 160 verified episodes
  3. how many 48-token windows vs 128-token windows the median edit needs
"""
from __future__ import annotations
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.bench_base import hunk_split  # noqa: E402
from src.episodes import load_episodes  # noqa: E402
from transformers import GPT2TokenizerFast  # noqa: E402

OUT = ROOT / "results" / "task_unit_measurement.json"


def main():
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    import ast

    print("function lengths in our repos...", flush=True)
    fn_lens = []
    files = [f for f in (ROOT / "data" / "repos").rglob("*.py")
             if "/.venv" not in str(f) and f.stat().st_size < 200_000]
    for f in files:
        try:
            tree = ast.parse(f.read_text(errors="ignore"))
        except Exception:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                src = ast.get_source_segment(f.read_text(errors="ignore"), node)
                if src:
                    fn_lens.append(
                        len(tok.encode(src, add_special_tokens=False)))
    fn = np.array(fn_lens)

    print("gold edit middles across 160 episodes...", flush=True)
    eps = {}
    for f in sorted((ROOT / "data" / "episodes").glob("*.jsonl")):
        for e in load_episodes(f):
            eps[(e.repo, e.pr_number)] = e
    hunk_lens = []
    for a in sorted((ROOT / "runs" / "overnight" / "audit").glob("*.json")):
        rec = json.loads(a.read_text())
        if rec.get("g1v_status") != "pass":
            continue
        ep = eps.get((rec["repo"], rec["pr"]))
        if not ep:
            continue
        split = hunk_split(ep)
        if split is None:
            continue
        _, _, gold, _ = split
        hunk_lens.append(len(tok.encode(gold, add_special_tokens=False)))
    hu = np.array(hunk_lens)

    def stats(x, name):
        return {f"{name}_n": int(len(x)),
                f"{name}_mean": round(float(x.mean()), 1),
                f"{name}_median": float(np.median(x)),
                f"{name}_p75": float(np.percentile(x, 75)),
                f"{name}_p90": float(np.percentile(x, 90)),
                f"{name}_p95": float(np.percentile(x, 95))}

    res = {**stats(fn, "function"), **stats(hu, "gold_hunk")}
    for W in (48, 128):
        res[f"windows_{W}_median_edit"] = float(np.median(hu) / W)
        res[f"pct_edits_fit_1w_{W}"] = round(float((hu <= W).mean()), 3)
        res[f"pct_edits_fit_2w_{W}"] = round(float((hu <= 2 * W).mean()), 3)
        res[f"pct_edits_fit_3w_{W}"] = round(float((hu <= 3 * W).mean()), 3)
    res["pct_functions_fit_1w_48"] = round(float((fn <= 48).mean()), 3)
    res["pct_functions_fit_1w_128"] = round(float((fn <= 128).mean()), 3)
    OUT.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
