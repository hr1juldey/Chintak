"""Task-unit measurement part 2 (user directive: 'most edits are partial
functions; the system must edit less than its window budget; measure, then
decide together').

Measures across ALL non-test hunks of the 160 verified episodes:
  1. edit-atom size distribution (tokens of new_lines) with a fine-grained
     small-end breakdown (<=8 .. <=128)
  2. lines per hunk and tokens per line (edits are line-aligned)
  3. boundary-straddle probability at W=48 vs W=128: for each edit of s
     tokens placed at a uniformly random offset, P(it crosses a window
     boundary) = (s-1)/W for s<=W, 1 for s>W. Empirical mean over all hunks.
No config changes, no launches — measurement only.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.episodes import load_episodes  # noqa: E402
from src.miner import TEST_RE  # noqa: E402
from transformers import GPT2TokenizerFast  # noqa: E402

OUT = ROOT / "results" / "task_unit_measurement2.json"


def main():
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    eps = {}
    for f in sorted((ROOT / "data" / "episodes").glob("*.jsonl")):
        for e in load_episodes(f):
            eps[(e.repo, e.pr_number)] = e
    pass_eps = []
    for a in sorted((ROOT / "runs" / "overnight" / "audit").glob("*.json")):
        rec = json.loads(a.read_text())
        if rec.get("g1v_status") == "pass":
            ep = eps.get((rec["repo"], rec["pr"]))
            if ep:
                pass_eps.append(ep)

    toks, lines = [], []
    for ep in pass_eps:
        for h in ep.hunks:
            if TEST_RE.search(h.path):
                continue
            text = "\n".join(h.new_lines)
            toks.append(len(tok.encode(text, add_special_tokens=False)))
            lines.append(len(h.new_lines))
    t = np.array(toks, dtype=float)
    ln = np.array(lines, dtype=float)

    res = {"hunks_n": int(len(t)),
           "edit_tokens_median": float(np.median(t)),
           "edit_tokens_mean": round(float(t.mean()), 1),
           "edit_tokens_p25": float(np.percentile(t, 25)),
           "edit_tokens_p75": float(np.percentile(t, 75)),
           "edit_tokens_p90": float(np.percentile(t, 90)),
           "lines_per_hunk_median": float(np.median(ln)),
           "tokens_per_line_median": float(np.median(t / np.maximum(ln, 1)))}

    for s in (8, 16, 24, 32, 48, 64, 96, 128, 192):
        res[f"pct_edits_le_{s}"] = round(float((t <= s).mean()), 3)

    # boundary straddle: edit of s tokens at uniform random offset in a
    # stream with boundaries every W tokens. s<=W: P = (s-1)/W; s>W: 1.
    for W in (48, 128):
        p = np.where(t <= W, (np.maximum(t - 1, 0)) / W, 1.0)
        res[f"straddle_rate_W{W}"] = round(float(p.mean()), 3)
        # among edits that FIT in one window, straddle rate:
        fit = t <= W
        if fit.any():
            res[f"straddle_rate_fitonly_W{W}"] = round(
                float(p[fit].mean()), 3)

    OUT.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
