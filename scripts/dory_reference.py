"""Reference-model test of the first-code objective (Ruling 0a, 2026-12-03).

Question (user): is the ~9% first-code number a weak head, or a target no
model can hit from these inputs? A 4B code LM (Dory, on disk) gets the
SAME episodes and is scored with the SAME metric: its generated fix text
is encoded through the same codec (first 48-token window) and the first
code is compared to the gold first code. Text-level first-line match is
reported alongside, plus the majority-code floor.

Two canvases: A = exactly what the head sees (prefix[-384:] + suffix[:96]);
B = generous (prefix[-1500:] + suffix[:300]) to separate "inputs too
small" from "task unpredictable".

Usage:
  uv run python scripts/dory_reference.py --n 160 \
      [--out results/dory_reference.json] [--model PATH]
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reference" / "ncm"))

DORY = Path.home() / ".cache/huggingface/hub/models--nvidia--NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16/snapshots/ee517dd388a9b348890ae1e00dacc5eb4d0c750d"

PROMPT = (
    "You are fixing a GitHub issue in a repository.\n\n"
    "Issue:\n{issue}\n\n"
    "File `{path}` (the marker shows where the edit goes):\n\n"
    "```\n{before}\n<<< EDIT HERE >>>\n{after}\n```\n\n"
    "Write ONLY the text that replaces <<< EDIT HERE >>> (the fix), "
    "starting immediately. No explanation, no markdown fences.\n"
)


def norm_line(s: str) -> str:
    s = s.strip().rstrip(";")
    return re.sub(r"\s+", " ", s)


def first_line(s: str) -> str:
    for line in s.splitlines():
        if line.strip():
            return line
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--model", default=str(DORY))
    ap.add_argument("--max-new", type=int, default=96)
    ap.add_argument("--out", default="results/dory_reference.json")
    ap.add_argument("--save-gens", default="results/dory_gens.jsonl",
                    help="full generations, one JSON line per (episode, cond) "
                         "— the input to the functional judge (arena tests)")
    args = ap.parse_args()

    import torch
    from src.nib_data import NibDataset, _encode
    from scripts.bench_base import hunk_split

    ds = NibDataset("data/episodes/*.jsonl", ROOT / "models" / "codec_v1.pt",
                    device="cpu", extra_mined="data/nib_sft/episodes.jsonl",
                    allow_empty_canvas=True)
    idx = list(range(len(ds)))
    random.Random(42).shuffle(idx)                      # sweep's selection
    n_val = max(2, int(len(ds) * 0.1))
    val_idx = sorted(idx[:n_val])[:args.n]

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    lm = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="cuda")
    lm.eval()
    print(f"Dory loaded: {sum(p.numel() for p in lm.parameters())/1e9:.2f}B "
          f"params, {torch.cuda.memory_allocated()/2**30:.2f} GiB", flush=True)

    gold_codes, gold_lines, gens = [], [], {"A": [], "B": []}
    for n, i in enumerate(val_idx):
        prefix, gold, suffix = ds.splits[i]
        ep = ds.eps[ds.keys[i]]
        path = (hunk_split(ep) or (None,))[0] or ""
        issue = ep.task_text[:1500]
        gold_codes.append(int(_encode(ds.model, ds.tok, gold, 1)[0]))
        gold_lines.append(first_line(gold))
        for cond, (pb, sa) in {"A": (384, 96), "B": (1500, 300)}.items():
            prompt = PROMPT.format(issue=issue, path=path,
                                   before=prefix[-pb:], after=suffix[:sa])
            msgs = [{"role": "user", "content": prompt}]
            # Dory is a reasoning model: with thinking on, the first 64
            # tokens are a visible trace ("We need answer to user
            # request...") and the answer never arrives — the 05:05 run
            # scored 0/160 on that harness bug alone. Turn thinking off.
            try:
                text = tok.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True,
                    enable_thinking=False)
            except (TypeError, Exception) as e:  # template without the flag
                print(f"WARN enable_thinking unsupported ({e!r}); "
                      "reasoning trace will leak", flush=True)
                text = tok.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True)
            x = tok(text, return_tensors="pt").to("cuda")
            t0 = time.time()
            with torch.no_grad():
                out = lm.generate(**x, max_new_tokens=args.max_new,
                                  do_sample=False, pad_token_id=tok.eos_token_id)
            gen = tok.decode(out[0, x["input_ids"].shape[1]:],
                             skip_special_tokens=True)
            gens[cond].append((gen, time.time() - t0))
        if (n + 1) % 20 == 0:
            print(f"  {n + 1}/{len(val_idx)}", flush=True)

    # harness self-check: a reasoning-preamble leak means the metric is
    # measuring the trace, not the answer. Never report a silent zero.
    pre = re.compile(r"^(we need|the user|let'?s|i need|okay|first,|to )",
                     re.I)
    leak = {c: sum(1 for g, _ in v if pre.match(g.strip())) / len(v)
            for c, v in gens.items()}
    if max(leak.values()) > 0.20:
        print(f"WARNING reasoning preamble leaks into {leak} of generations "
              f"— scores below are NOT valid", flush=True)

    def strip_fences(s: str) -> str:
        """'```python\\nCODE\\n```' -> CODE. No closing fence -> keep the rest.
        Not a fence -> unchanged. The judge splices raw code only."""
        s = s.strip()
        if s.startswith("```"):
            body = s.split("\n", 1)[1] if "\n" in s else ""
            if "```" in body:
                body = body.split("```", 1)[0]
            s = body
        return s.strip("\n")

    with open(ROOT / args.save_gens, "w") as f:
        for n, i in enumerate(val_idx):
            repo, pr = ds.keys[i]
            for cond in ("A", "B"):
                raw = gens[cond][n][0]
                f.write(json.dumps({"repo": repo, "pr": pr, "cond": cond,
                                    "text": strip_fences(raw), "raw": raw,
                                    "gold_first_line": gold_lines[n]}) + "\n")
    print(f"generations saved: {ROOT / args.save_gens}", flush=True)

    def score(texts):
        codes = [int(_encode(ds.model, ds.tok, t, 1)[0]) if t.strip() else -1
                 for t in texts]
        exact = sum(c == g for c, g in zip(codes, gold_codes)) / len(codes)
        lines = [first_line(t) for t in texts]
        line_exact = sum(norm_line(a) == norm_line(b)
                         for a, b in zip(lines, gold_lines)) / len(lines)
        loose = sum(1 for a, b in zip(lines, gold_lines)
                    if norm_line(b) and (norm_line(b) in norm_line(a)
                                         or norm_line(a) in norm_line(b))
                    ) / len(lines)
        return {"first_code_exact": round(exact, 4),
                "first_line_exact": round(line_exact, 4),
                "first_line_loose": round(loose, 4),
                "empty_gens": sum(1 for t in texts if not t.strip())}

    majority = Counter(gold_codes).most_common(1)[0]
    res = {
        "n": len(val_idx), "model": "Dory1.0-4B-BF16 (greedy, 64 new tokens)",
        "head_pl006_same_episodes": {"first_code_greedy": 0.0875,
                                     "first_code_any16_T0.8": 0.256},
        "majority_code_floor": round(majority[1] / len(gold_codes), 4),
        "cond_A_same_canvas_480": score([g for g, _ in gens["A"]]),
        "cond_B_generous_canvas": score([g for g, _ in gens["B"]]),
        "mean_gen_s": round(sum(t for _, t in gens["A"]) / len(gens["A"]), 2),
        "reasoning_preamble_leak": {c: round(v, 3) for c, v in leak.items()},
        "valid": max(leak.values()) <= 0.20,
        "examples": [{"path": "", "gold": gl[:80], "A": ga[:80], "B": gb[:80]}
                     for gl, (ga, _), (gb, _) in list(zip(gold_lines,
                                                          gens["A"],
                                                          gens["B"]))[:6]],
    }
    out = ROOT / args.out
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "examples"},
                     indent=2))
    print("DORY_REFERENCE_DONE", flush=True)


if __name__ == "__main__":
    main()
