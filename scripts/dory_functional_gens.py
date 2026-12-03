"""Dory (4B, thinking off) on the judgeable arena set — two protocols.

cond "A"    : the canvas-holdout FRAGMENT protocol the NCM head is trained
              on (480-char canvas; judge may `--normalize` shape).
cond "full" : the WHOLE base file + issue -> the whole corrected file.
              The protocol a language model is actually good at; this is the
              fair reference for "functional copy must be possible".

Judgeable set = episodes whose GOLD passes under the functional judge
(results/functional_gold_control.json, f2p_pass true). Dory was never
trained on these, so all of them are held out for Dory.

Dory is a reasoning model: thinking ON, the first tokens are a visible trace
and the answer never arrives (05:05 run scored 0/160 on that alone).
"""
import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DORY = Path.home() / ".cache/huggingface/hub/models--nvidia--NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16/snapshots/ee517dd388a9b348890ae1e00dacc5eb4d0c750d"

PROMPT_FRAG = (
    "You are fixing a GitHub issue in a repository.\n\n"
    "Issue:\n{issue}\n\n"
    "File: {path}\n\n"
    "Code before the edit (last {pb} characters):\n{before}\n\n"
    "Code after the edit (first {sa} characters):\n{after}\n\n"
    "Write ONLY the code that replaces the marked region between the two "
    "snippets, at the same indentation. No explanation."
)
PROMPT_FULL = (
    "You are fixing a GitHub issue in the repository '{repo}'.\n\n"
    "Issue:\n{issue}\n\n"
    "File: {path}\n\n"
    "Current content of the file:\n```python\n{file}\n```\n\n"
    "Return the COMPLETE corrected content of this file and nothing else "
    "(no explanation, no diff markers). Keep every unrelated line unchanged."
)


def strip_fences(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1] if "\n" in s else ""
        if "```" in s:
            s = s.rsplit("```", 1)[0]
    return s.strip("\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judgeable", default="results/functional_gold_control.json")
    ap.add_argument("--out", default="results/dory_functional_gens.jsonl")
    ap.add_argument("--model", default=str(DORY))
    ap.add_argument("--max-new-full", type=int, default=2000)
    ap.add_argument("--max-new-frag", type=int, default=256)
    ap.add_argument("--max-file-chars", type=int, default=24000)
    ap.add_argument("--conds", default="A,full")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from scripts.bench_one import find_episode
    from scripts.bench_base import hunk_split, _base_file_text

    cal = json.loads((ROOT / args.judgeable).read_text())
    keys = sorted({(r["repo"], r["pr"]) for r in cal["results"] if r.get("f2p_pass")})
    if args.limit:
        keys = keys[:args.limit]
    conds = args.conds.split(",")
    print(f"judgeable arena episodes: {len(keys)}; conds {conds}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    lm = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="cuda")
    lm.eval()
    print(f"Dory loaded: {sum(p.numel() for p in lm.parameters())/1e9:.2f}B params", flush=True)

    out_path = ROOT / args.out
    done = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                done.add((d["repo"], d["pr"], d["cond"]))
    pre = re.compile(r"^(we need|the user|let'?s|i need|okay|first,|to )", re.I)
    leak = 0
    n_gen = 0
    with out_path.open("a") as fh:
        for n, (repo, pr) in enumerate(keys):
            ep = find_episode(repo, pr)
            split = hunk_split(ep)
            if split is None:
                continue
            path, prefix, gold, suffix = split
            base = _base_file_text(ep, path) or ""
            issue = ep.task_text[:1500]
            prompts = {}
            if "A" in conds:
                prompts["A"] = (PROMPT_FRAG.format(issue=issue, path=path,
                                                    before=prefix[-384:], after=suffix[:96]),
                                args.max_new_frag)
            if "full" in conds:
                if len(base) > args.max_file_chars or not base.strip():
                    json.dump({"repo": repo, "pr": pr, "cond": "full",
                               "skipped": "file_too_long", "base_chars": len(base)}, fh)
                    fh.write("\n")
                    fh.flush()
                else:
                    prompts["full"] = (PROMPT_FULL.format(repo=repo, issue=issue,
                                                          path=path, file=base),
                                       args.max_new_full)
            for cond, (prompt, max_new) in prompts.items():
                if (repo, pr, cond) in done:
                    continue
                msgs = [{"role": "user", "content": prompt}]
                try:
                    text = tok.apply_chat_template(msgs, tokenize=False,
                                                   add_generation_prompt=True,
                                                   enable_thinking=False)
                except Exception:
                    text = tok.apply_chat_template(msgs, tokenize=False,
                                                   add_generation_prompt=True)
                x = tok(text, return_tensors="pt").to("cuda")
                t0 = time.time()
                with torch.no_grad():
                    o = lm.generate(**x, max_new_tokens=max_new, do_sample=False,
                                    pad_token_id=tok.eos_token_id)
                new = o[0, x["input_ids"].shape[1]:]
                gen = tok.decode(new, skip_special_tokens=True)
                text_out = strip_fences(gen)
                leak += int(bool(pre.match(gen.strip())))
                n_gen += 1
                json.dump({"repo": repo, "pr": pr, "cond": cond, "text": text_out,
                           "gen_tokens": int(new.shape[0]),
                           "hit_cap": int(new.shape[0]) >= max_new,
                           "secs": round(time.time() - t0, 1),
                           "base_chars": len(base), "gold_chars": len(gold)}, fh)
                fh.write("\n")
                fh.flush()
            if (n + 1) % 10 == 0:
                print(f"  {n + 1}/{len(keys)}  reasoning-leak {leak}/{n_gen}", flush=True)
    print(f"DORY_FUNCTIONAL_GENS_DONE episodes={len(keys)} gens={n_gen} leak={leak}", flush=True)


if __name__ == "__main__":
    main()
