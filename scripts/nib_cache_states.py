#!/usr/bin/env python
"""Stage `cache`: frozen trunk states for every training turn (GPU, after Dory).

Per turn: run the trunk ONCE over the rendered context (last 24k tokens), keep the final-layer
post-norm states of the last K positions -> runs/nib_night/states/<turn_id>.pt
  {"states": fp16 [K, d], "ids": int64 [K], "mean": fp16 [d], "last_logits": fp16 [V]}
Written atomically (tmp + rename); existing files are skipped (resume after a power cut).

  /home/riju279/.local/bin/uv run python scripts/nib_cache_states.py
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.tracking import study_run                            # noqa: E402

R = ROOT / "runs" / "nib_night"
K = 1024
MAX_CTX_TOKENS = 24_000
MIN_FREE_GB = 20


def trunk_dir() -> str:
    base = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-1.5B/snapshots"
    return str(next(p for p in base.iterdir() if p.is_dir()))


def main() -> int:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    (R / "states").mkdir(parents=True, exist_ok=True)
    exam = {(json.loads(l)["repo"], json.loads(l)["pr"]) for l in open(R / "exam_episodes.jsonl") if l.strip()}
    turns = [json.loads(l) for l in open(R / "turns.jsonl") if l.strip()]
    turns = [t for t in turns if (t["repo"], t["pr"]) not in exam]
    free_gb = shutil.disk_usage(ROOT).free / 1e9
    if free_gb < MIN_FREE_GB:
        (R / "receipts" / "cache.json").write_text(json.dumps({"status": "blocked", "reason": "disk", "free_gb": free_gb}))
        print(f"blocked: only {free_gb:.0f} GB free", flush=True)
        return 2
    d = trunk_dir()
    tok = AutoTokenizer.from_pretrained(d)
    model = AutoModelForCausalLM.from_pretrained(d, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    table = model.get_input_embeddings().weight.detach().float()      # [V, d]
    t0 = time.time()
    done = skipped = oom = skipped_oom = 0
    norms, toks = [], []
    for i, t in enumerate(turns):
        out = R / "states" / f"{t['turn_id']}.pt"
        if out.exists():
            skipped += 1
            continue
        ids = tok(t["context"], add_special_tokens=False, return_tensors="pt").input_ids[0]
        if ids.shape[0] > MAX_CTX_TOKENS:
            ids = ids[-MAX_CTX_TOKENS:]
        n = ids.shape[0]
        h, n_ctx = None, n
        for keep in (MAX_CTX_TOKENS, 8192, 4096):          # OOM fallback: shorter context, then skip
            try:
                sub = ids[-keep:] if ids.shape[0] > keep else ids
                with torch.no_grad():
                    # base transformer only (post-norm last hidden state); the CausalLM forward would
                    # also materialise [T, 151936] logits (4.6 GB at 15k tokens) which we do not need
                    res = model.model(input_ids=sub[None].cuda(), use_cache=False)
                h = res.last_hidden_state[0]
                n_ctx = int(sub.shape[0])
                break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                oom += 1
        if h is None:
            skipped_oom += 1
            print(f"OOM even at 4096 tokens: skipping {t['turn_id']}", flush=True)
            continue
        hs = h
        last_logits = (hs[-1].float() @ table.T).half().cpu()
        norms.append(float(hs[-1].float().norm()))
        toks.append(n_ctx)
        payload = {"states": h[-min(K, n_ctx):].half().cpu(), "ids": ids[-min(K, n_ctx):].cpu(), "mean": hs.float().mean(0).half().cpu(),
                   "last_logits": last_logits, "n_ctx": n_ctx}
        tmp = out.with_suffix(".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, out)
        done += 1
        if done % 200 == 0:
            print(f"{done} cached (+{skipped} skipped) of {len(turns)}  {time.time() - t0:.0f}s", flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    import statistics
    rec = {"status": "done", "turns": len(turns), "cached_now": done, "cached_before": skipped, "K": K,
           "max_ctx_tokens": MAX_CTX_TOKENS, "tokens_mean": round(statistics.mean(toks), 1) if toks else None,
           "tokens_max": max(toks) if toks else None, "norm_mean": round(statistics.mean(norms), 2) if norms else None,
           "norm_p99": round(sorted(norms)[int(0.99 * (len(norms) - 1))], 2) if norms else None,
           "secs": round(time.time() - t0, 1)}
    (R / "receipts" / "cache.json").write_text(json.dumps(rec))
    with study_run("cache", "cache.states", stage="cache") as run:
        import mlflow
        mlflow.log_params({"K": K, "max_ctx_tokens": MAX_CTX_TOKENS, "layer": "last post-norm", "dtype": "fp16"})
        mlflow.log_metrics({k: v for k, v in rec.items() if isinstance(v, (int, float))})
        mlflow.log_dict(rec, "receipt.json")
    print(json.dumps(rec), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
