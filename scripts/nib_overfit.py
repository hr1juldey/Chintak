"""Overfit-10 falsifier (failure-class N1/N4 gate) — force-memorize 10 dev
episodes with the REAL frozen codec codes and REAL task latents.

PASS = masked CE < 0.10 within --steps AND teacher-forced argmax codes equal
gold codes on >= 9/10 episodes. If it cannot memorize, the wiring (dataset,
masking, codebook alignment) is broken — never proceed to SFT.

Note: plain CE (NO label smoothing here — smoothing puts a floor on CE and
would fake a FAIL; the SFT trainer applies smoothing).
Usage: uv run python scripts/nib_overfit.py [--steps 2000]
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.nib import Nib, shift_right  # noqa: E402
from src.nib_data import NibDataset, build_task_cache  # noqa: E402
from src.tracking import mlflow_run  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(ROOT / "runs" / "nib" / "overfit10.pt"))
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True  # nib: no EMA codebook; safe
    torch.manual_seed(0)
    random.seed(0)

    cache = ROOT / "runs" / "nib" / "task_cache_dev10.pt"
    ds = NibDataset(
        episodes_glob=ROOT / "data" / "episodes" / "*.jsonl",
        codec_ckpt=ROOT / "models" / "codec_v1.pt",
        device=args.device, max_episodes=10)
    if cache.exists():
        pool = torch.load(cache).float()
    else:
        print("building task cache (frozen writer, one pass)...", flush=True)
        pool = build_task_cache(ds, cache, writer_device=args.device)
    ds.task_pool = pool

    items = [ds[i] for i in range(len(ds))]
    model = Nib().to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    with mlflow_run("nib-overfit10", experiment="g1c-nib",
                    gate="overfit10") as mrun:
        import mlflow
        mlflow.log_params({"steps": args.steps, "bs": args.bs,
                           "lr": args.lr, "episodes": len(ds),
                           "label_smoothing": 0.0, "tf32": True})
        t0 = time.time()
        ce = None
        for step in range(1, args.steps + 1):
            batch = random.sample(items, min(args.bs, len(items)))
            ctx = torch.stack([b[0] for b in batch]).to(args.device)
            tgt = torch.stack([b[1] for b in batch]).to(args.device)
            task = torch.stack([b[2] for b in batch]).to(args.device)
            mask = torch.stack([b[3] for b in batch]).to(args.device)
            logits = model(ctx, task, shift_right(tgt))  # F17: AR shift
            sel = mask.bool()
            ce = F.cross_entropy(logits[sel].float(), tgt[sel])
            opt.zero_grad(set_to_none=True)
            ce.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if not torch.isfinite(ce):
                print(f"OVERFIT10 FAIL: non-finite loss at step {step}")
                sys.exit(1)
            if step % 100 == 0 or step == args.steps:
                with torch.no_grad():
                    pred = logits.argmax(dim=-1)
                    exact = ((pred == tgt) | ~mask).all(dim=-1).float().mean()
                rec = {"step": step, "ce": round(float(ce), 4),
                       "batch_argmax_exact": round(float(exact), 3),
                       "elapsed_s": round(time.time() - t0)}
                print(rec, flush=True)
                mlflow.log_metrics({"ce": rec["ce"],
                                    "batch_argmax_exact": rec["batch_argmax_exact"]},
                                   step=step)
        # final per-episode memorization check
        with torch.no_grad():
            n_exact = 0
            for ctx, tgt, task, mask, meta in items:
                # F17 rule: the falsifier must measure FREE decode (no gold
                # in the input) — teacher-forced argmax proved only copying.
                pred = model.generate(ctx.unsqueeze(0).to(args.device),
                                      task.unsqueeze(0).to(args.device))[0].cpu()
                ok = bool(((pred == tgt) | ~mask).all())
                n_exact += ok
                if not ok:
                    print(f"  not memorized: {meta['repo']}#{meta['pr']}")
        ce_f = float(ce)
        passed = ce_f < 0.10 and n_exact >= 9
        mlflow.log_metrics({"final_ce": ce_f, "episodes_exact": n_exact,
                            "verdict": float(passed)})
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), args.out)
        print(f"OVERFIT10 {'PASS' if passed else 'FAIL'} "
              f"ce={ce_f:.4f} exact={n_exact}/10", flush=True)
        print("mlflow run:", mrun.info.run_id, flush=True)
        mlflow.end_run(status="FINISHED" if passed else "FAILED")
        sys.exit(0 if passed else 2)


if __name__ == "__main__":
    main()
