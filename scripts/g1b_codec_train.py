"""G1b full run — fresh 60M code codec on The Stack Python corpus (2B tokens).

Paper recipe (60.63M: embed_dim 384, heads 6, dec_layers 1), trained from
scratch, warmup+cosine LR, eval on held-out windows from OUR 9 repos every
10k updates, best checkpoint by window_exact. Early stop at window_exact
>= 0.97 on two consecutive evals (full gate is >= 0.95, verified at the end).

Usage: uv run python scripts/g1b_codec_train.py [--updates 150000] [--bs 64]
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reference" / "ncm"))

from models.vqvae import VQVAE  # noqa: E402
from scripts.codec_probe import build_model, eval_windows  # noqa: E402
from src.track import gate_run  # noqa: E402

WINDOWS = ROOT / "data" / "codecorpus" / "windows_final.npy"
OUTDIR = ROOT / "runs" / "codec"
VOCAB = 50304
CTX = 48
LR_PEAK = 1e-3
LR_FLOOR = 1e-4
WARMUP = 1000


@torch.no_grad()
def evaluate(model, ev, gold_parses, bs=64):
    model.eval()
    dev = next(model.parameters()).device
    exact = tok_c = tok_t = 0
    cond_parse_ok = cond_parse_n = 0
    n = len(ev)
    for i in range(0, n, bs):
        x = torch.tensor(ev[i: i + bs], dtype=torch.long, device=dev)
        idx = model.encode(x)
        pred = torch.argmax(model.decode(idx), dim=-1)
        eq = (pred == x).all(dim=-1)
        exact += int(eq.sum())
        tok_c += int((pred == x).sum())
        tok_t += x.numel()
        for j in range(x.shape[0]):
            if gold_parses[i + j]:
                cond_parse_n += 1
                try:
                    import ast
                    ast.parse(tok_detok(pred[j].tolist()))
                    cond_parse_ok += 1
                except Exception:
                    pass
    model.train()
    return {"window_exact": round(exact / n, 4),
            "token_exact": round(tok_c / tok_t, 4),
            "cond_ast_parse": round(cond_parse_ok / max(1, cond_parse_n), 4)}


# module-level detok cache
_tok_detok = None
def tok_detok(ids):
    global _tok_detok
    if _tok_detok is None:
        from transformers import GPT2TokenizerFast
        _tok_detok = GPT2TokenizerFast.from_pretrained("gpt2")
    return _tok_detok.decode(ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--updates", type=int, default=150_000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--eval-every", type=int, default=10_000)
    ap.add_argument("--resume", default=None,
                    help="path to runs/codec/state.pt — continue training")
    ap.add_argument("--out-dir", default=str(ROOT / "runs" / "codec"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--model", default="60m", choices=["60m", "144m", "tiny"])
    ap.add_argument("--accum", type=int, default=1,
                    help="gradient accumulation micro-batches per update "
                         "(paper XSum recipe: effective batch 4096; ours 64)")
    ap.add_argument("--eval-n", type=int, default=500)
    ap.add_argument("--ema-decay", type=float, default=0.99,
                    help="codebook EMA decay (per forward/micro-batch); "
                         "for --accum N use 1-(0.01/N) to emulate 0.99/step")
    ap.add_argument("--lr-peak", type=float, default=LR_PEAK)
    ap.add_argument("--lr-floor", type=float, default=LR_FLOOR)
    ap.add_argument("--eval-file", default=None,
                    help="npy of eval windows (tests); default = our-repo held-out")
    ap.add_argument("--train-file", default=None,
                    help="npy of train windows (tests); default = Stack corpus")
    args = ap.parse_args()
    assert args.accum >= 1, "--accum must be >= 1"

    outdir = Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    windows = np.load(Path(args.train_file) if args.train_file else WINDOWS,
                      mmap_mode="r")
    ev = np.load(args.eval_file) if args.eval_file else eval_windows(args.eval_n)
    tok = tok_detok
    import ast as _ast
    gold_parses = []
    for w in ev:
        try:
            _ast.parse(tok(w.tolist()))
            gold_parses.append(True)
        except Exception:
            gold_parses.append(False)
    print(f"train windows {len(windows):,} | eval {len(ev)} "
          f"({sum(gold_parses)} gold-parseable)", flush=True)

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = build_model(args.model, args.seed, ema_decay=args.ema_decay
                        ).to(args.device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    if args.model == "60m":
        assert 55 < n_params < 70, n_params
    opt = torch.optim.AdamW(model.parameters(), lr=LR_PEAK, betas=(0.9, 0.999),
                            weight_decay=0.01)

    def lr_at(step):
        if step < WARMUP:
            return args.lr_peak * step / WARMUP
        import math
        p = (step - WARMUP) / max(1, args.updates - WARMUP)
        return args.lr_floor + 0.5 * (args.lr_peak - args.lr_floor) * (
            1 + math.cos(math.pi * p))

    log_path = outdir / "train_log.jsonl"
    best = {"window_exact": -1.0, "step": 0}
    streak = 0
    stagnation_events = 0
    last_window_exact = -1.0
    t0 = time.time()
    step = 1
    if args.resume:
        state = torch.load(args.resume, map_location=args.device)
        if isinstance(state, dict) and "model" in state:
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["opt"])
            rng = np.random.default_rng(state["rng_state"])
            step = state["step"] + 1
            t0 = time.time() - float(state.get("elapsed_s", 0))
            best = state.get("best", best)
            print(f"RESUMED from step {state['step']}", flush=True)
        else:
            # weights-only checkpoint (e.g. leg-1 best.pt, saved before the
            # full-state patch): fresh optimizer/RNG/step, weights warm-start
            model.load_state_dict(state)
            print("RESUMED (weights-only, fresh optimizer)", flush=True)
    # live MLflow for REAL runs only (default out-dir); tests stay isolated
    mrun = None
    if outdir == (ROOT / "runs" / "codec"):
        from src.tracking import mlflow_run
        import mlflow as _mlf
        mrun = mlflow_run(f"g1b-train-{time.strftime('%m%d-%H%M')}",
                          experiment="g1b-codec", gate="train",
                          model=args.model, device=args.device)
        _mlf.log_params({
            "updates": args.updates, "bs": args.bs, "accum": args.accum,
            "eff_batch": args.bs * args.accum, "ema_decay": args.ema_decay,
            "lr_peak": args.lr_peak, "lr_floor": args.lr_floor,
            "eval_every": args.eval_every, "eval_n": args.eval_n,
            "model": args.model, "device": args.device,
            "resume": args.resume or "none (cold start)",
            "params_m": round(n_params, 1),
            "train_file": args.train_file or "default Stack corpus",
            "eval_file": args.eval_file or "our-repo held-out",
        })

    while step <= args.updates:
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        opt.zero_grad(set_to_none=True)
        ce = vq_loss = None
        for _ in range(args.accum):
            i = rng.integers(0, len(windows) - args.bs)
            x = torch.tensor(windows[i: i + args.bs], dtype=torch.long,
                             device=args.device)
            logits, vq_loss, _, _, _ = model(x)
            ce = F.cross_entropy(logits.view(-1, VOCAB), x.view(-1))
            ((ce + vq_loss) / args.accum).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        assert ce is not None and vq_loss is not None  # accum >= 1

        if step % 1000 == 0:
            rec = {"step": step, "ce": round(float(ce), 4),
                   "vq": round(float(vq_loss), 4),
                   "lr": round(lr_at(step), 6),
                   "elapsed_s": round(time.time() - t0)}
            print(json.dumps(rec), flush=True)
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            if mrun is not None:
                import mlflow as _mlf
                _mlf.log_metrics({"ce": rec["ce"], "vq": rec["vq"],
                                  "lr": rec["lr"]}, step=step)

        if step % args.eval_every == 0 or step == args.updates:
            m = evaluate(model, ev, gold_parses)
            rec = {"step": step, **m, "n_gold_parse": int(sum(gold_parses))}
            print("EVAL " + json.dumps(rec), flush=True)
            with open(log_path, "a") as f:
                f.write(json.dumps({"eval": rec}) + "\n")
            if mrun is not None:
                import mlflow as _mlf
                _mlf.log_metrics({k: float(v) for k, v in m.items()},
                                 step=step)
            # stagnation detector: <0.5pt gain 3 evals in a row (at non-floor LR)
            gain = m["window_exact"] - last_window_exact if last_window_exact >= 0 else 1.0
            if gain < 0.005:
                stagnation_events += 1
            else:
                stagnation_events = 0
            last_window_exact = m["window_exact"]
            if stagnation_events >= 3:
                print(f"STAGNATION: <0.5pt gain for 3 evals (lr={lr_at(step):.6f})", flush=True)
                with open(log_path, "a") as f:
                    f.write(json.dumps({"stagnation": {"step": step}}) + "\n")
            if m["window_exact"] > best["window_exact"]:
                best = {"window_exact": m["window_exact"], "step": step}
                torch.save(model.state_dict(), outdir / "best.pt")
            # full training state for resumability
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "step": step, "rng_state": int(rng.integers(0, 2**31)),
                        "best": best, "elapsed_s": time.time() - t0},
                       outdir / "state.pt")
            if m["window_exact"] >= 0.97:
                streak += 1
                if streak >= 2:
                    print("EARLY STOP: gate cleared twice", flush=True)
                    break
            else:
                streak = 0
        step += 1

    torch.save(model.state_dict(), outdir / "final.pt")
    summary = {"params_m": round(n_params, 1), "updates_run": step,
               "best": best, "seconds": round(time.time() - t0, 1),
               "final_eval": m, "gate": {"window_exact": 0.95},
               "verdict": "PASS" if m["window_exact"] >= 0.95 else "FAIL"}
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    if outdir == (ROOT / "runs" / "codec"):
        # real run only: results/ verdict + MLflow (test runs stay isolated)
        (ROOT / "results" / "g1b_codec_train.json").write_text(
            json.dumps(summary, indent=2))
        gate_run("g1b_codec_train", summary)
    if mrun is not None:
        import mlflow as _mlf
        _mlf.set_tag("verdict", summary["verdict"])
        _mlf.log_metrics({"best_window_exact": summary["best"]["window_exact"],
                          "seconds": summary["seconds"]})
        for art in ("train_log.jsonl", "summary.json", "best.pt"):
            p = outdir / art
            if p.exists() and art != "best.pt":
                _mlf.log_artifact(str(p))
        _mlf.end_run(status="FINISHED")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
