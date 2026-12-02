"""G1c — nib SFT trainer (mirrors g1b laws: full-state resume, stagnation
detector, safe-stop checkpoints, MLflow live for real runs only, per-leg
results archive).

Laws:
- loss ONLY on real target code positions (keep-mask doctrine)
- label smoothing 0.1 (real SFT; overfit falsifier uses plain CE)
- curriculum 'copy' (default, first --curriculum-steps: task latents zeroed —
  penmanship before choice; LLaDA AR-init analogue)
- eval every --eval-every: val CE + teacher-forced decode-window-exact +
  top-5 code accuracy on a held-out split (leak-guarded)
- checkpoints state.pt every eval (safe-stop); best.pt on best decode-exact
- stagnation: val CE improvement < 2e-3 for 3 evals -> flag
- real run (default out-dir runs/nib/) -> MLflow experiment g1c-nib, live

Usage:
  uv run python scripts/g1c_nib_train.py --episodes 'data/episodes/*.jsonl' \
      --updates 3000 --out-dir runs/nib_probe
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.train_augment import corrupt_input, position_weights, self_condition_input

DEFAULT_OUT = ROOT / "runs" / "nib"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", required=True,
                    help="glob of episode jsonl files (train+val source)")
    ap.add_argument("--updates", type=int, default=25000)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-floor", type=float, default=3e-5)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--eval-every", type=int, default=2500)
    ap.add_argument("--log-every", type=int, default=100,
                    help="metrics cadence in steps (fine-grain law: first "
                         "visible point within ~10 min)")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--mined", default=None,
                    help="mined corpus jsonl (training food only, D9 law)")
    ap.add_argument("--curriculum", choices=["copy", "off"], default="copy")
    ap.add_argument("--curriculum-steps", type=int, default=2000)
    ap.add_argument("--first-code-weight", type=float, default=1.0,
                    help="pl003: upweight the first K codes (cold-start "
                         "deficit lives at positions 0-2; measured "
                         "2026-12-01)")
    ap.add_argument("--first-code-k", type=int, default=8)
    ap.add_argument("--corrupt-rate", type=float, default=0.0,
                    help="pl003: NCM-style input corruption rate "
                         "(arXiv:2610.14162 F.3; flat-head adaptation: "
                         "uniform rate, PAD position 0 never corrupted; "
                         "sweep {0.1, 0.25, 0.5})")
    ap.add_argument("--self-cond", action="store_true",
                    help="pl004: scheduled sampling - replace a ramping "
                         "fraction of input codes with samples from the "
                         "model's own distribution (the rollout "
                         "condition; oracle verdict fix order #1)")
    ap.add_argument("--sc-ramp", type=int, default=2500,
                    help="steps over which self-cond eps ramps 0 -> sc-max")
    ap.add_argument("--sc-max", type=float, default=0.5,
                    help="plateau self-replacement rate after the ramp")
    ap.add_argument("--sc-temp", type=float, default=0.8,
                    help="pass-1 sampling temperature (deployment-matched)")
    ap.add_argument("--sc-topk", type=int, default=16,
                    help="pass-1 top-k restriction (deployment-matched)")
    ap.add_argument("--task-source", choices=["cache", "zeros"],
                    default="cache")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--resume", default=None)
    ap.add_argument("--init-from", default=None,
                    help="warm start: model WEIGHTS only (fresh optimizer, "
                         "step 1) - the pl003 fine-tune path; resume is for "
                         "continuing THIS run, init-from is for starting a "
                         "new one from a checkpoint")
    ap.add_argument("--mlflow", action="store_true",
                    help="log to MLflow even when --out-dir is not the "
                         "default (pl003 uses a fresh out-dir so pl001's "
                         "artifacts stay pristine)")
    ap.add_argument("--kill-gate-eval", type=int, default=0,
                    help="abort after eval N if the honest gates are not "
                         "met (0 = off). Pre-registered pl003 gate: eval 3")
    ap.add_argument("--kill-gate-content", type=float, default=0.36,
                    help="min content val_top1 (forgetting guard; warm-"
                         "start baseline ~37.4 honest)")
    ap.add_argument("--n-task-views", type=int, default=1,
                    help="pl005: number of independent projections of the "
                         "trunk latents (MoLT 2611.34923 Table 2 re-proj.; "
                         "1 = the original head, bit-identical)")
    ap.add_argument("--allow-empty-canvas", action="store_true",
                    help="Ruling 0: train even if the code canvas is missing "
                         "for >10%% of episodes (the trainer refuses by "
                         "default; the dataset prints the fraction)")
    ap.add_argument("--kill-gate-first", type=float, default=0.10,
                    help="min first_code_top1 - the skill this run exists "
                         "to teach; baseline 10 percent")
    ap.add_argument("--tag", default="leg1")
    args = ap.parse_args()

    outdir = Path(args.out_dir).resolve()   # normalize: relative CLI paths
    outdir.mkdir(parents=True, exist_ok=True)   # must equal DEFAULT_OUT for MLflow
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(0)
    random.seed(0)

    from src.nib import Nib, load_weights, shift_right
    from src.nib_data import (NibDataset, build_task_cache, assert_disjoint,
                              attach_task_pool)

    ds = NibDataset(episodes_glob=args.episodes,
                    codec_ckpt=ROOT / "models" / "codec_v1.pt",
                    device=args.device,
                    extra_mined=args.mined,
                    allow_empty_canvas=args.allow_empty_canvas)
    # held-out val split (leak-guarded, seeded)
    idx = list(range(len(ds)))
    random.Random(42).shuffle(idx)
    n_val = max(2, int(len(ds) * args.val_frac))
    val_idx, train_idx = set(idx[:n_val]), idx[n_val:]
    assert_disjoint([ds.keys[i] for i in train_idx],
                    [ds.keys[i] for i in val_idx])

    if args.task_source == "cache":
        cache = DEFAULT_OUT / f"task_cache_{args.tag}.pt"
        pool = (torch.load(cache).float() if cache.exists()
                else build_task_cache(ds, cache, writer_device=args.device))
    else:
        pool = None            # zeros (ablation / CPU tests)
    attach_task_pool(ds, pool)   # F19: instructions MUST reach the model

    items = [ds[i] for i in train_idx]
    val_items = [ds[i] for i in sorted(val_idx)]
    print(json.dumps({"episodes": len(ds), "train": len(items),
                      "val": len(val_items)}), flush=True)

    model = Nib(n_task_views=args.n_task_views).to(args.device)
    step, best, t0 = 1, {"val_top1": -1.0, "step": 0}, time.time()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    if args.resume:
        st = torch.load(args.resume, map_location=args.device)
        load_weights(model, st["model"] if "model" in st else st)
        if "model" in st:
            opt.load_state_dict(st["opt"])
            step = st["step"] + 1
        print(f"RESUMED from {args.resume} at step {step}", flush=True)
    if args.init_from:
        wst = torch.load(args.init_from, map_location=args.device)
        res = load_weights(model, wst["model"] if "model" in wst else wst,
                           strict=args.n_task_views == 1)
        if args.n_task_views > 1:
            # the only new parameters are the extra views; everything
            # the checkpoint knows must land (verify-not-trust)
            extras = [k for k in res.missing_keys
                      if k.startswith("task_views_extra.")]
            assert not res.unexpected_keys, res.unexpected_keys
            assert len(extras) == 2 * (args.n_task_views - 1), res.missing_keys
            assert set(res.missing_keys) - set(extras) <= {"mask"}, res.missing_keys
        print(f"WARM START from {args.init_from} (weights only, "
              f"step 1, fresh optimizer, n_task_views={args.n_task_views}, "
              f"new params={len(res.missing_keys)})", flush=True)

    def lr_at(s):
        p = min(1.0, max(0.0, (s - 1) / max(1, args.updates)))
        return args.lr_floor + 0.5 * (args.lr - args.lr_floor) * (
            1 + torch.cos(torch.tensor(torch.pi * p, dtype=torch.float64))
        ).item()

    mrun = None
    if outdir == DEFAULT_OUT or args.mlflow:
        from src.tracking import mlflow_run
        import mlflow as _mlf
        mrun = mlflow_run(f"g1c-nib-{time.strftime('%m%d-%H%M')}",
                          experiment="g1c-nib", gate="train")
        _mlf.log_params({
            "episodes": len(ds), "train": len(items), "val": len(val_items),
            "updates": args.updates, "bs": args.bs, "accum": args.accum,
            "eff_batch": args.bs * args.accum, "lr": args.lr,
            "lr_floor": args.lr_floor, "label_smoothing": args.label_smoothing,
            "curriculum": args.curriculum, "task_source": args.task_source,
            "log_every": args.log_every, "probe_episodes": 4,
            "resume": args.resume or "none", "tag": args.tag,
            "mined": bool(args.mined),
            "init_from": args.init_from or "none",
            "first_code_weight": args.first_code_weight,
            "first_code_k": args.first_code_k,
            "corrupt_rate": args.corrupt_rate,
            "self_cond": bool(args.self_cond),
            "sc_ramp": args.sc_ramp, "sc_max": args.sc_max,
            "sc_temp": args.sc_temp, "sc_topk": args.sc_topk,
            "n_task_views": args.n_task_views,
            "kill_gate_eval": args.kill_gate_eval,
            "kill_gate_content": args.kill_gate_content,
            "kill_gate_first": args.kill_gate_first,
        })

    log_path = outdir / "train_log.jsonl"
    last_val_ce, stag = float("inf"), 0

    def evaluate():
        model.eval()
        ces, exacts, top5, top1s, firsts = [], [], [], [], []
        with torch.no_grad():
            for ctx, tgt, task, mask, meta in val_items:
                task_in = task if (args.curriculum == "off"
                                   or step > args.curriculum_steps
                                   or args.task_source == "zeros") \
                    else torch.zeros_like(task)
                logits = model(ctx.unsqueeze(0).to(args.device),
                               task_in.unsqueeze(0).to(args.device),
                               shift_right(tgt.unsqueeze(0)).to(args.device))
                sel = mask.unsqueeze(0).to(args.device)
                ce = F.cross_entropy(
                    logits[sel].float(), tgt.unsqueeze(0).to(args.device)[sel],
                    label_smoothing=args.label_smoothing)
                pred = logits.argmax(-1)[0].cpu()
                # first-code needle (2026-12-01): the ONE metric pl003
                # exists to move. Baseline 10 percent. Watch it climb.
                firsts.append(float(pred[0] == tgt[0]))
                top1s.append(float(((pred == tgt) & mask).float().sum()
                                    / mask.float().sum()))
                exacts.append(float(((pred == tgt) | ~mask).all()))
                t5 = logits.topk(5, -1).indices[0].cpu()   # (800, 5)
                top5.append(float(
                    (t5 == tgt.unsqueeze(-1)).any(-1)[mask].float().mean()))
                ces.append(float(ce))
        # F17 vaccine: live FREE-DECODE probe (no gold in input) on a small
        # val batch — the metric that would have exposed the copier in
        # minutes instead of 11.5 h. CUDA only: 800 re-forwards on CPU would
        # hang cheap test arms for hours.
        probe = -1.0
        probe_top1 = -1.0
        if args.device == "cuda" and val_items:
            try:
                pb = val_items[:4]
                pctx = torch.stack([x[0] for x in pb]).to(args.device)
                ptask = torch.stack([x[2] for x in pb]).to(args.device)
                ppred = model.generate(pctx, ptask)
                hits = 0
                accs = []
                for k, (_c, t, _tk, m, _mt) in enumerate(pb):
                    hits += int((ppred[k][: int(m.sum())] ==
                                 t[: int(m.sum())].to(args.device)).all())
                    accs.append(float((ppred[k][: int(m.sum())] ==
                                       t[: int(m.sum())].to(
                                           args.device)).float().mean()))
                probe = hits / len(pb)
                probe_top1 = sum(accs) / len(accs)
            except Exception:
                pass
        model.train()
        return {"val_ce": sum(ces) / len(ces),
                "decode_exact": sum(exacts) / len(exacts),
                "val_top1": sum(top1s) / len(top1s),
                "top5_acc": sum(top5) / len(top5),
                "first_code_top1": sum(firsts) / len(firsts),
                "free_decode_exact": probe,
                "free_decode_top1": probe_top1}

    while step <= args.updates:
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        opt.zero_grad(set_to_none=True)
        bexact = 0.0
        sc_eps = (min(args.sc_max,
                      args.sc_max * step / max(1, args.sc_ramp))
                  if args.self_cond else 0.0)
        for _ in range(args.accum):
            b = random.sample(items, min(args.bs, len(items)))
            ctx = torch.stack([x[0] for x in b]).to(args.device)
            tgt = torch.stack([x[1] for x in b]).to(args.device)
            task = torch.stack([x[2] for x in b]).to(args.device)
            mask = torch.stack([x[3] for x in b]).to(args.device)
            if (args.curriculum == "copy" and step <= args.curriculum_steps
                    and args.task_source != "zeros"):
                task = torch.zeros_like(task)      # phase A: penmanship
            t_in = shift_right(tgt)          # F17: AR shift
            if args.corrupt_rate > 0.0:
                t_in = corrupt_input(t_in, args.corrupt_rate,
                                     seed=step * 1009 + _)
            if sc_eps > 0.0:
                t_in = self_condition_input(model, ctx, task, t_in, sc_eps,
                                            args.sc_temp, args.sc_topk,
                                            seed=step * 2011 + _)
            logits = model(ctx, task, t_in)
            if args.first_code_weight != 1.0:
                # weighted CE on the MASKED subset only - computing
                # per-position CE over all 800 positions doubled the
                # step time (7.7 vs 3.7 s/step, caught 250 steps into
                # pl003 launch 2, 2026-12-02)
                wts = position_weights(tgt.shape[-1], args.first_code_k,
                                       args.first_code_weight).to(
                                           args.device)
                sel_w = wts.unsqueeze(0).expand_as(tgt)[mask]
                per = F.cross_entropy(
                    logits[mask].float(), tgt[mask],
                    label_smoothing=args.label_smoothing,
                    reduction="none")
                ce = (per * sel_w).sum() / sel_w.sum()
            else:
                ce = F.cross_entropy(logits[mask].float(), tgt[mask],
                                     label_smoothing=args.label_smoothing)
            (ce / args.accum).backward()
            bexact = float((((logits.argmax(-1) == tgt) & mask)
                            .float().sum() / mask.float().sum()).item())
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if not torch.isfinite(ce):
            print(f"ABORT: non-finite loss at step {step}", flush=True)
            sys.exit(1)

        if step % args.log_every == 0:
            rec = {"step": step, "ce": round(float(ce), 4),
                   "sc_eps": round(sc_eps, 3),
                   "lr": round(lr_at(step), 7),
                   "grad_norm": round(float(gn), 4),
                   "batch_argmax_exact": round(bexact, 4),
                   "curriculum_phase": "copy" if (args.curriculum == "copy"
                                                 and step <= args.curriculum_steps
                                                 and args.task_source != "zeros")
                                       else "task",
                   "elapsed_s": round(time.time() - t0)}
            print(json.dumps(rec), flush=True)
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            if mrun is not None:
                import mlflow as _mlf
                _mlf.log_metrics({"ce": rec["ce"], "lr": rec["lr"],
                                  "grad_norm": rec["grad_norm"],
                                  "batch_argmax_exact":
                                      rec["batch_argmax_exact"]},
                                 step=step)

        if step % args.eval_every == 0 or step == args.updates:
            m = evaluate()
            rec = {"step": step, **{k: round(v, 4) for k, v in m.items()}}
            print("EVAL " + json.dumps(rec), flush=True)
            with open(log_path, "a") as f:
                f.write(json.dumps({"eval": rec}) + "\n")
            if mrun is not None:
                import mlflow as _mlf
                _mlf.log_metrics({k: float(v) for k, v in m.items()},
                                 step=step)
            if m["val_top1"] > best["val_top1"]:      # F20: decode_exact is
                best = {"val_top1": m["val_top1"], "step": step}  # pinned ~0
                torch.save(model.state_dict(), outdir / "best.pt")
            torch.save({"model": model.state_dict(),
                        "opt": opt.state_dict(), "step": step,
                        "best": best, "elapsed_s": time.time() - t0,
                        "tag": args.tag},
                       outdir / "state.pt")
            if last_val_ce - m["val_ce"] < 2e-3:
                stag += 1
            else:
                stag = 0
            last_val_ce = m["val_ce"]
            # pre-registered kill gate (resume-safe: derived from step)
            n_evals = step // args.eval_every
            if args.kill_gate_eval and n_evals >= args.kill_gate_eval:
                ok_content = m["val_top1"] >= args.kill_gate_content
                ok_first = m["first_code_top1"] > args.kill_gate_first
                if not (ok_content and ok_first):
                    why = (f"content {m['val_top1']:.3f} vs "
                           f"{args.kill_gate_content} | first_code "
                           f"{m['first_code_top1']:.3f} vs "
                           f"{args.kill_gate_first}")
                    print(f"KILL GATE at eval {n_evals}: {why}",
                          flush=True)
                    with open(log_path, "a") as f:
                        f.write(json.dumps(
                            {"kill_gate": {"step": step,
                                           "eval": n_evals,
                                           "reason": why}}) + "\n")
                    torch.save(model.state_dict(),
                               outdir / "killed.pt")
                    if mrun is not None:
                        import mlflow as _mlf
                        _mlf.set_tag("verdict", "kill_gate")
                        _mlf.log_metrics(
                            {"kill_gate_eval_num": n_evals},
                            step=step)
                        _mlf.end_run("KILLED")   # BEFORE exit (MLflow law)
                    sys.exit(2)
            if stag >= 3:
                print("STAGNATION: val CE gain < 2e-3 for 3 evals",
                      flush=True)
                with open(log_path, "a") as f:
                    f.write(json.dumps({"stagnation": {"step": step}}) + "\n")
        step += 1

    torch.save(model.state_dict(), outdir / "final.pt")
    summary = {"updates_run": step - 1, "best": best, "seconds":
               round(time.time() - t0, 1), "final_eval": m,
               "train_episodes": len(items), "val_episodes": len(val_items),
               "task_source": args.task_source, "tag": args.tag}
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    if outdir == DEFAULT_OUT:
        (ROOT / "results" / f"g1c_nib_train_{args.tag}.json").write_text(
            json.dumps(summary, indent=2))
    if mrun is not None:
        import mlflow as _mlf
        _mlf.set_tag("verdict", "leg_complete")
        _mlf.log_metrics({"best_val_top1": best["val_top1"]})
        _mlf.log_artifact(str(outdir / "train_log.jsonl"))
        _mlf.log_artifact(str(outdir / "summary.json"))
        _mlf.end_run(status="FINISHED")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
