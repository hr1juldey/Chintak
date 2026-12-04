#!/usr/bin/env python
"""Stage `train_nib_s` (and `alarms` via --eval-only): train nib-S on cached frozen-trunk states.

Data: runs/nib_night/turns.jsonl (exam episodes excluded) + runs/nib_night/states/<turn_id>.pt.
Loss: mean CE per non-empty level, equal weight per level (NCM level-wise CE), on inputs with
NCM conditioning corruption (levels >= 2, r ~ U(0,1); level 1 clean). AdamW(0.9, 0.95), wd 0.1,
clip 1.0, cosine lr -> lr_floor, warmup. Checkpoint every eval (atomic); --resume restores it.

Memory law: batches are token-budgeted (--tokens 4096) and the 151,936-wide distance head runs in
gradient-checkpointed chunks, so peak logits memory is one chunk, not one batch.

  /home/riju279/.local/bin/uv run python scripts/nib_train.py --layers 4 --steps 2000 --out runs/nib_night/nib_s
  /home/riju279/.local/bin/uv run python scripts/nib_train.py --eval-only --out runs/nib_night/nib_s
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.tracking import study_run                            # noqa: E402
from src.nib_levels import action_to_levels                  # noqa: E402
from src.nib_action import encode_action, make_inputs, END_ID  # noqa: E402
from src.nib_model import Nib, NibConfig, tied_distance_logits  # noqa: E402

R = ROOT / "runs" / "nib_night"
CHUNK = 384                                   # 384 x 151936 x 4 B = 0.23 GB per tensor; backward keeps ~5
END_W = 0.2                                    # loss weight of END targets at levels >= 2 (see forward_loss)
TAU_MIN = -3.5                                 # log_scale floor (tau >= 0.030): no runaway sharpening


def trunk_dir() -> str:
    base = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-1.5B/snapshots"
    return str(next(p for p in base.iterdir() if p.is_dir()))


def load_table() -> torch.Tensor:
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(trunk_dir(), dtype=torch.bfloat16)
    t = m.get_input_embeddings().weight.detach().float().clone()
    del m
    return t


class Data:
    def __init__(self, tok):
        exam = {(json.loads(l)["repo"], json.loads(l)["pr"]) for l in open(R / "exam_episodes.jsonl") if l.strip()}
        self.rows = []
        n_missing = 0
        for l in open(R / "turns.jsonl"):
            if not l.strip():
                continue
            t = json.loads(l)
            if (t["repo"], t["pr"]) in exam:
                continue
            f = R / "states" / f"{t['turn_id']}.pt"
            if not f.exists():
                n_missing += 1
                continue
            tgt, lvl = encode_action(action_to_levels(t["call"]), tok)
            self.rows.append((t["turn_id"], tgt, lvl, f))
        self.val = [i for i, r in enumerate(self.rows) if int(hashlib.sha1(r[0].encode()).hexdigest(), 16) % 10 == 0 or r[0] == "smoke_3"]
        self.tr = [i for i in range(len(self.rows)) if i not in set(self.val)]
        self.n_missing = n_missing

    def n_tokens(self, i: int) -> int:
        return int(self.rows[i][1].shape[0])


def collate(data: Data, idx: list[int], tok_pad_end: int = END_ID):
    T = max(data.n_tokens(i) for i in idx)
    B = len(idx)
    tgt = torch.full((B, T), -100, dtype=torch.long)
    lvl = torch.zeros((B, T), dtype=torch.long)
    states, pad = [], []
    for b, i in enumerate(idx):
        _, t, l, f = data.rows[i]
        tgt[b, :len(t)] = t
        lvl[b, :len(l)] = l
        s = torch.load(f)["states"].float()
        states.append(s)
    S = max(s.shape[0] for s in states)
    st = torch.zeros((B, S, states[0].shape[1]))
    sp = torch.ones((B, S), dtype=torch.bool)
    for b, s in enumerate(states):
        st[b, :s.shape[0]] = s
        sp[b, :s.shape[0]] = False
    inp = make_inputs(tgt, lvl)
    inp = torch.where(tgt == -100, torch.full_like(inp, tok_pad_end), inp)
    return inp, tgt, lvl, st, sp


def forward_loss(nib: Nib, inp, tgt, lvl, st, sp, chunk: int = CHUNK, need_metrics: bool = False):
    """Returns (loss, metrics, extras) with the head in checkpointed chunks. Level-wise CE, equal weight.
    extras = {"pos", "lev", "top": per-kept-position top-1 bool, "T", "h0": [B,d_trunk] first-position states,
              "hz0": same with zeroed trunk states (eval only)}."""
    B, T = inp.shape
    h = nib.encode(inp, lvl, st, sp)                          # [B,T,d_trunk]
    flat_h = h.reshape(-1, h.shape[-1])
    flat_t = tgt.reshape(-1)
    flat_l = lvl.reshape(-1)
    keep = flat_t != -100
    pos = keep.nonzero().squeeze(-1)
    losses, tops, ents = [], [], []
    scale = torch.exp(nib.log_scale)

    def head(hc):
        return nib.head(hc)                      # uses the buffered squared table

    for s in range(0, pos.numel(), chunk):
        sel = pos[s:s + chunk]
        lg = checkpoint(head, flat_h[sel], use_reentrant=False)
        t = flat_t[sel]
        lse = torch.log_softmax(lg, -1)
        losses.append(-lse.gather(1, t[:, None]).squeeze(1))
        if need_metrics:
            tops.append((lg.argmax(-1) == t))
            ents.append(-(lse.exp() * lse).sum(-1))
    loss_vec = torch.cat(losses)
    lev = flat_l[pos]
    # END targets at levels >= 2 sit on boundary inputs that corruption replaces with random tokens
    # (r ~ U(0,1)), so they are high-entropy noise during training; at full weight they were ~60% of
    # the loss mass and dragged a position-independent bias back and forth (l1_exact 0.27 -> 0.00
    # within 200 steps, 2026-12-04). Level-1 END has a clean input and keeps full weight.
    w = torch.ones_like(loss_vec)
    w[(lev >= 2) & (flat_t[pos] == END_ID)] = END_W
    per_level = {}
    for k in (1, 2, 3, 4):
        m = lev == k
        if m.any():
            per_level[k] = (loss_vec[m] * w[m]).sum() / w[m].sum()
    loss = torch.stack(list(per_level.values())).mean()
    metrics, extras = {}, {"pos": pos, "lev": lev, "T": T, "top": None, "h0": h[:, 0], "hz0": None}
    if need_metrics:
        tv = torch.cat(tops)
        ev = torch.cat(ents)
        extras["top"] = tv
        for k in (1, 2, 3, 4):
            m = lev == k
            if m.any():
                metrics[f"top1_l{k}"] = float(tv[m].float().mean())
                metrics[f"ce_l{k}"] = float(loss_vec[m].detach().mean())
                metrics[f"ent_l{k}"] = float(ev[m].mean())
        metrics["ce"] = float(sum(per_level[k].detach() for k in per_level) / len(per_level))
        hz = nib.encode(inp, lvl, torch.zeros_like(st), sp)
        extras["hz0"] = hz[:, 0]
        # all-position zero-task measures (F19): does the nib read the trunk states anywhere?
        with torch.no_grad():
            top_z, kl = [], []
            for s in range(0, pos.numel(), chunk):
                sel = pos[s:s + chunk]
                lg_s = nib.head(flat_h[sel].detach())
                lg_z = nib.head(hz.reshape(-1, hz.shape[-1])[sel])
                top_z.append(lg_z.argmax(-1) == flat_t[sel])
                kl.append(torch.nn.functional.kl_div(torch.log_softmax(lg_z, -1), torch.log_softmax(lg_s, -1), log_target=True, reduction="none").sum(-1))
            tz = torch.cat(top_z)
            metrics["zero_top1_change"] = float((tv != tz).float().mean())
            metrics["zero_kl"] = float(torch.cat(kl).mean())
            metrics["zero_top1_l1_change"] = float((tv[lev == 1] != tz[lev == 1]).float().mean())
    return loss, metrics, extras


def evaluate(nib, data, device, max_n=400, rate=None):
    nib.eval()
    idx = data.val if len(data.val) <= max_n else random.sample(data.val, max_n)
    if not idx:                                   # no validation turns: report zeros, never divide by zero
        nib.train()
        return {"ce": 0.0, "l1_exact": 0.0, "zero_task_delta": 0.0}
    agg, l1_exact, zero_changed = {}, [], 0
    scale = torch.exp(nib.log_scale)
    with torch.no_grad():
        for s in range(0, len(idx), 16):
            batch = idx[s:s + 16]
            inp, tgt, lvl, st, sp = collate(data, batch)
            if rate is not None:
                inp = make_inputs(tgt, lvl, rate=rate)
                inp = torch.where(tgt == -100, torch.full_like(inp, END_ID), inp)
            inp, tgt, lvl, st, sp = inp.to(device), tgt.to(device), lvl.to(device), st.to(device), sp.to(device)
            _, m, ex = forward_loss(nib, inp, tgt, lvl, st, sp, need_metrics=True)
            for k, v in m.items():
                agg[k] = agg.get(k, 0.0) + v
            turn = ex["pos"] // ex["T"]
            for b in range(len(batch)):
                sel = (turn == b) & (ex["lev"] == 1)
                l1_exact.append(bool(ex["top"][sel].all()))
                if rate is None:
                    lg0 = nib.head(ex["h0"][b:b + 1])[0].argmax()
                    lgz = nib.head(ex["hz0"][b:b + 1])[0].argmax()
                    zero_changed += int(lg0 != lgz)
    out = {k: v / math.ceil(len(idx) / 16) for k, v in agg.items()}   # mean over batches
    out["l1_exact"] = sum(l1_exact) / max(1, len(l1_exact))
    if rate is None:
        out["zero_task_delta"] = zero_changed / max(1, len(l1_exact))
    nib.train()
    return out


def init_kl(nib, data, tok, device, max_n=200):
    """KL(trunk's own next-token distribution || nib) at the first action position, val turns."""
    nib.eval()
    idx = data.val if len(data.val) <= max_n else random.sample(data.val, max_n)
    tot, n = 0.0, 0
    with torch.no_grad():
        for s in range(0, len(idx), 16):
            batch = idx[s:s + 16]
            inp, tgt, lvl, st, sp = collate(data, batch)
            inp, lvl, st, sp = inp.to(device), lvl.to(device), st.to(device), sp.to(device)
            lg = nib.head(nib.encode(inp, lvl, st, sp)[:, 0])
            trunk = torch.stack([torch.load(data.rows[i][3])["last_logits"].float() for i in batch]).to(device)
            p = torch.log_softmax(trunk, -1)
            q = torch.log_softmax(lg, -1)
            tot += float((p.exp() * (p - q)).sum(-1).mean())
            n += 1
    nib.train()
    return tot / max(1, n)


def main() -> int:
    global R
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--tokens", type=int, default=3072)
    ap.add_argument("--pad", type=int, default=6144, help="max padded positions (B x T) per batch")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-floor", type=float, default=3e-5)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--out", default=str(R / "nib_s"))
    ap.add_argument("--resume", default=None)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--experiment", default="nib-night")
    ap.add_argument("--receipt", default=None, help="receipt json path (default runs/nib_night/receipts/<train_nib_s|alarms>.json)")
    ap.add_argument("--run-name", default=None, help="MLflow run name (default train.<nib>.seed<k>)")
    ap.add_argument("--data-dir", default=None, help="override runs/nib_night (smoke tests): turns.jsonl, exam_episodes.jsonl, states/")
    a = ap.parse_args()
    if a.data_dir:
        R = Path(a.data_dir)
    torch.manual_seed(a.seed); random.seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    device = a.device
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(trunk_dir())
    table = load_table()
    cfg = NibConfig(n_layers=a.layers)
    nib = Nib(cfg, table).to(device)
    n_params = sum(p.numel() for p in nib.parameters())
    data = Data(tok)
    print(f"turns train {len(data.tr)} val {len(data.val)} missing-states {data.n_missing}; nib params {n_params/1e6:.1f}M", flush=True)
    ck = out / "ckpt.pt"
    step, best, bad = 0, float("inf"), 0
    opt = torch.optim.AdamW(nib.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=a.wd)

    def save():
        tmp = ck.with_suffix(".tmp")
        torch.save({"model": nib.state_dict(), "opt": opt.state_dict(), "step": step, "best": best, "cfg": asdict(cfg)}, tmp)
        os.replace(tmp, ck)

    def lr_at(s):
        if s < a.warmup:
            return a.lr * (s + 1) / a.warmup
        p = min(1.0, (s - a.warmup) / max(1, a.steps - a.warmup))
        return a.lr_floor + 0.5 * (a.lr - a.lr_floor) * (1 + math.cos(math.pi * p))

    if a.resume and Path(a.resume).exists():
        sd = torch.load(a.resume, map_location=device)
        nib.load_state_dict(sd["model"]); opt.load_state_dict(sd["opt"])
        step, best = sd["step"], sd["best"]
        print(f"resumed at step {step} (best {best:.4f})", flush=True)

    if a.eval_only:
        res = {}
        for rate in (0.0, 0.5, 1.0):
            res[f"rate{rate}"] = evaluate(nib, data, device, rate=rate)
            print(rate, json.dumps(res[f"rate{rate}"]), flush=True)
        alarm = res["rate1.0"].get("top1_l2", 0) < 0.5 * res["rate0.0"].get("top1_l2", 1)
        rec = {"status": "done", "alarm_plan_reliance": alarm, **{f"{k}_{kk}": vv for k, v in res.items() for kk, vv in v.items()}}
        (R / "receipts").mkdir(exist_ok=True)
        (Path(a.receipt) if a.receipt else R / "receipts" / "alarms.json").parent.mkdir(parents=True, exist_ok=True)
        (Path(a.receipt) if a.receipt else R / "receipts" / "alarms.json").write_text(json.dumps(rec))
        with study_run("smoke" if a.experiment.endswith("smoke") else "alarms", f"alarms.{'nib-s' if a.layers <= 4 else 'nib-l'}.seed{a.seed}", stage="alarms",
                       nib="nib-s" if a.layers <= 4 else "nib-l") as run:
            import mlflow
            mlflow.log_metrics({k: v for k, v in rec.items() if isinstance(v, (int, float))})
            mlflow.log_param("alarm_plan_reliance", alarm)
            mlflow.log_dict(rec, "receipt.json")
        return 0

    hist = []
    study = "smoke" if a.experiment.endswith("smoke") else "train"
    nib_name = "nib-s" if a.layers <= 4 else "nib-l"
    with study_run(study, a.run_name or f"train.{nib_name}.seed{a.seed}", stage="train", nib=nib_name, layers=str(a.layers), seed=str(a.seed), train_turns=str(len(data.tr)), steps=str(a.steps)) as run:
        import mlflow
        mlflow.log_params({"layers": a.layers, "params_m": round(n_params / 1e6, 2), "steps": a.steps, "lr": a.lr,
                           "lr_floor": a.lr_floor, "warmup": a.warmup, "wd": a.wd, "clip": a.clip, "tokens": a.tokens, "pad": a.pad, "bs_max": a.bs,
                           "train_turns": len(data.tr), "val_turns": len(data.val), "seed": a.seed,
                           "corruption": "U(0,1) levels>=2", "loss": "level-wise CE, equal weight"})
        kl0 = init_kl(nib, data, tok, device)
        mlflow.log_metric("init_kl", kl0, step=0)
        print(f"init_kl {kl0:.3f}", flush=True)
        nib.train()
        t0 = time.time()
        # Length-bucketed, token-budgeted batches. Turns are sorted by action length (random
        # tie-break) and packed consecutively, so a batch pads to nearly its own length; random
        # draws padded every batch to the longest edit in it (~5x wasted attention/MLP work,
        # measured 2026-12-04). Batch order is reshuffled every epoch.
        rng = random.Random(a.seed)
        order = sorted(data.tr, key=lambda i: (data.n_tokens(i), rng.random()))
        batches, cur, ntok, tmax = [], [], 0, 0
        for i in order:
            L = data.n_tokens(i)
            if cur and (ntok + L > a.tokens or (len(cur) + 1) * max(tmax, L) > a.pad or len(cur) >= a.bs):
                batches.append(cur)
                cur, ntok, tmax = [], 0, 0
            cur.append(i)
            ntok += L
            tmax = max(tmax, L)
        if cur:
            batches.append(cur)
        pad_frac = sum(sum(data.n_tokens(i) for i in b) / (len(b) * max(data.n_tokens(i) for i in b)) for b in batches) / len(batches)
        print(f"{len(batches)} bucketed batches, mean filled-fraction {pad_frac:.3f}, "
              f"{sum(sum(data.n_tokens(i) for i in b) for b in batches) / len(batches):.0f} target tokens/batch", flush=True)
        rng.shuffle(batches)
        bi, tok_done = 0, 0
        while step < a.steps:
            picked = batches[bi]
            bi += 1
            if bi == len(batches):
                rng.shuffle(batches)
                bi = 0
            tok_done += sum(data.n_tokens(i) for i in picked)
            inp, tgt, lvl, st, sp = collate(data, picked)
            inp, tgt, lvl, st, sp = inp.to(device), tgt.to(device), lvl.to(device), st.to(device), sp.to(device)
            for gp in opt.param_groups:
                gp["lr"] = lr_at(step)
            loss, _, _ = forward_loss(nib, inp, tgt, lvl, st, sp)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(nib.parameters(), a.clip))
            opt.step(); opt.zero_grad(set_to_none=True)
            nib.log_scale.data.clamp_(min=TAU_MIN, max=0.0)
            step += 1
            hist.append(float(loss.detach()))
            if step % 50 == 0:
                print(f"step {step} loss {sum(hist)/len(hist):.4f} gn {gn:.2f} lr {lr_at(step):.2e} {step/(time.time()-t0):.2f} it/s "
                      f"{tok_done/(time.time()-t0):.0f} tok/s", flush=True)
                hist = []
            if step % a.eval_every == 0 or step == a.steps:
                m = evaluate(nib, data, device)
                for k, v in m.items():
                    mlflow.log_metric(f"val_{k}", v, step=step)
                print(f"eval step {step} {json.dumps({k: round(v, 4) for k, v in m.items()})}", flush=True)
                if best - m["ce"] >= 2e-3:
                    best, bad = m["ce"], 0
                else:
                    bad += 1
                save()
                if bad >= 3:
                    print("early stop: no val improvement", flush=True)
                    break
        m = evaluate(nib, data, device)
        rec = {"status": "done", "layers": a.layers, "params_m": round(n_params / 1e6, 2), "steps_run": step,
               "init_kl": round(kl0, 4), "best_val_ce": round(best, 4), "train_turns": len(data.tr),
               "val_turns": len(data.val), "secs": round(time.time() - t0, 1), **{k: round(v, 4) for k, v in m.items()}}
        (R / "receipts").mkdir(exist_ok=True)
        (Path(a.receipt) if a.receipt else R / "receipts" / "train_nib_s.json").parent.mkdir(parents=True, exist_ok=True)
        (Path(a.receipt) if a.receipt else R / "receipts" / "train_nib_s.json").write_text(json.dumps(rec))
        mlflow.log_metrics({k: v for k, v in rec.items() if isinstance(v, (int, float))}, step=step)
        mlflow.log_dict(rec, "receipt.json")
        mlflow.log_artifact(str(ck))
        save()
        print(json.dumps(rec), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
