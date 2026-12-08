"""Stage 5 trainer of the proposal: the body itself is the writer (body_writer.py), trained teacher forced on
the span arm of data.py.

One optimizer step is --batch pages, each run alone (its own span, context cache and 48 level passes), the
losses summed and divided by the number of authored units; AdamW on the new weights only (recon_proj, the
level embedding, a bias and a log temperature a level: 0.86M with the live codebook). The body is frozen
and runs under its gradient checkpointing; the dictionary's own codes are the teacher.

Evaluation: free decoding on held-out pages (the writer's codes on the span's units, the dictionary's
elsewhere, fed forward through the quantizer's loop) read out by the dictionary's readout: A_writer in
percent tokens right, exact pages, the per-level top-1 on the authored units, next to A1 (the dictionary's
own codes). Gate (WRITER_EXP_DESIGN G2): A_writer reaches half or more of A1.

    HF_HUB_OFFLINE=1 uv run python scripts/writer_exp/train_body.py --release runs/exports/codebook/v2.0 \\
        --out runs/writer_v3/stage5 --steps 10000 --batch 16 --train-pages 20000 --span-seeds 4

Writes <out>/results.jsonl (a header line, a train line every --log-every steps, an eval line per
evaluation) and <out>/ckpt.pt. Nothing here touches the codebook run folder.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.writer_exp import body_writer as BW  # noqa: E402
from scripts.writer_exp import data as DT  # noqa: E402
from scripts.writer_exp import release as R  # noqa: E402
from scripts.writer_exp import targets as TG  # noqa: E402
from scripts.writer_exp.body import BODY_NAME, Body, autocast_ctx  # noqa: E402
from scripts.writer_exp.train import git_sha, load_pool, markers_for  # noqa: E402

GATE_FRACTION = 0.5


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--release", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--batch", type=int, default=16, help="pages an optimizer step, each run alone")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-floor", type=float, default=3e-5)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--wd", type=float, default=0.1)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--bias-prior-pages", type=int, default=0,
                   help="start the head's bias at each level's log code frequency over this many training pages (0: zeros)")
    p.add_argument("--log-temp-init", type=float, default=0.0, help="the head's log temperature at the start (0: temperature 1)")
    p.add_argument("--data", default=str(ROOT / "data" / "stack_v2"))
    p.add_argument("--train-source", choices=("stack", "eval"), default="stack",
                   help="stack: The Stack pages, every tenth held out; eval: the held-out set (dry runs only)")
    p.add_argument("--train-pages", type=int, default=20000)
    p.add_argument("--span-seeds", type=int, default=4, help="fixed spans a page")
    p.add_argument("--eval-pages", type=int, default=16, help="held-out pages a language at evaluation")
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--eval-seed", type=int, default=12345)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--body", default=BODY_NAME)
    p.add_argument("--body-dtype", choices=("float32", "bfloat16"), default="float32",
                   help="float32 weights under bf16 autocast on the card (the contract); bfloat16 halves the body")
    p.add_argument("--no-checkpoint", action="store_true", help="no gradient checkpointing on the body")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-verify", action="store_true", help="skip the sha256 check of weights.pt (never for a result)")
    p.add_argument("--markers", default=None, help="prefix,suffix,middle,pad ids for a tokenizer without them (tests)")
    p.add_argument("--sep-id", type=int, default=151643)
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--dry-run-label", action="store_true")
    return p.parse_args(argv)


def lr_at(step: int, warmup: int, lr: float, floor: float, steps: int) -> float:
    if step < warmup:
        return lr * (step + 1) / warmup
    frac = min(1.0, (step - warmup) / max(1, steps - warmup))
    return floor + (lr - floor) * 0.5 * (1.0 + math.cos(math.pi * frac))


def padded_contexts(ctxs: list[np.ndarray], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    ids = torch.full((len(ctxs), max(len(c) for c in ctxs)), pad_id, dtype=torch.long)
    for b, c in enumerate(ctxs):
        ids[b, :len(c)] = torch.as_tensor(c, dtype=torch.long)
    return ids, ids == pad_id


def page_tensors(page: np.ndarray, seed: int, page_idx: int, markers: DT.Markers, levels: list):
    """Everything one page needs: context ids, its span, the authored masks, the first-token positions."""
    span = DT.sample_span(len(page), DT.seeded_rng(page_idx, seed))
    ctx = DT.build_context(page, "span", markers, span=span)[0]
    return ctx, span, BW.authored_masks(span, levels, len(page)), BW.first_tokens(levels, len(page))


def level_hits(codes: list, teacher: list, authored: list) -> list:
    """Per level, the writer's top-1 on the authored units (nan when a level has none)."""
    return [float((c[0][m] == t[0][m]).float().mean()) if bool(m.any()) else float("nan")
            for c, t, m in zip(codes, teacher, authored)]


@torch.no_grad()
def count_codes(counts: list, teacher: list) -> None:
    for k, t in enumerate(teacher):
        counts[k] += torch.bincount(t.reshape(-1).cpu(), minlength=len(counts[k]))


@torch.no_grad()
def bias_to_prior(writer: BW.BodyWriter, model, pages: np.ndarray, levels: list, device, batch: int = 16) -> list:
    """The head's per-class bias starts at each level's log code frequency over these pages (counts smoothed by
    one half): the untrained writer then already predicts the most common code. On 8 December the most common
    code covered 55 percent of the units at the 16 full levels, and the night's writer, starting from zeros,
    reached 4.6 percent there in 700 steps. Returns the prior accuracy a level (percent)."""
    V, counts = writer.V, [torch.zeros(writer.V, dtype=torch.long) for _ in levels]
    for i in range(0, len(pages), batch):
        x = torch.as_tensor(np.asarray(pages[i:i + batch], dtype=np.int64), device=device)
        idx, _ = TG.teacher_codes(model, x)
        count_codes(counts, TG.split_codes(idx, levels))
    logp = torch.stack([torch.log((c.float() + 0.5) / (c.sum() + 0.5 * V)) for c in counts])
    writer.bias.data.copy_(logp.to(writer.bias.device))
    return [float(100 * c.max() / max(1, int(c.sum()))) for c in counts]


def run(a, body=None, release=None, pool=None) -> dict:
    """The training loop. body: None loads the body; a Body is used as is. pool: (pages, langs, train_idx,
    eval_pages) overriding the data source (tests, dry runs). Returns the last evaluation."""
    t_start = time.time()
    label = "DRY RUN, not a result: " if a.dry_run_label else ""
    device = torch.device(a.device)
    amp = device.type == "cuda"
    if a.threads:
        torch.set_num_threads(a.threads)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rel = release or R.load_release(a.release, verify_sha=not a.no_verify, device=device)
    model, levels = rel.model, rel.levels
    markers = markers_for(rel.tokenizer, a)
    if body is None:
        body = Body.load(a.body, device, dtype=getattr(torch, a.body_dtype))
    base = body.m.model
    # No HF gradient checkpointing: in transformers 5.24.1 the checkpointed decoder layer drops the past (the level
    # pass then attends to its own units only: "expanded size (3) must match (838)", plumbing run 8 Dec 00:13), and
    # checkpointing also never ran while the body was in eval mode. Memory is held by page_loss(backward_each=True):
    # one level pass's activations at a time.
    writer = BW.BodyWriter.from_release(rel, base.embed_tokens.weight[markers.middle]).to(device)
    n_params = sum(p.numel() for p in writer.new_parameters())
    opt = torch.optim.AdamW(writer.new_parameters(), lr=a.lr, weight_decay=a.wd)
    pages, langs, tr_idx = pool[:3] if pool else load_pool(a, rel)
    eval_pages = pool[3] if pool else DT.eval_pages_array(DT.load_eval_pages(a.data), a.eval_pages)[0]
    items = DT.TrainItems(len(tr_idx), "span", a.span_seeds)
    rng = random.Random(a.seed)
    prior_acc = bias_to_prior(writer, model, pages[tr_idx[:a.bias_prior_pages]], levels, device) if a.bias_prior_pages else None
    if a.log_temp_init:
        with torch.no_grad():
            writer.log_temp.fill_(a.log_temp_init)
    eval_langs = []
    header = {"kind": "header", "t": time.strftime("%Y-%m-%d %H:%M:%S"), "release": rel.name, "sha256": rel.sha256,
              "release_step": rel.step, "release_exam": (rel.exam or {}).get("token_acc"), "git": git_sha(),
              "stage": "5 body-writer, tied head", "args": vars(a), "levels": levels, "units_per_page": sum(levels),
              "writer_params": n_params, "train_pages": int(len(tr_idx)), "pool_pages": int(len(pages)),
              "train_source": a.train_source, "eval_pages": int(len(eval_pages)), "body": body.tag,
              "device": str(device), "amp": amp, "torch": torch.__version__, "dry_run": bool(a.dry_run_label),
              "bias_prior_pages": int(a.bias_prior_pages), "log_temp_init": float(a.log_temp_init), "prior_acc": prior_acc}
    with open(out / "results.jsonl", "a") as f:
        f.write(json.dumps(header, default=str) + "\n")
    print(label + f"release {rel.name} sha256 {rel.sha256} step {rel.step}; writer {n_params:,} new params; "
          f"train pages {len(tr_idx)} of pool {len(pages)}; eval pages {len(eval_pages)}; device {device} "
          f"amp {amp}; body {body.tag}", flush=True)
    if prior_acc:
        print(label + f"bias at the log prior over {a.bias_prior_pages} pages; log temperature {a.log_temp_init}; "
              "the prior's own accuracy a level (percent): " + " ".join(f"{x:.0f}" for x in prior_acc), flush=True)
    if a.train_source == "eval":
        print(label + "WARNING: training on the held-out eval pages (--train-source eval): dry runs only, never a result", flush=True)

    def train_page(i_tr: int, seed: int) -> tuple[torch.Tensor, dict]:
        page_idx = int(tr_idx[i_tr])
        page = pages[page_idx]
        ctx, span, authored, firsts = page_tensors(page, seed, page_idx, markers, levels)
        ids, pad = padded_contexts([ctx], markers.pad)
        with torch.no_grad():
            idx, _ = TG.teacher_codes(model, torch.as_tensor(page[None], dtype=torch.long, device=device))
        teacher = TG.split_codes(idx, levels)
        inputs = TG.level_inputs_from_codes(model.vq, teacher, levels)
        kv = BW.context_cache(base, ids.to(device), pad.to(device))
        with autocast_ctx(device, amp):
            loss, stat = BW.page_loss(writer, base, kv, torch.tensor([len(ctx)], device=device), (~pad).to(device),
                                      inputs, teacher, authored, firsts, backward_each=True)
        return loss, stat

    def evaluate() -> dict:
        writer.eval()
        t0 = time.time()
        right_w, right_1, exact_w, exact_1, level_rows = [], [], 0, 0, []
        span_w, span_1, span_exact_w = [], [], 0          # the authored span only: the number the gate reads
        for i, page in enumerate(eval_pages):
            ctx, span, authored, firsts = page_tensors(page, a.eval_seed, int(i), markers, levels)
            ids, pad = padded_contexts([ctx], markers.pad)
            with torch.no_grad():
                pt = torch.as_tensor(page[None], dtype=torch.long, device=device)
                idx, _ = TG.teacher_codes(model, pt)
                teacher = TG.split_codes(idx, levels)
                kv = BW.context_cache(base, ids.to(device), pad.to(device))
                with autocast_ctx(device, amp):
                    codes, z_w = BW.free_codes(writer, base, kv, torch.tensor([len(ctx)], device=device),
                                               (~pad).to(device), model.vq, teacher, authored, firsts, levels)
                z_1 = TG.codes_to_z_q(model.vq, teacher, levels)
                tw = TG.readout_tokens(model, z_w)
                t1 = TG.readout_tokens(model, z_1)
            rw, r1 = TG.tokens_right(tw, pt)[0], TG.tokens_right(t1, pt)[0]
            right_w.append(float(rw.float().mean()))
            right_1.append(float(r1.float().mean()))
            exact_w += int(rw.all())
            exact_1 += int(r1.all())
            sw, s1 = rw[span.a:span.b], r1[span.a:span.b]
            span_w.append(float(sw.float().mean()))
            span_1.append(float(s1.float().mean()))
            span_exact_w += int(sw.all())
            level_rows.append(level_hits(codes, teacher, authored))
        a_w, a_1 = 100 * float(np.mean(right_w)), 100 * float(np.mean(right_1))
        a_ws, a_1s = 100 * float(np.mean(span_w)), 100 * float(np.mean(span_1))
        per_level = [100 * float(np.nanmean(col)) if not all(np.isnan(x) for x in col) else None
                     for col in zip(*level_rows)]
        return {"A_writer": a_w, "A1": a_1, "exact_writer": exact_w, "exact_A1": exact_1, "pages": len(eval_pages),
                "A_writer_span": a_ws, "A1_span": a_1s, "span_exact_writer": span_exact_w,
                "per_level_acc": per_level, "gate": bool(a_ws >= GATE_FRACTION * a_1s), "eval_seconds": time.time() - t0}

    writer.train()
    hist = {"loss": [], "acc": [], "gnorm": [], "units": []}
    lvl_right, lvl_units = np.zeros(len(levels), dtype=np.int64), np.zeros(len(levels), dtype=np.int64)
    step, n_log, t_log = 0, 0, time.time()

    def log_train():
        nonlocal t_log, n_log
        per_level = [round(100 * r / u, 2) if u else None for r, u in zip(lvl_right, lvl_units)]
        row = {"kind": "train", "t": time.strftime("%Y-%m-%d %H:%M:%S"), "step": step,
               "loss": float(np.mean(hist["loss"])), "acc": float(np.mean(hist["acc"])),
               "units": int(np.sum(hist["units"])), "gnorm": float(np.mean(hist["gnorm"])), "lr": opt.param_groups[0]["lr"],
               "wall": time.time() - t_start, "steps_per_s": n_log / max(time.time() - t_log, 1e-6),
               "pages_per_s": n_log * a.batch / max(time.time() - t_log, 1e-6), "per_level_acc": per_level}
        with open(out / "results.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print(label + f"step {step} loss {row['loss']:.4f} acc {row['acc']:.4f} units {row['units']:,} gnorm {row['gnorm']:.2f} "
              f"lr {row['lr']:.2e} {row['steps_per_s']:.2f} steps/s {row['pages_per_s']:.2f} pages/s wall {row['wall']:.0f}s "
              + "per level " + " ".join("-" if x is None else f"{x:.0f}" for x in per_level), flush=True)
        hist.update({"loss": [], "acc": [], "gnorm": [], "units": []})
        lvl_right[:] = 0
        lvl_units[:] = 0
        t_log, n_log = time.time(), 0

    def do_eval() -> dict:
        e = evaluate()
        e["step"] = step
        row = {"kind": "eval", "t": time.strftime("%Y-%m-%d %H:%M:%S"), "step": step, "wall": time.time() - t_start, **e}
        with open(out / "results.jsonl", "a") as f:
            f.write(json.dumps(row, default=str) + "\n")
        print(label + f"eval step {step}: ON THE SPAN (the gate's number): writer {e['A_writer_span']:.2f} dictionary {e['A1_span']:.2f} "
              f"(percent tokens right), spans exact {e['span_exact_writer']}/{e['pages']}; gate {e['gate']}; whole page writer "
              f"{e['A_writer']:.2f} A1 {e['A1']:.2f}, exact {e['exact_writer']}/{e['pages']} A1 {e['exact_A1']}/{e['pages']}; "
              f"per level " + " ".join("-" if x is None else f"{x:.0f}" for x in e["per_level_acc"])
              + f"; {e['eval_seconds']:.0f}s", flush=True)
        torch.save({"writer": writer.state_dict(), "step": step, "levels": levels, "release": rel.name,
                    "sha256": rel.sha256, "stage": "5 body-writer, tied head"}, out / "ckpt.tmp")
        os.replace(out / "ckpt.tmp", out / "ckpt.pt")
        writer.train()
        return e

    evals: list[dict] = []
    while step < a.steps:
        opt.param_groups[0]["lr"] = lr_at(step, a.warmup, a.lr, a.lr_floor, a.steps)
        opt.zero_grad(set_to_none=True)
        picked = items.sample(a.batch, rng)
        n_units = n_right = 0
        step_loss = 0.0
        for i_tr, seed in picked:
            loss, stat = train_page(i_tr, seed)
            per_unit = loss / max(1, stat["units"])      # detached: page_loss backpropagated level by level
            step_loss += float(per_unit) / a.batch
            n_units += stat["units"]
            n_right += stat["right"]
            lvl_right += stat["level_right"]
            lvl_units += stat["level_units"]
        gn = float(torch.nn.utils.clip_grad_norm_(writer.new_parameters(), a.clip))
        opt.step()
        step += 1
        n_log += 1
        hist["loss"].append(step_loss)
        hist["acc"].append(n_right / max(1, n_units))
        hist["gnorm"].append(gn)
        hist["units"].append(n_units)
        if step % a.log_every == 0:
            log_train()
        if a.eval_every and step % a.eval_every == 0:
            evals.append(do_eval())
    if not evals:
        evals.append(do_eval())
    print(label + f"done: {step} steps in {time.time() - t_start:.0f} s; results in {out / 'results.jsonl'}", flush=True)
    return evals[-1]


if __name__ == "__main__":
    run(parse_args())
