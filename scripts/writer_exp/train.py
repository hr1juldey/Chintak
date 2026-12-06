"""The W1 trainer (design sections 5 and 6).

  uv run python scripts/writer_exp/train.py --release runs/exports/codebook/v2.0 --arm span --steps 10000 \
      --batch 16 --out runs/writer_exp/g2_span --cache-dir ~/.hermes/cache/scratch/writer_exp/cache

Everything is frozen except the writer: the codebook (the release) and the body. Teacher-forced on the
dictionary's own codes of the true page, cross-entropy at every level in one pass. Held-out metrics on
eval_v2.npz: per-level top-1, A_writer (tokens right of the readout of the writer's argmax codes), A1 (the
dictionary's own codes), A2 (A_writer after the G0 selective repair at --g0-threshold), A1_repaired.
Writes <out>/results.jsonl (a header line, a train line every --log-every steps, an eval line per
evaluation), <out>/ckpt.pt at every evaluation and <out>/last_readouts.pt (the last evaluation's readouts,
for a full G0 table on the writer's output).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import codec_v2_train as T  # noqa: E402
from scripts.writer_exp import data as DT  # noqa: E402
from scripts.writer_exp import g0_loop as G0  # noqa: E402
from scripts.writer_exp import release as R  # noqa: E402
from scripts.writer_exp import targets as TG  # noqa: E402
from scripts.writer_exp.body import BODY_NAME, Body, FeatureCache, autocast_ctx, collate_features, ensure_features  # noqa: E402
from scripts.writer_exp.writer import Optimizers, Writer, lr_at, writer_loss  # noqa: E402


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--release", required=True)
    p.add_argument("--arm", required=True, choices=DT.ARMS)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--muon-lr", type=float, default=None, help="Muon's own rate under --optimizer muon (default: --lr)")
    p.add_argument("--lr-floor", type=float, default=3e-5)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--wd", type=float, default=0.1)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--optimizer", choices=("adamw", "muon"), default="adamw")
    p.add_argument("--layers", type=int, default=12)
    p.add_argument("--width", type=int, default=768)
    p.add_argument("--heads", type=int, default=12)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--ckpt-from", type=int, default=256, help="gradient-checkpoint the trunk for levels with this many units or more")
    p.add_argument("--data", default=str(ROOT / "data" / "stack_v2"))
    p.add_argument("--train-source", choices=("stack", "eval"), default="stack",
                   help="stack: The Stack parquet files under <data>/dedup (held-out files dropped). eval: the eval pages themselves (dry runs only).")
    p.add_argument("--train-pages", type=int, default=20000, help="pages to cut from the stack (eval source: per language)")
    p.add_argument("--span-seeds", type=int, default=4, help="fixed spans per page in the span arm (the cached pool)")
    p.add_argument("--eval-pages", type=int, default=64, help="held-out pages per language at evaluation")
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--eval-seed", type=int, default=12345, help="the span seed of the evaluation contexts")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--g0-threshold", type=float, default=0.3)
    p.add_argument("--cache-dir", default=None, help="cache of context features (the body is frozen); under the scratch folder")
    p.add_argument("--body", default=BODY_NAME)
    p.add_argument("--body-layer", type=int, default=-1)
    p.add_argument("--ctx-dim", type=int, default=None, help="the body's width when no body is loaded (else taken from the body or the cache)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-verify", action="store_true", help="skip the sha256 check of weights.pt (never for a result)")
    p.add_argument("--markers", default=None, help="prefix,suffix,middle,pad ids for a tokenizer without them (tests)")
    p.add_argument("--sep-id", type=int, default=151643, help="separator between packed short files (Qwen <|endoftext|>)")
    p.add_argument("--threads", type=int, default=None, help="torch CPU threads (processor runs)")
    p.add_argument("--dry-run-label", action="store_true", help="prefix every printed line: a dry run, not a result")
    return p.parse_args(argv)


def markers_for(tok, a) -> DT.Markers:
    if a.markers:
        ids = [int(x) for x in a.markers.split(",")]
        if len(ids) != 4:
            raise SystemExit("--markers takes four ids: prefix,suffix,middle,pad")
        return DT.Markers(*ids)
    return DT.markers_from_tokenizer(tok)


def build_writer(rel: R.Release, a, ctx_dim: int, device) -> Writer:
    codebooks = [rel.model.vq.embeddings[i].weight.detach().to(device) for i in range(len(rel.levels))]
    return Writer(ctx_dim, codebooks, rel.levels, d=a.width, layers=a.layers, heads=a.heads, dropout=a.dropout,
                  ckpt_from=a.ckpt_from).to(device)


class Trainer:
    """Holds everything a step needs: the writer, the frozen codebook, the frozen body (or None with a cache),
    the cache, the arm and the optimizer. step() accumulates gradients; apply() updates."""

    def __init__(self, writer: Writer, model, body, levels, markers: DT.Markers, device, amp: bool, cache, arm: str,
                 opts: Optimizers, clip: float, span_seeds: int = 1, pool_langs: list[str] | None = None):
        self.writer, self.model, self.body, self.levels, self.markers = writer, model, body, levels, markers
        self.device, self.amp, self.cache, self.arm, self.opts, self.clip = device, amp, cache, arm, opts, clip
        self.span_seeds, self.pool_langs, self.items = span_seeds, pool_langs, None
        self.body_calls = 0

    def namespace(self, page_idx: int) -> str:
        return "stack" if self.pool_langs is None else f"eval-{self.pool_langs[page_idx]}"

    def context(self, pages_np: np.ndarray, page_idx: list[int], seed: int, namespace: str | list[str]):
        """(feats [B,T,H] or None, pad, spans, mask [B,sum L] or None) for a batch of pages under the arm."""
        B = pages_np.shape[0]
        if self.arm == "none":
            return None, None, None, None
        nss = [namespace] * B if isinstance(namespace, str) else list(namespace)
        ctxs, spans = [], []
        for b in range(B):
            c, sp = DT.build_context(pages_np[b], self.arm, self.markers, rng=DT.seeded_rng(seed, page_idx[b]))
            ctxs.append(c)
            spans.append(sp)
        mask = None
        if self.arm == "span":
            mask = torch.stack([DT.unit_overlaps(sp, self.levels, pages_np.shape[1]) for sp in spans])
        if self.cache is not None or self.body is None:
            feats = [ensure_features(self.body, self.cache, nss[b], self.arm, page_idx[b], seed, ctxs[b], spans[b]) for b in range(B)]
            feats, pad = collate_features(feats)
            self.body_calls += B if self.body is not None else 0
        else:
            ids, pad = DT.collate_contexts(ctxs, self.markers.pad)
            with autocast_ctx(self.device, self.amp):
                feats = self.body.features(ids.to(self.device), pad.to(self.device))
            self.body_calls += 1
        return feats.to(self.device), pad.to(self.device), spans, mask

    def teacher(self, pages: torch.Tensor):
        with autocast_ctx(self.device, self.amp):
            idx, _ = TG.teacher_codes(self.model, pages)
        codes = TG.split_codes(idx, self.levels)
        inputs = TG.level_inputs_from_codes(self.model.vq, codes, self.levels)
        return idx, codes, inputs

    def step(self, pages_np: np.ndarray, page_idx: list[int], seed: int, namespace, scale: float = 1.0) -> dict:
        pages = torch.from_numpy(pages_np.astype(np.int64)).to(self.device)
        idx, codes, inputs = self.teacher(pages)
        feats, pad, spans, mask = self.context(pages_np, page_idx, seed, namespace)
        with autocast_ctx(self.device, self.amp):
            logits = self.writer(feats, pad, inputs)
        m = writer_loss(logits, codes, mask.to(self.device) if mask is not None else None)
        (m["loss_all"] * scale).backward()
        return {k: (float(v.detach()) if torch.is_tensor(v) else v) for k, v in m.items() if k != "loss_all"} | {"loss": float(m["loss_all"].detach())}

    def apply(self) -> float:
        gnorm = float(torch.nn.utils.clip_grad_norm_(self.opts.params(), self.clip))
        self.opts.step()
        self.opts.zero_grad()
        return gnorm

    @torch.no_grad()
    def evaluate(self, pages_np: np.ndarray, langs: list[str], within: list[int], seed: int, batch: int,
                 repair_fn=None, g0_tau: float | None = None) -> dict:
        """Held-out metrics. within[i]: the page's index inside its language (the cache key). repair_fn(readout,
        truth, thresholds) -> G0.repair's dict; None skips A2."""
        self.writer.eval()
        dev = self.device
        acc = [0.0] * len(self.levels)
        ce = [0.0] * len(self.levels)
        n_b = 0
        ro_w_all, ro_d_all, ro_w2_all, ro_d2_all = [], [], [], []
        fix_parts = []
        truth_all = torch.from_numpy(pages_np.astype(np.int64))
        for s in range(0, pages_np.shape[0], batch):
            rows = slice(s, s + batch)
            pages = truth_all[rows].to(dev)
            idx, codes, inputs = self.teacher(pages)
            ns = [f"eval-{l}" for l in langs[rows]]
            feats, pad, _, _ = self.context(pages_np[rows], within[rows], seed, ns)
            with autocast_ctx(dev, self.amp):
                logits = self.writer(feats, pad, inputs)
                m = writer_loss(logits, codes)
                gen = self.writer.generate(feats, pad, self.model.vq, batch_size=pages.shape[0])
                z_w = TG.codes_to_z_q(self.model.vq, gen, self.levels)
                ro_w = TG.readout_tokens(self.model, z_w)
                ro_d = TG.readout_tokens(self.model, self.model.vq.idx_to_z_q(idx))
            for i in range(len(self.levels)):
                acc[i] += m["per_level_acc"][i] * pages.shape[0]
                ce[i] += m["per_level_ce"][i] * pages.shape[0]
            n_b += pages.shape[0]
            ro_w, ro_d, truth = ro_w.cpu(), ro_d.cpu(), truth_all[rows]
            ro_w_all.append(ro_w)
            ro_d_all.append(ro_d)
            if repair_fn is not None:
                rep_w = repair_fn(ro_w.to(dev), truth.to(dev), (g0_tau,))
                rep_d = repair_fn(ro_d.to(dev), truth.to(dev), (g0_tau,))
                ro_w2 = rep_w["repaired"][g0_tau].cpu()
                ro_d2 = rep_d["repaired"][g0_tau].cpu()
                fix_parts.append(G0.aggregate([rep_w], (g0_tau,))["all"][g0_tau])
            else:
                ro_w2, ro_d2 = ro_w, ro_d
            ro_w2_all.append(ro_w2)
            ro_d2_all.append(ro_d2)
        self.writer.train()
        ro_w, ro_d = torch.cat(ro_w_all), torch.cat(ro_d_all)
        ro_w2, ro_d2 = torch.cat(ro_w2_all), torch.cat(ro_d2_all)
        eq = {"writer": TG.tokens_right(ro_w, truth_all), "A1": TG.tokens_right(ro_d, truth_all),
              "A2": TG.tokens_right(ro_w2, truth_all), "A1_repaired": TG.tokens_right(ro_d2, truth_all)}
        out = {"per_level_acc": [a / n_b for a in acc], "per_level_ce": [c / n_b for c in ce], "units": n_b,
               "by_lang": {}}
        for lang in DT.LANGS:
            r = [i for i, l in enumerate(langs) if l == lang]
            if r:
                out["by_lang"][lang] = {k: TG.summarize_right(v[r]) for k, v in eq.items()}
        out.update({k: TG.summarize_right(v) for k, v in eq.items()})
        out["readouts"] = {"writer": ro_w, "A1": ro_d, "truth": truth_all}
        if repair_fn is not None:
            out["g0_writer"] = G0.merge_rates(fix_parts)
        return out


def public_eval(e: dict) -> dict:
    """The evaluation without tensors, flattened for results.jsonl: A_writer / A1 / A2 / A1_repaired as
    percent tokens right, exact pages, per language."""
    keys = ("writer", "A1", "A2", "A1_repaired")
    o = {f"{'A_writer' if k == 'writer' else k}": e[k]["tokens_right"] for k in keys}
    o.update({f"exact_{k}": e[k]["pages_exact"] for k in keys})
    o["pages"] = e["writer"]["pages"]
    o["per_lang"] = {l: {k: v[k]["tokens_right"] for k in keys} for l, v in e["by_lang"].items()}
    o["per_lang_exact"] = {l: {k: v[k]["pages_exact"] for k in keys} for l, v in e["by_lang"].items()}
    o["per_level_acc"] = [round(x, 4) for x in e["per_level_acc"]]
    o["per_level_ce"] = [round(x, 4) for x in e["per_level_ce"]]
    if "g0_writer" in e:
        o["g0_writer"] = e["g0_writer"]
    return o


def load_pool(a, rel: R.Release) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Training pages: (pages [N, ctx], language of each, the indices that train). The held-out split of the
    stack source is by page index (every tenth page never trains)."""
    tok = rel.tokenizer
    if a.train_source == "stack":
        pool = DT.stack_pages(a.data, tok, rel.config["model"]["ctx"], a.sep_id, a.train_pages)
        tr, _ = DT.split_by_index(len(pool), DT.HELDOUT_EVERY)
        return pool, ["stack"] * len(pool), tr
    pages = DT.load_eval_pages(a.data)
    arr, langs = DT.eval_pages_array(pages, a.train_pages)
    return arr, langs, np.arange(len(arr))


def run(a, body="load", release=None, repair_fn=None, pool=None) -> dict:
    """The training loop. body: "load" loads the body; None means no body (every context must be in the cache);
    a Body/FakeBody instance is used as is. pool: (pages, langs, train_idx) overriding the data source (dry run).
    Returns the last evaluation (with tensors)."""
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
    if body == "load":
        body = Body.load(a.body, device, dtype=torch.float32, layer=a.body_layer)
    if body is not None and not hasattr(body, "features"):
        raise TypeError("body must have features(ids, pad) and propose(ids, targets)")
    cache = FeatureCache(a.cache_dir, body.tag if body is not None else None,
                         width=body.width if body is not None else None) if a.cache_dir else None
    pages, langs, tr_idx = pool or load_pool(a, rel)
    ctx_dim = a.ctx_dim or (body.width if body is not None else (cache.width if cache else None))
    if not ctx_dim:
        raise SystemExit("--ctx-dim is needed when no body is loaded and there is no cache")
    writer = build_writer(rel, a, int(ctx_dim), device)
    n_params = sum(p.numel() for p in writer.parameters())
    opts = Optimizers(writer, a.optimizer, a.lr, a.wd, muon_lr=a.muon_lr)
    rng = random.Random(a.seed)
    items = DT.TrainItems(len(tr_idx), a.arm, a.span_seeds)
    tr = Trainer(writer, model, body, levels, markers, device, amp, cache, a.arm, opts, a.clip,
                 pool_langs=langs if a.train_source == "eval" or pool else None)
    eval_pages, eval_langs = DT.eval_pages_array(DT.load_eval_pages(a.data), a.eval_pages)
    within = []
    for l in DT.LANGS:                                  # the page's index inside its language: the cache key
        within += list(range(sum(1 for x in eval_langs if x == l)))
    header = {"kind": "header", "t": time.strftime("%Y-%m-%d %H:%M:%S"), "release": rel.name, "sha256": rel.sha256,
              "release_step": rel.step, "release_exam": (rel.exam or {}).get("token_acc"), "git": git_sha(),
              "arm": a.arm, "args": vars(a), "levels": levels, "units_per_page": sum(levels), "writer_params": n_params,
              "muon_params": opts.n_muon, "adam_params": opts.n_adam, "train_pages": int(len(tr_idx)),
              "pool_pages": int(len(pages)), "train_source": a.train_source, "eval_pages": int(len(eval_pages)),
              "body": body.tag if body is not None else (cache.tag if cache else None), "device": str(device),
              "amp": amp, "torch": torch.__version__, "dry_run": bool(a.dry_run_label)}
    with open(out / "results.jsonl", "a") as f:
        f.write(json.dumps(header, default=str) + "\n")
    print(label + f"release {rel.name} sha256 {rel.sha256} step {rel.step}; arm {a.arm}; writer {n_params:,} params "
          f"({opts.n_muon} in Muon, {opts.n_adam} in AdamW); train pages {len(tr_idx)} of pool {len(pages)}; "
          f"eval pages {len(eval_pages)}; device {device} amp {amp}; cache {a.cache_dir or 'none'}", flush=True)
    if a.train_source == "eval":
        print(label + "WARNING: training on the held-out eval pages (--train-source eval): dry runs only, never a result", flush=True)
    writer.train()
    hist = {"loss": [], "acc": [], "gnorm": []}
    step = 0
    t_log = time.time()
    n_log = 0

    def log_train():
        nonlocal t_log, n_log
        row = {"kind": "train", "t": time.strftime("%Y-%m-%d %H:%M:%S"), "step": step, "loss": float(np.mean(hist["loss"])),
               "acc": float(np.mean(hist["acc"])), "gnorm": float(np.mean(hist["gnorm"])),
               "lr": opts.adam.param_groups[0]["lr"], "muon_lr": opts.muon.param_groups[0]["lr"] if opts.muon else None,
               "wall": time.time() - t_start, "steps_per_s": n_log / max(time.time() - t_log, 1e-6),
               "pages_per_s": n_log * a.batch / max(time.time() - t_log, 1e-6)}
        if hist.get("loss_span") and any(x is not None for x in hist["loss_span"]):
            row["loss_span"] = float(np.mean([x for x in hist["loss_span"] if x is not None]))
            row["acc_span"] = float(np.mean([x for x in hist["acc_span"] if x is not None]))
        with open(out / "results.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print(label + f"step {step} loss {row['loss']:.4f} acc {row['acc']:.4f}"
              + (f" loss_span {row['loss_span']:.4f} acc_span {row['acc_span']:.4f}" if "loss_span" in row else "")
              + f" gnorm {row['gnorm']:.2f} lr {row['lr']:.2e} {row['steps_per_s']:.2f} steps/s wall {row['wall']:.0f}s", flush=True)
        hist.update({"loss": [], "acc": [], "gnorm": [], "loss_span": [], "acc_span": []})
        t_log, n_log = time.time(), 0

    def do_eval():
        nonlocal step
        t0 = time.time()
        e = tr.evaluate(eval_pages, eval_langs, within, a.eval_seed, a.batch, repair_fn=repair_fn, g0_tau=a.g0_threshold)
        e["step"] = step
        row = {"kind": "eval", "t": time.strftime("%Y-%m-%d %H:%M:%S"), "step": step, "wall": time.time() - t_start,
               "eval_seconds": time.time() - t0, **public_eval(e)}
        with open(out / "results.jsonl", "a") as f:
            f.write(json.dumps(row, default=str) + "\n")
        print(label + f"eval step {step}: A_writer {row['A_writer']:.2f} A1 {row['A1']:.2f} A2 {row['A2']:.2f} "
                      f"A1_repaired {row['A1_repaired']:.2f} (percent tokens right); exact writer {row['exact_writer']}/{row['pages']} "
                      f"A1 {row['exact_A1']}/{row['pages']}; per level acc " + " ".join(f"{x:.2f}" for x in row["per_level_acc"])
                      + f"; {row['eval_seconds']:.0f}s", flush=True)
        torch.save({"writer": writer.state_dict(), "step": step, "levels": levels, "arm": a.arm,
                    "width": a.width, "layers": a.layers, "heads": a.heads, "release": rel.name, "sha256": rel.sha256}, out / "ckpt.tmp")
        os.replace(out / "ckpt.tmp", out / "ckpt.pt")
        tmp = out / "last_readouts.tmp"
        torch.save(e["readouts"], tmp)
        os.replace(tmp, out / "last_readouts.pt")
        return e

    hist["loss_span"], hist["acc_span"] = [], []
    evals: list[dict] = []
    while step < a.steps:
        lr = lr_at(step, a.warmup, a.lr, a.lr_floor, a.steps)
        mlr = None
        if a.muon_lr:
            mlr = lr_at(step, a.warmup, a.muon_lr, a.muon_lr / 10, a.steps)
        opts.set_lr(lr, mlr)
        picked = items.sample(a.batch, rng)
        page_idx = [int(tr_idx[p]) for p, _ in picked]
        seed = picked[0][1]
        m = tr.step(pages[page_idx], page_idx, seed, [tr.namespace(p) for p in page_idx], scale=1.0 / a.grad_accum)
        hist["loss"].append(m["loss"])
        hist["acc"].append(m["acc_all"])
        hist["loss_span"].append(m["loss_span"])
        hist["acc_span"].append(m["acc_span"])
        step += 1
        n_log += 1
        if step % a.grad_accum == 0:
            hist["gnorm"].append(tr.apply())
        if step % a.log_every == 0:
            log_train()
        if a.eval_every and step % a.eval_every == 0:
            evals.append(do_eval())
    if not evals or evals[-1]["step"] != step:
        evals.append(do_eval())
    final = evals[-1]
    print(label + f"done: {step} steps in {time.time() - t_start:.0f} s; results in {out / 'results.jsonl'}", flush=True)
    return final


if __name__ == "__main__":
    run(parse_args())
