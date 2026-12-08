"""Arm THINK-FIRST, test T1: the body writes a hole inward, taught with LoRA only (8 December 2026).

The owner's road B in its smallest form. The frozen body reads the page with a hole (its own fill-in-the-middle
layout: prefix, suffix, middle) and then writes the hole token by token, each token going back through the body
with its memory: the think loop, with the length given (the stop is taught, not judged). Teaching: LoRA on the
body, the loss on the hole's true tokens and a stop token only. The hole's text never stands in the context.

Judged on the pages it saw and on new pages, in the owner's order:
  codes   the codebook's codes of the page with the draft in the hole against the codes of the true page, a
          level (the units that touch the hole), then the whole frame                    (--release)
  text    the tokens the draft got right, then the readout of the draft's codes           (--release)

Step 0 is the stock row on the same pages: the adapters start at zero, so the body is the stock body until the
first step.

    HF_HUB_OFFLINE=1 uv run python scripts/writer_exp/t1_think.py --steps 300 --accum 4 --train-pages 32 \\
        --release runs/exports/codebook/v2.0 --out runs/prep/t1_think.json --out-dir runs/t1_think

Writes <out> (everything), <out-dir>/results.jsonl (a header line, a train line every --log-every steps, an
eval line an evaluation) and <out-dir>/adapter.pt. Nothing here touches the codebook run folder.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.writer_exp import body as B                # noqa: E402
from scripts.writer_exp import data as DT               # noqa: E402
from scripts.writer_exp import g3_stock_baseline as G3  # noqa: E402
from scripts.writer_exp import release as R             # noqa: E402
from scripts.writer_exp import targets as TG            # noqa: E402
from scripts.writer_exp.body import autocast_ctx        # noqa: E402
from src.lora import LoRALinear, inject_lora, lora_state_dict  # noqa: E402
from src.tracking import study_run                       # noqa: E402

STOP_TOKEN = "<|endoftext|>"     # this tokenizer has no fim_end (checked 8 December): the document end is the stop
BAND_SPLIT = 31                  # the decoder's error budget was measured in levels 1 to 31 and 32 to 48


def lesson(page: np.ndarray, span: DT.Span, markers: DT.Markers, stop_id: int) -> tuple[np.ndarray, int, int]:
    """(ids, first, n): the page with the hole in the body's fill-in-the-middle layout, then the hole's true
    tokens, then the stop. `first` is the place whose answer is the hole's first token (the middle marker); n
    answers are scored: the hole's tokens and the stop. The hole's text stands after the middle marker only."""
    ctx, _ = DT.build_context(page, "span", markers, span=span)
    hole = np.asarray(page[span.a:span.b], dtype=np.int64)
    ids = np.concatenate([ctx.astype(np.int64), hole, [stop_id]])
    return ids, len(ctx) - 1, len(hole) + 1


def hole_loss(model, ids: torch.Tensor, first: int, n: int) -> torch.Tensor:
    """The mean cross-entropy of the n answers that start at `first` (the place `first` answers the token after
    it): the body on the whole lesson once, its own output layer on those rows only."""
    state = model.base_model(input_ids=ids[None], attention_mask=torch.ones_like(ids)[None]).last_hidden_state
    return F.cross_entropy(model.lm_head(state[0, first:first + n]).float(), ids[first + 1:first + 1 + n])


def draft_page(page: np.ndarray, span: DT.Span, written: list) -> np.ndarray:
    """The page with the draft in the hole. A draft must fill the hole; a longer one is cut to it."""
    d = [int(t) for t in written[:span.len]]
    if len(d) < span.len:
        raise ValueError(f"the draft has {len(d)} tokens, the hole {span.len}")
    return np.concatenate([np.asarray(page[:span.a], dtype=np.int64), np.asarray(d, dtype=np.int64),
                           np.asarray(page[span.b:], dtype=np.int64)])


def level_hits(draft: torch.Tensor, truth: torch.Tensor, levels: list, span: DT.Span, page_len: int) -> tuple[list, list]:
    """Per level: the units that touch the hole and are right in the draft, and the units that touch the hole.
    A unit is right only when the draft's code equals the true code there."""
    touches = DT.unit_overlaps(span, levels, page_len)
    same = (draft == truth) & touches[None]
    hits, units, o = [], [], 0
    for L in levels:
        hits.append(int(same[:, o:o + int(L)].sum()))
        units.append(int(touches[o:o + int(L)].sum()) * draft.shape[0])
        o += int(L)
    return hits, units


def lr_at(step: int, warmup: int, lr: float, steps: int) -> float:
    """Linear warm-up, then a cosine fall to a tenth of the learning rate."""
    if step <= warmup:
        return lr * step / max(1, warmup)
    p = (step - warmup) / max(1, steps - warmup)
    return lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, p))))


def draft_row(base, page: np.ndarray, lang: str, markers: DT.Markers, span: DT.Span, i: int, size: int) -> dict:
    """One hole written by the body as it now is (greedy, a pass a token), with the draft kept."""
    ctx = torch.as_tensor(DT.build_context(page, "span", markers, span=span)[0][None], dtype=torch.long,
                          device=next(base.parameters()).device)
    written, t_read, t_write = G3.greedy_hole(base, ctx, span.len)
    truth = page[span.a:span.b]
    return {"lang": lang, "page": i, "size": size, "span": [span.a, span.b], "read_s": round(t_read, 4),
            "write_s": round(t_write, 4), "body_passes": int(ctx.shape[1] + span.len),
            **G3.score_hole(written, truth), "forced": G3.score_hole(G3.forced_hole(base, ctx, truth), truth),
            "written": [int(t) for t in written]}


def write_holes(base, pages: np.ndarray, langs: list, markers: DT.Markers, jobs: list, seed: int) -> list:
    """jobs: [(page index, hole size)]; one hole a job, at the page's seeded place for that size."""
    rows = []
    for i, size in jobs:
        page = np.asarray(pages[i], dtype=np.int64)
        span = G3.fixed_span(len(page), size, DT.seeded_rng(i, seed))
        rows.append(draft_row(base, page, langs[i], markers, span, i, size))
    return rows


def codes_rulers(rel, rows: list, pages: np.ndarray, device, amp: bool, batch: int = 8) -> dict:
    """The codebook's rulers on the drafts: the codes of the page with the draft in the hole against the true
    page's codes, a level (the units that touch the hole) and the whole frame, then the readout of the draft's
    codes against the true page."""
    levels = [int(x) for x in rel.levels]
    spans = [DT.Span(*r["span"]) for r in rows]
    draft = torch.from_numpy(np.stack([draft_page(np.asarray(pages[r["page"]]), s, r["written"]) for r, s in zip(rows, spans)]))
    truth = torch.from_numpy(np.stack([np.asarray(pages[r["page"]], dtype=np.int64) for r in rows]))
    d_codes, t_codes, readout = [], [], []
    for s in range(0, draft.shape[0], batch):
        with autocast_ctx(device, amp):
            di, _ = TG.teacher_codes(rel.model, draft[s:s + batch].to(device))
            ti, _ = TG.teacher_codes(rel.model, truth[s:s + batch].to(device))
            readout.append(TG.readout_tokens(rel.model, rel.model.vq.idx_to_z_q(di)).cpu())
        d_codes.append(di.cpu())
        t_codes.append(ti.cpu())
    d_all, t_all = torch.cat(d_codes), torch.cat(t_codes)
    hits, units, same = [0] * len(levels), [0] * len(levels), 0
    for j, s in enumerate(spans):
        h, u = level_hits(d_all[j:j + 1], t_all[j:j + 1], levels, s, draft.shape[1])
        hits = [x + y for x, y in zip(hits, h)]
        units = [x + y for x, y in zip(units, u)]
        same += int((d_all[j] == t_all[j]).sum())
    eq = torch.cat(readout) == truth
    hole_right = sum(int(eq[j, s.a:s.b].sum()) for j, s in enumerate(spans))
    hole_tokens = sum(s.len for s in spans)

    def band(lo: int, hi: int) -> float:
        return round(100.0 * sum(hits[lo - 1:hi]) / max(1, sum(units[lo - 1:hi])), 2)

    return {f"levels_1_{BAND_SPLIT}_pct": band(1, BAND_SPLIT), f"levels_{BAND_SPLIT + 1}_{len(levels)}_pct": band(BAND_SPLIT + 1, len(levels)),
            "frame_pct": round(100.0 * same / max(1, t_all.numel()), 3),
            "level_pct": [round(100.0 * h / max(1, u), 2) for h, u in zip(hits, units)], "level_units": units,
            "decoded_hole_token_acc": round(100.0 * hole_right / max(1, hole_tokens), 3),
            "decoded_page_token_acc": round(100.0 * int(eq.sum()) / max(1, eq.numel()), 3),
            "decoded_pages_exact": int(eq.all(1).sum()), "pages": len(rows)}


def accumulate(model, lessons: list, order: list, rng: random.Random, count: int, dev, amp: bool) -> tuple[float, list]:
    """`count` lessons, one at a time, their losses divided by `count` and back-propagated; the unused order is
    returned (it restarts, shuffled, when used up)."""
    run = 0.0
    for _ in range(count):
        if not order:
            order = list(range(len(lessons)))
            rng.shuffle(order)
        ids, first, n = lessons[order.pop()]
        t = torch.as_tensor(ids, device=dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            loss = hole_loss(model, t, first, n)
        (loss / count).backward()
        run += loss.item() / count
    return run, order


def teach(model, lessons: list, steps: int, accum: int, lr: float, warmup: int, seed: int, dev, amp: bool,
          log_every: int = 10, clip: float = 1.0, deadline: float | None = None, on_log=None) -> dict:
    """LoRA on the body: `steps` optimizer steps, each `accum` lessons. A lesson is a page. Returns what was
    done: steps, lessons, seconds, the first and the last logged loss."""
    params = [p for m in model.modules() if isinstance(m, LoRALinear) for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, betas=(0.9, 0.95))
    rng, order, losses, t0, seen, first_loss, last_loss = random.Random(seed), [], [], time.time(), 0, None, None
    done = 0
    for step in range(1, steps + 1):
        opt.param_groups[0]["lr"] = lr_at(step, warmup, lr, steps)
        run, order = accumulate(model, lessons, order, rng, accum, dev, amp)
        gn = torch.nn.utils.clip_grad_norm_(params, clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(run)
        seen += accum
        done = step
        at_log = step % log_every == 0 or step == steps
        if at_log:
            last_loss = round(sum(losses) / len(losses), 4)
            first_loss = first_loss if first_loss is not None else last_loss
        if on_log and at_log:
            on_log({"step": step, "loss": last_loss, "grad_norm": round(float(gn), 3), "lessons": seen,
                    "seconds": round(time.time() - t0, 1)})
        if at_log:
            losses = []
        if deadline and time.time() > deadline:
            break
    return {"steps": done, "lessons": seen, "seconds": round(time.time() - t0, 1), "loss_first": first_loss,
            "loss_last": last_loss}


def judge(base, rel, pages: np.ndarray, langs: list, markers: DT.Markers, jobs: list, seed: int, device, amp: bool) -> dict:
    """The drafts of the jobs, with the text rulers (g3's own summary) and, with a release, the code rulers."""
    rows = write_holes(base, pages, langs, markers, jobs, seed)
    out = {"text": G3.finish(rows), "rows": [{k: v for k, v in r.items() if k != "written"} for r in rows],
           "drafts": [r["written"] for r in rows]}
    if rel is not None:
        out["codes"] = codes_rulers(rel, rows, pages, device, amp)
    return out


def show(label: str, name: str, res: dict) -> None:
    t = res["text"]
    line = (f"{label}{name}: holes {t['pages']}, draft tokens right {t['token_acc']} percent, holes exact "
            f"{t['exact_spans']} of {t['pages']}, forced right {t['forced_token_acc']}")
    if "codes" in res:
        c = res["codes"]
        line += (f"; codes right: levels 1 to {BAND_SPLIT} {c[f'levels_1_{BAND_SPLIT}_pct']}, levels {BAND_SPLIT + 1} to 48 "
                 f"{c[f'levels_{BAND_SPLIT + 1}_48_pct']}, whole frame {c['frame_pct']}; decoded hole right "
                 f"{c['decoded_hole_token_acc']}")
    print(line, flush=True)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--body", default=B.BODY_NAME)
    p.add_argument("--body-dtype", default="bfloat16")
    p.add_argument("--data", default=str(ROOT / "data" / "stack_v2"))
    p.add_argument("--release", default="", help="the codebook release, for the code rulers; empty skips them")
    p.add_argument("--train-pages", type=int, default=32)
    p.add_argument("--hole-size", type=int, default=64, help="tokens; the hole every lesson carries")
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--accum", type=int, default=4, help="lessons an optimizer step")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--r", type=int, default=16)
    p.add_argument("--alpha", type=float, default=32)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-pages", type=int, default=10, help="new pages a language")
    p.add_argument("--eval-sizes", default="64,256", help="hole sizes on the new pages, comma separated")
    p.add_argument("--eval-seed", type=int, default=12345, help="the referee's default: the same places")
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    p.add_argument("--out-dir", default="", help="adapter.pt and results.jsonl; empty = none")
    p.add_argument("--study", default="smoke", help="MLflow study (smoke for dry runs, never train)")
    p.add_argument("--run-name", default="t1-think")
    p.add_argument("--dry-run-label", action="store_true", help="prefix every printed line: a dry run, not a result")
    p.add_argument("--max-seconds", type=float, default=0.0, help="0 = none; the teaching stops here, the judging runs")
    a = p.parse_args(argv)
    label = "DRY RUN, not a result: " if a.dry_run_label else ""
    sizes = [int(x) for x in a.eval_sizes.split(",") if x.strip()]
    t0 = time.time()
    device = torch.device(a.device)
    amp = device.type == "cuda"
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.body)
    markers = DT.markers_from_tokenizer(tok)
    stop_id = tok.convert_tokens_to_ids(STOP_TOKEN)
    if stop_id is None or stop_id < 0:
        raise SystemExit(f"the tokenizer has no {STOP_TOKEN}")
    sep_id = tok.convert_tokens_to_ids("<|file_sep|>")
    body = B.Body.load(a.body, device=device, dtype=getattr(torch, a.body_dtype))
    model = body.m
    model.config.use_cache = False
    loras = inject_lora(model, a.r, a.alpha, a.dropout)
    n_train = sum(q.numel() for m in loras for q in m.parameters() if q.requires_grad)
    if not n_train:
        raise SystemExit("no adapters were injected: nothing to teach")
    model.to(device)                                      # the adapters were built on the processor, after the body moved
    if a.grad_ckpt:
        model.base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    rel = R.load_release(a.release, verify_sha=True, device=device) if a.release else None
    train_pages = DT.stack_pages(a.data, tok, 1024, sep_id, a.train_pages)
    pages, langs = DT.eval_pages_array(DT.load_eval_pages(a.data), a.eval_pages)
    lessons = [lesson(np.asarray(pg, dtype=np.int64), G3.fixed_span(len(pg), a.hole_size, DT.seeded_rng(i, a.seed)), markers, stop_id)
               for i, pg in enumerate(train_pages)]
    seen_jobs = [(i, a.hole_size) for i in range(len(train_pages))]
    new_jobs = [(i, s) for s in sizes for i in range(len(pages))]
    cfg = {"body": body.tag, "train_pages": len(train_pages), "hole_size": a.hole_size, "steps": a.steps, "accum": a.accum,
           "lessons_planned": a.steps * a.accum, "lr": a.lr, "warmup": a.warmup, "r": a.r, "alpha": a.alpha, "dropout": a.dropout,
           "lora_params": n_train, "lora_modules": len(loras), "seed": a.seed, "eval_pages_a_language": a.eval_pages,
           "eval_sizes": sizes, "eval_seed": a.eval_seed, "release": rel.name if rel else "", "sha256": rel.sha256 if rel else "",
           "stop_token": STOP_TOKEN, "stop_id": stop_id, "device": a.device, "grad_ckpt": bool(a.grad_ckpt)}
    print(f"{label}body {cfg['body']}; LoRA {len(loras)} modules, {n_train} parameters; {len(train_pages)} lesson pages, "
          f"hole {a.hole_size}; {len(pages)} new pages; release {cfg['release'] or 'none'}", flush=True)
    out_dir = Path(a.out_dir) if a.out_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "results.jsonl").write_text(json.dumps({"kind": "header", **cfg}) + "\n")
    train_log, evals = [], {}

    def on_log(rec: dict) -> None:
        train_log.append(rec)
        print(f"{label}step {rec['step']}/{a.steps} loss {rec['loss']} grad norm {rec['grad_norm']} "
              f"{rec['lessons']} lessons in {rec['seconds']} s", flush=True)
        if out_dir:
            with (out_dir / "results.jsonl").open("a") as f:
                f.write(json.dumps({"kind": "train", **rec}) + "\n")

    with study_run(a.study, a.run_name, arm="t1-think", hole=str(a.hole_size), steps=str(a.steps)) as mrun:
        import mlflow
        mlflow.log_params({k: v for k, v in cfg.items() if isinstance(v, (int, float, str)) and not isinstance(v, bool)})

        def logged(name: str, when: str, res: dict) -> None:
            evals[f"{when}_{name}"] = {k: v for k, v in res.items() if k != "rows"}
            show(label, name, res)
            flat = {f"{when}_{name}_{k}": v for k, v in res["text"].items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
            for k, v in (res.get("codes") or {}).items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    flat[f"{when}_{name}_{k}"] = v
            mlflow.log_metrics(flat, step=when_steps[when])
            if out_dir:
                with (out_dir / "results.jsonl").open("a") as f:
                    f.write(json.dumps({"kind": "eval", "when": when, "name": name, **evals[f"{when}_{name}"]}) + "\n")

        when_steps = {"stock": 0, "final": a.steps}
        model.eval()
        logged("seen_hole", "stock", judge(model, rel, train_pages, ["train"] * len(train_pages), markers, seen_jobs, a.seed, device, amp))
        logged(f"new_hole_{a.hole_size}", "stock", judge(model, rel, pages, langs, markers, [(i, a.hole_size) for i in range(len(pages))],
                                                    a.eval_seed, device, amp))
        model.train()
        deadline = time.time() + a.max_seconds if a.max_seconds > 0 else None
        done = teach(model, lessons, a.steps, a.accum, a.lr, a.warmup, a.seed, device, amp, a.log_every, deadline=deadline, on_log=on_log)
        model.eval()
        final = judge(model, rel, train_pages, ["train"] * len(train_pages), markers, seen_jobs, a.seed, device, amp)
        logged("seen_hole", "final", final)
        new = judge(model, rel, pages, langs, markers, new_jobs, a.eval_seed, device, amp)
        for s in sizes:
            logged(f"new_hole_{s}", "final", {"text": G3.finish([r for r in new["rows"] if r["size"] == s])})
        evals["new_all_final"] = {k: v for k, v in new.items() if k != "rows"}
        if rel is not None:
            mlflow.log_metrics({f"final_new_all_{k}": v for k, v in new["codes"].items()
                                if isinstance(v, (int, float)) and not isinstance(v, bool)})
        samples = []
        for r, w in zip(new["rows"][:3], new["drafts"][:3]):
            truth = tok.decode(np.asarray(pages[r["page"]], dtype=np.int64)[r["span"][0]:r["span"][1]].tolist())
            samples.append({"lang": r["lang"], "page": r["page"], "size": r["size"], "right": r["right"], "hole_tokens": r["hole_tokens"],
                            "truth": truth[:400], "draft": tok.decode(w)[:400]})
        mlflow.log_metrics({"train_seconds": done["seconds"], "loss_first": done["loss_first"] or 0.0, "loss_last": done["loss_last"] or 0.0})
        mlflow.log_dict(samples, "samples.json")
        if out_dir:
            torch.save({"sd": lora_state_dict(model), "cfg": {"r": a.r, "alpha": a.alpha}, "teach": done}, out_dir / "adapter.pt")
    out = {**cfg, "teach": done, "train_log": train_log, "evals": evals, "samples": samples, "seconds": round(time.time() - t0, 1),
           "dry_run": bool(a.dry_run_label),
           "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == "cuda" else 0.0}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"{label}teaching: {done['lessons']} lessons in {done['seconds']} s, loss {done['loss_first']} to {done['loss_last']}; "
          f"wrote {a.out} in {out['seconds']} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
