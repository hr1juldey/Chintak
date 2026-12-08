"""Probe P1: how does a text body take "codes so far"? (8 December 2026)

The first test INSIDE the system. The frozen body reads the page around a hole (its own fill-in-the-middle
layout: prefix, suffix, middle) and, inside the hole, the codebook's own knowledge of the levels before k.
It answers with the codes of level k for the units that touch the hole. The body writes no text here; its
text layer is not used.

Two ways of handing over "codes so far" (the owner's order, 8 December: try both):
  soft   NCM's way: inside the hole the body's input vectors are a learned projection of the cumulative
         latent after levels 1..k-1, the input their generator gets (reference quant.py:702-714)
  text   the body's own way: inside the hole stand the tokens the codebook's readout decodes from that latent

Taught: LoRA on the body (rank 64 by default, the owner's fixed rank), the head (one linear layer over the
codebook and a bias a level) and, the soft way, the projection. Clean lessons only: the disturbances belong
to the data pipeline. A lesson is a page, a level and a hole of --hole-size tokens anywhere.
Judged on pages never taught, every level, the true codes of the levels before given (teacher forcing):
codes right among the units that touch a fixed hole, against the most frequent code of each level (a floor).

    HF_HUB_OFFLINE=1 uv run python scripts/writer_exp/p1_codes.py --way soft --release runs/exports/codebook/v2.0 \\
        --out runs/prep/p1_soft.json --out-dir runs/p1_soft

Writes <out> (everything), <out-dir>/results.jsonl (a header line, a train line every --log-every steps, an
eval line a judging) and <out-dir>/adapter.pt (the adapters, the head and the projection).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.writer_exp import body as B                # noqa: E402
from scripts.writer_exp import data as DT               # noqa: E402
from scripts.writer_exp import release as R             # noqa: E402
from scripts.writer_exp import targets as TG            # noqa: E402
from scripts.writer_exp.body import autocast_ctx        # noqa: E402
from scripts.writer_exp.t1_think import lr_at           # noqa: E402
from src.lora import LoRALinear, inject_lora, lora_state_dict, load_adapter  # noqa: E402
from src.tracking import study_run                      # noqa: E402

WAYS = ("soft", "text")
BAND_SPLIT = 31                  # the decoder's error budget was measured in levels 1 to 31 and 32 to 48


def hole_span(page_len: int, size: int, rng: random.Random) -> DT.Span:
    """A hole of `size` tokens anywhere in the page."""
    a = rng.randint(0, page_len - size)
    return DT.Span(a, a + size)


def unit_rows(level_len: int, page_len: int, span: DT.Span) -> tuple[np.ndarray, np.ndarray]:
    """(units, places): the units of a level of `level_len` units that touch the span, and for each the last
    token of its range inside the span, counted from the span's start. Unit j covers the page's tokens
    [j*page_len/level_len, (j+1)*page_len/level_len) (data.unit_overlaps)."""
    j = np.arange(level_len)
    lo, hi = j * page_len // level_len, (j + 1) * page_len // level_len
    hit = (lo < span.b) & (hi > span.a)
    return j[hit], np.minimum(hi[hit] - 1, span.b - 1) - span.a


def split_by_language(langs: list, n_teach: int) -> tuple[list, list]:
    """The first `n_teach` pages of every language teach, the rest judge."""
    seen, teach, judge = {}, [], []
    for i, g in enumerate(langs):
        seen[g] = seen.get(g, 0) + 1
        (teach if seen[g] <= n_teach else judge).append(i)
    return teach, judge


class CodeHead(nn.Module):
    """One linear layer over the codebook and a bias a level (the released NCM's shared head)."""

    def __init__(self, d: int, n_codes: int, n_levels: int):
        super().__init__()
        self.n_codes = int(n_codes)
        self.w = nn.Linear(d, n_codes, bias=False)
        self.bias = nn.Parameter(torch.zeros(int(n_levels), int(n_codes)))

    def forward(self, h: torch.Tensor, k: int) -> torch.Tensor:
        return F.linear(h.to(self.w.weight.dtype), self.w.weight) + self.bias[k]   # the head's own precision, with or without autocast


class SoftIn(nn.Module):
    """The cumulative latent (the codebook's width) into the body's width."""

    def __init__(self, e: int, d: int):
        super().__init__()
        self.proj = nn.Linear(int(e), int(d))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.proj(z)


def cum_latent(vq, codes: list, k: int) -> torch.Tensor:
    """[B, ctx, E]: the sum of the codes of levels 0..k-1 at page resolution, zeros for k = 0. The loop is
    the reference generator's own (targets.level_inputs_from_codes without the pooling)."""
    dev = codes[0].device
    z = torch.zeros(codes[0].shape[0], int(vq.levels[-1]), int(vq.embed_dim), device=dev)
    for i in range(k):
        z, _ = vq.get_next_autoregressive_input(i, z, vq.embeddings[i](codes[i]))
    return z


def encode_bank(rel, pages: np.ndarray, device, amp: bool, batch: int = 8) -> torch.Tensor:
    """[N, sum(levels)] the codebook's own codes of every page, teacher codes (targets.teacher_codes)."""
    out = []
    for s in range(0, len(pages), batch):
        x = torch.from_numpy(np.asarray(pages[s:s + batch], dtype=np.int64)).to(device)
        with autocast_ctx(device, amp):
            idx, _ = TG.teacher_codes(rel.model, x)
        out.append(idx)
    return torch.cat(out)


def majority_codes(bank: torch.Tensor, levels: list, n_codes: int) -> torch.Tensor:
    """[levels] the most frequent code of each level over the bank."""
    return torch.stack([torch.bincount(c.reshape(-1), minlength=int(n_codes)).argmax() for c in TG.split_codes(bank, levels)])


def init_head_bias(head: CodeHead, bank: torch.Tensor, levels: list) -> None:
    """The head's bias a level starts at the log of the level's code frequencies over the bank (the teaching
    pages only). Why: an Adam-trained bias moves at most its learning rate a step, so from zero a few hundred
    steps cannot carry a logit the eight units the frequencies need (P1, 8 December: 4.45 per cent against a
    floor of 55.79 after 270 steps). This way the head starts at the floor and learns the departures from it."""
    with torch.no_grad():
        for k, c in enumerate(TG.split_codes(bank, levels)):
            head.bias[k] = torch.log(c.reshape(-1).bincount(minlength=head.n_codes).float() / c.numel() + 1e-9)


def level_entropy(bank: torch.Tensor, levels: list, n_codes: int) -> torch.Tensor:
    """[levels] the entropy, in nats, of each level's code frequencies over the bank: the loss of a model that
    knows only the frequencies (the same 1e-9 smoothing as the head's start, so a code never seen is finite)."""
    out = []
    for c in TG.split_codes(bank, levels):
        f = c.reshape(-1).bincount(minlength=int(n_codes)).float() / c.numel() + 1e-9
        out.append(-(f * f.log()).sum())
    return torch.stack(out)


def true_code_ce(scores: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """[B, units] minus the log-probability the model gave the true code."""
    logp = torch.log_softmax(scores.float(), -1)
    return -logp.gather(-1, target[..., None])[..., 0]


def nonmajor_hits(pred: torch.Tensor, target: torch.Tensor, top: int) -> tuple[int, int]:
    """(right, units) among the units whose true code is not the level's most frequent one: where the
    frequency floor scores nothing, so what is learned shows."""
    hard = target != int(top)
    return int(((pred == target) & hard).sum()), int(hard.sum())


def body_state(model, soft, way: str, ctx: torch.Tensor, hole: torch.Tensor) -> torch.Tensor:
    """The body's hidden states on [context, hole]. ctx [B, C] ids; hole [B, H] tokens (the text way) or
    [B, H, E] the cumulative latent (the soft way, projected here)."""
    if way == "text":
        ids = torch.cat([ctx, hole], 1)
        return model.base_model(input_ids=ids, attention_mask=torch.ones(ids.shape, device=ids.device)).last_hidden_state
    emb = model.base_model.get_input_embeddings()(ctx)
    emb = torch.cat([emb, soft(hole).to(emb.dtype)], 1)      # the body's own precision, with or without autocast
    return model.base_model(inputs_embeds=emb, attention_mask=torch.ones(emb.shape[:2], device=emb.device)).last_hidden_state


def code_logits(model, head, soft, way: str, ctx: torch.Tensor, hole: torch.Tensor, rows: torch.Tensor, k: int) -> torch.Tensor:
    """[B, units] the head's scores for the units of level k, read at `rows` inside the hole."""
    state = body_state(model, soft, way, ctx, hole)
    return head(state[:, ctx.shape[1] + rows], k)


def lesson_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean cross-entropy over the units of the lesson."""
    return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), target.reshape(-1))


def hole_input(rel, way: str, z: torch.Tensor, span: DT.Span, device, amp: bool) -> torch.Tensor:
    """What stands in the hole for the body: the latent there (soft) or the readout's tokens (text)."""
    if way == "soft":
        return z[:, span.a:span.b]
    with autocast_ctx(device, amp):
        return TG.readout_tokens(rel.model, z[:, span.a:span.b])


def draw_lesson(rel, way: str, markers: DT.Markers, page: np.ndarray, codes: torch.Tensor, span: DT.Span, k: int,
                device, amp: bool) -> dict:
    """The parts of one lesson, everything off the body: the context ids, the hole's input, the units' rows,
    the level and the true codes of those units."""
    levels = [int(x) for x in rel.levels]
    cl = TG.split_codes(codes[None], levels)
    with autocast_ctx(device, amp):
        z = cum_latent(rel.model.vq, cl, k)
    ctx = torch.as_tensor(DT.build_context(page, "span", markers, span=span)[0].astype(np.int64), device=device)[None]
    units, places = unit_rows(levels[k], len(page), span)
    return {"ctx": ctx, "hole": hole_input(rel, way, z, span, device, amp), "rows": torch.as_tensor(places, device=device),
            "k": k, "target": cl[k][:, torch.as_tensor(units, device=device)]}


def accumulate(model, head, soft, way: str, draw, rng: random.Random, count: int, dev, amp: bool) -> float:
    """`count` lessons, one at a time, their losses divided by `count` and back-propagated; the mean loss."""
    run = 0.0
    for _ in range(count):
        parts = draw(rng)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            loss = lesson_loss(code_logits(model, head, soft, way, parts["ctx"], parts["hole"], parts["rows"], parts["k"]),
                               parts["target"])
        (loss / count).backward()
        run += loss.item() / count
    return run


def teach(model, head, soft, way: str, draw, steps: int, accum: int, lr: float, new_lr: float, warmup: int, seed: int,
          dev, amp: bool, log_every: int = 10, clip: float = 1.0, deadline: float | None = None, on_log=None,
          on_half=None) -> dict:
    """`steps` optimizer steps of `accum` lessons: LoRA at `lr`, the head and the projection at `new_lr`
    (the NCM generator's rate), a linear warm-up then a cosine fall to a tenth. `on_half` runs once after
    half the steps. Returns what was done."""
    lora = [p for m in model.modules() if isinstance(m, LoRALinear) for p in m.parameters() if p.requires_grad]
    new = list(head.parameters()) + (list(soft.parameters()) if soft is not None else [])
    opt = torch.optim.AdamW([{"params": lora, "lr": lr}, {"params": new, "lr": new_lr}], weight_decay=0.0, betas=(0.9, 0.95))
    rng = random.Random(seed)
    losses, t0, seen, first_loss, last_loss, done = [], time.time(), 0, None, None, 0
    for step in range(1, steps + 1):
        opt.param_groups[0]["lr"] = lr_at(step, warmup, lr, steps)
        opt.param_groups[1]["lr"] = lr_at(step, warmup, new_lr, steps)
        run = accumulate(model, head, soft, way, draw, rng, accum, dev, amp)
        gn = torch.nn.utils.clip_grad_norm_(lora + new, clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(run)
        seen += accum
        done = step
        at_log = step % log_every == 0 or step == steps
        if at_log:
            last_loss = round(sum(losses) / len(losses), 4)
            first_loss = first_loss if first_loss is not None else last_loss
            losses = []
        if on_log and at_log:
            on_log({"step": step, "loss": last_loss, "grad_norm": round(float(gn), 3), "lessons": seen,
                    "seconds": round(time.time() - t0, 1)})
        if on_half and step == steps // 2:
            on_half()
        if deadline and time.time() > deadline:
            break
    return {"steps": done, "lessons": seen, "seconds": round(time.time() - t0, 1), "loss_first": first_loss,
            "loss_last": last_loss}


def judge_batch(model, head, soft, rel, way: str, ctx: torch.Tensor, codes: list, rows: list, picked: list,
                span: DT.Span, device, amp: bool, top: list) -> tuple:
    """One batch of pages, every level, teacher forcing: the hits, the units, the summed loss of the true
    code, and the hits and units among the units whose true code is not the most frequent, a level."""
    z = torch.zeros(codes[0].shape[0], int(rel.model.vq.levels[-1]), int(rel.model.vq.embed_dim), device=device)
    hits, units, loss, hard_hit, hard_n = (np.zeros(len(codes)) for _ in range(5))
    for k in range(len(codes)):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            scores = code_logits(model, head, soft, way, ctx.expand(codes[0].shape[0], -1),
                                 hole_input(rel, way, z, span, device, amp), rows[k], k)
        tgt = codes[k][:, torch.as_tensor(picked[k][0], device=device)]
        pred = scores.argmax(-1)
        hits[k] = int((pred == tgt).sum())
        units[k] = tgt.numel()
        loss[k] = float(true_code_ce(scores, tgt).sum())
        hard_hit[k], hard_n[k] = nonmajor_hits(pred, tgt, int(top[k]))
        with autocast_ctx(device, amp):
            z, _ = rel.model.vq.get_next_autoregressive_input(k, z, rel.model.vq.embeddings[k](codes[k]))
    return hits, units, loss, hard_hit, hard_n


@torch.no_grad()
def judge_codes(model, head, soft, rel, way: str, pages: np.ndarray, bank: torch.Tensor, markers: DT.Markers,
                span: DT.Span, device, amp: bool, top: list, batch: int = 8) -> dict:
    """Every level, teacher forcing (the true codes of the levels before): the units of each level that
    touch `span` and how many the head gets right on pages never taught; the loss of the true code a level;
    and the same two among the units whose true code is not the level's most frequent (the frequency floor
    scores nothing there). `top` is each level's most frequent code over the teaching pages. Eval mode is left on."""
    model.eval()
    levels = [int(x) for x in rel.levels]
    picked = [unit_rows(L, len(pages[0]), span) for L in levels]
    rows = [torch.as_tensor(p[1], device=device) for p in picked]
    ctx = torch.as_tensor(DT.build_context(pages[0], "span", markers, span=span)[0].astype(np.int64), device=device)[None]
    hits, units, loss, hard_hit, hard_n = (np.zeros(len(levels)) for _ in range(5))
    for s in range(0, len(pages), batch):
        h, u, l, hh, hn = judge_batch(model, head, soft, rel, way, ctx, TG.split_codes(bank[s:s + batch], levels), rows,
                                      picked, span, device, amp, top)
        hits += h
        units += u
        loss += l
        hard_hit += hh
        hard_n += hn
    pct = [round(100.0 * h / max(1.0, u), 2) for h, u in zip(hits, units)]

    def band(lo: int, hi: int, num, den) -> float:
        return round(100.0 * sum(num[lo - 1:hi]) / max(1.0, sum(den[lo - 1:hi])), 2)

    def band_loss(lo: int, hi: int) -> float:
        return round(sum(loss[lo - 1:hi]) / max(1.0, sum(units[lo - 1:hi])), 3)

    return {"level_pct": pct, "level_units": [int(u) for u in units], "hits": hits.tolist(),
            f"levels_1_{BAND_SPLIT}_pct": band(1, BAND_SPLIT, hits, units), f"levels_{BAND_SPLIT + 1}_{len(levels)}_pct": band(BAND_SPLIT + 1, len(levels), hits, units),
            "all_pct": round(100.0 * sum(hits) / max(1.0, sum(units)), 2), "pages": len(pages), "span": [span.a, span.b],
            "level_ce": [round(l / max(1.0, u), 3) for l, u in zip(loss, units)],
            f"level_ce_1_{BAND_SPLIT}": band_loss(1, BAND_SPLIT), f"level_ce_{BAND_SPLIT + 1}_{len(levels)}": band_loss(BAND_SPLIT + 1, len(levels)),
            "nonmajor_level_pct": [round(100.0 * h / max(1.0, n), 2) for h, n in zip(hard_hit, hard_n)],
            "nonmajor_level_units": [int(n) for n in hard_n],
            f"nonmajor_levels_1_{BAND_SPLIT}_pct": band(1, BAND_SPLIT, hard_hit, hard_n),
            f"nonmajor_levels_{BAND_SPLIT + 1}_{len(levels)}_pct": band(BAND_SPLIT + 1, len(levels), hard_hit, hard_n)}


def floor_level(judged: dict, codes: list, picked: list, top: list) -> list:
    """A level: the percent of the judged units whose true code is the most frequent one (a floor to beat)."""
    return [round(100.0 * float((c[:, torch.as_tensor(p[0], device=c.device)] == t).float().mean()), 2)
            for c, p, t in zip(codes, picked, top)]


def show(label: str, name: str, res: dict) -> None:
    gain = f", gain over frequency-only {res['gain_all_nats']} nats" if "gain_all_nats" in res else ""
    print(f"{label}{name}: codes right, levels 1 to {BAND_SPLIT} {res[f'levels_1_{BAND_SPLIT}_pct']}, "
          f"levels {BAND_SPLIT + 1} to 48 {res[f'levels_{BAND_SPLIT + 1}_48_pct']}, all {res['all_pct']}{gain}", flush=True)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--way", choices=WAYS, required=True)
    p.add_argument("--body", default=B.BODY_NAME)
    p.add_argument("--body-dtype", default="bfloat16")
    p.add_argument("--data", default=str(ROOT / "data" / "stack_v2"))
    p.add_argument("--release", required=True)
    p.add_argument("--hole-size", type=int, default=256)
    p.add_argument("--teach-pages", type=int, default=192, help="pages a language taught on")
    p.add_argument("--judge-pages", type=int, default=16, help="pages a language judged on")
    p.add_argument("--steps", type=int, default=625)
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4, help="the adapters' rate")
    p.add_argument("--new-lr", type=float, default=3e-4, help="the head's and the projection's rate")
    p.add_argument("--head-init", choices=("zero", "frequencies"), default="zero",
                   help="the head's bias a level: zeros, or the log of the level's code frequencies on the teaching pages")
    p.add_argument("--judge-only", default="", metavar="ADAPTER",
                   help="a saved adapter.pt: load it, judge once with no teaching, write, stop")
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--r", type=int, default=64)
    p.add_argument("--alpha", type=float, default=128)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--judge-half", action="store_true", help="judge once after half the steps too")
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    p.add_argument("--out-dir", default="")
    p.add_argument("--study", default="smoke")
    p.add_argument("--run-name", default="p1-codes")
    p.add_argument("--dry-run-label", action="store_true")
    p.add_argument("--max-seconds", type=float, default=0.0, help="0 = none; the teaching stops here, the judging runs")
    a = p.parse_args(argv)
    label = "DRY RUN, not a result: " if a.dry_run_label else ""
    t0 = time.time()
    device = torch.device(a.device)
    amp = device.type == "cuda"
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.body)
    markers = DT.markers_from_tokenizer(tok)
    body = B.Body.load(a.body, device=device, dtype=getattr(torch, a.body_dtype))
    model = body.m
    model.config.use_cache = False
    loras = inject_lora(model, a.r, a.alpha, a.dropout)
    n_train = sum(q.numel() for m in loras for q in m.parameters() if q.requires_grad)
    if not n_train:
        raise SystemExit("no adapters were injected: nothing to teach")
    model.to(device)
    if a.grad_ckpt:
        model.base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    rel = R.load_release(a.release, verify_sha=True, device=device)
    levels = [int(x) for x in rel.levels]
    n_codes = int(rel.config["model"]["codes"])
    d_model = model.base_model.get_input_embeddings().embedding_dim
    head = CodeHead(d_model, n_codes, len(levels)).to(device)
    soft = SoftIn(rel.model.vq.embed_dim, d_model).to(device) if a.way == "soft" else None
    pages, langs = DT.eval_pages_array(DT.load_eval_pages(a.data), a.teach_pages + a.judge_pages)
    teach_idx, judge_idx = split_by_language(langs, a.teach_pages)
    bank = encode_bank(rel, pages, device, amp)
    judge_pages = pages[judge_idx]
    if a.head_init == "frequencies":
        init_head_bias(head, bank[teach_idx], levels)
    span = DT.Span((len(pages[0]) - a.hole_size) // 2, (len(pages[0]) + a.hole_size) // 2)

    def draw(rng: random.Random) -> dict:
        i = teach_idx[rng.randrange(len(teach_idx))]
        return draw_lesson(rel, a.way, markers, pages[i], bank[i], hole_span(len(pages[i]), a.hole_size, rng),
                           rng.randrange(len(levels)), device, amp)

    cfg = {"way": a.way, "body": body.tag, "release": rel.name, "sha256": rel.sha256, "levels": levels, "hole_size": a.hole_size,
           "teach_pages": len(teach_idx), "judge_pages": len(judge_idx), "judge_span": [span.a, span.b], "steps": a.steps,
           "accum": a.accum, "lessons_planned": a.steps * a.accum, "lr": a.lr, "new_lr": a.new_lr, "warmup": a.warmup,
           "r": a.r, "alpha": a.alpha, "dropout": a.dropout, "lora_params": n_train, "lora_modules": len(loras),
           "head_params": sum(q.numel() for q in head.parameters()), "soft_params": 0 if soft is None else sum(q.numel() for q in soft.parameters()),
           "seed": a.seed, "grad_ckpt": bool(a.grad_ckpt), "head_init": a.head_init, "judge_only": a.judge_only}
    print(f"{label}way {a.way}; body {cfg['body']}; LoRA {len(loras)} modules, {n_train} parameters; head {cfg['head_params']}, "
          f"projection {cfg['soft_params']}; {len(teach_idx)} pages taught, {len(judge_idx)} judged; hole {a.hole_size}; "
          f"the codes of {len(pages)} pages in {round(time.time() - t0, 1)} s", flush=True)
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

    with study_run(a.study, a.run_name, arm="p1-codes", way=a.way, r=str(a.r), steps=str(a.steps)) as mrun:
        import mlflow
        mlflow.log_params({k: v for k, v in cfg.items() if isinstance(v, (int, float, str)) and not isinstance(v, bool)})

        def logged(name: str, res: dict) -> None:
            evals[name] = {k: v for k, v in res.items() if k != "hits"}
            show(label, name, res)
            flat = {f"{name}_{k}": v for k, v in res.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
            for k, v in enumerate(res["level_pct"]):
                flat[f"{name}_level_{k + 1}"] = v
            mlflow.log_metrics(flat)
            if out_dir:
                with (out_dir / "results.jsonl").open("a") as f:
                    f.write(json.dumps({"kind": "eval", "name": name, **evals[name]}) + "\n")

        def judge() -> dict:
            return judge_codes(model, head, soft, rel, a.way, judge_pages, bank[judge_idx], markers, span, device, amp, top_list)

        def at_half() -> None:
            logged("half", judge())
            model.train()

        top_list = majority_codes(bank[teach_idx], levels, n_codes).tolist()
        model.train()
        deadline = time.time() + a.max_seconds if a.max_seconds > 0 else None
        if a.judge_only:
            saved = torch.load(a.judge_only, map_location=device, weights_only=False)
            n_loaded = load_adapter(model, saved["sd"])
            head.load_state_dict(saved["head"])
            if soft is not None and saved.get("soft") is not None:
                soft.load_state_dict(saved["soft"])
            print(f"{label}loaded {a.judge_only}: {n_loaded} adapter tensors, the head"
                  f"{' and the projection' if soft is not None else ''}; taught before: {saved.get('teach')}", flush=True)
            done = {"steps": 0, "lessons": 0, "seconds": 0.0, "loss_first": None, "loss_last": None}
        else:
            done = teach(model, head, soft, a.way, draw, a.steps, a.accum, a.lr, a.new_lr, a.warmup, a.seed, device, amp,
                         a.log_every, deadline=deadline, on_log=on_log, on_half=at_half if a.judge_half else None)
        final = judge()
        picked = [unit_rows(L, len(pages[0]), span) for L in levels]
        final["majority_level_pct"] = floor_level(final, TG.split_codes(bank[judge_idx], levels), picked, top_list)
        final["level_entropy"] = [round(float(h), 3) for h in level_entropy(bank[teach_idx], levels, n_codes)]
        final["gain_level_nats"] = [round(final["level_entropy"][k] - final["level_ce"][k], 3) for k in range(len(levels))]
        gains = final["gain_level_nats"]

        def mean_gain(lo: int, hi: int) -> float:
            return round(sum(gains[lo - 1:hi]) / (hi - lo + 1), 3)

        final[f"gain_levels_1_{BAND_SPLIT}_nats"] = mean_gain(1, BAND_SPLIT)
        final[f"gain_levels_{BAND_SPLIT + 1}_{len(levels)}_nats"] = mean_gain(BAND_SPLIT + 1, len(levels))
        final["gain_all_nats"] = mean_gain(1, len(levels))
        weights = final["level_units"]

        def floor_band(lo: int, hi: int) -> float:
            return round(sum(weights[k] * final["majority_level_pct"][k] for k in range(lo - 1, hi)) / max(1.0, sum(weights[lo - 1:hi])), 2)

        final["majority_levels_1_31_pct"] = floor_band(1, BAND_SPLIT)
        final["majority_levels_32_48_pct"] = floor_band(BAND_SPLIT + 1, len(levels))
        logged("final", final)
        print(f"{label}floor (the most frequent code a level): levels 1 to {BAND_SPLIT} {final['majority_levels_1_31_pct']}, "
              f"levels {BAND_SPLIT + 1} to 48 {final['majority_levels_32_48_pct']}", flush=True)
        print(f"{label}loss of the true code: levels 1 to {BAND_SPLIT} {final[f'level_ce_1_{BAND_SPLIT}']} against frequency-only "
              f"{round(sum(final['level_entropy'][:BAND_SPLIT]) / BAND_SPLIT, 3)}; levels {BAND_SPLIT + 1} to 48 "
              f"{final[f'level_ce_{BAND_SPLIT + 1}_{len(levels)}']} against {round(sum(final['level_entropy'][BAND_SPLIT:]) / (len(levels) - BAND_SPLIT), 3)}",
              flush=True)
        print(f"{label}right where the most frequent code is wrong: levels 1 to {BAND_SPLIT} "
              f"{final[f'nonmajor_levels_1_{BAND_SPLIT}_pct']} %, levels {BAND_SPLIT + 1} to 48 "
              f"{final[f'nonmajor_levels_{BAND_SPLIT + 1}_{len(levels)}_pct']} %", flush=True)
        mlflow.log_metrics({"train_seconds": done["seconds"], "loss_first": done["loss_first"] or 0.0, "loss_last": done["loss_last"] or 0.0})
        if out_dir:
            torch.save({"head": head.state_dict(), "sd": lora_state_dict(model), "cfg": {"r": a.r, "alpha": a.alpha, "way": a.way},
                        "soft": soft.state_dict() if soft is not None else None, "teach": done}, out_dir / "adapter.pt")
    out = {**cfg, "teach": done, "train_log": train_log, "evals": evals, "seconds": round(time.time() - t0, 1), "dry_run": bool(a.dry_run_label),
           "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == "cuda" else 0.0}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"{label}teaching: {done['lessons']} lessons in {done['seconds']} s, loss {done['loss_first']} to {done['loss_last']}; "
          f"wrote {a.out} in {out['seconds']} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
