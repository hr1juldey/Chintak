"""The stock baseline (owner's order, 8 December 2026): the raw, unchanged body fills the same holes the
writer is trained on, so the cost of what we ADD is seen against what the body already does.

Every evaluation page is the trainer's own (the first --pages a language, the evaluation seed, the page
index gives the span, data.sample_span). The body gets the page with the span removed, in the page's own
fill-in-the-middle layout (prefix, left, suffix, right, middle), and writes the span greedily, one token at
a time, with the page in its memory. Nothing of ours is in the path: no codebook, no head, no training.

Measured a page: seconds to read (the first pass over the context), seconds to write (one pass a token),
body token passes (read plus write: the compute), tokens right in the hole, tokens wrong, the span exact,
and the page after the splice (the truth outside the hole, the body's text inside). Also the teacher-forced
read: the body's own guess at every hole token when the true text stands to its left (one pass): what
greedy writing would score if it never drifted.

    HF_HUB_OFFLINE=1 uv run python scripts/writer_exp/g3_stock_baseline.py --pages 32 --out runs/prep/g3_stock.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.writer_exp import body as B        # noqa: E402
from scripts.writer_exp import data as DT       # noqa: E402


@torch.inference_mode()
def read(base, ctx: torch.Tensor):
    """The first pass: the page with the hole, through the body once. Returns (logits for the first hole token,
    the memory). ctx: [1, T] on the body's device."""
    out = base(input_ids=ctx, use_cache=True)
    return out.logits[0, -1].float(), out.past_key_values


@torch.inference_mode()
def greedy_hole(base, ctx: torch.Tensor, n: int) -> tuple[list, float, float]:
    """(the n tokens the raw body writes, seconds reading, seconds writing). One pass a token."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    logits, past = read(base, ctx)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    out_tokens = []
    for _ in range(n):
        nxt = int(logits.argmax(-1))
        out_tokens.append(nxt)
        if len(out_tokens) == n:
            break
        res = base(input_ids=torch.tensor([[nxt]], device=ctx.device), past_key_values=past, use_cache=True)
        logits = res.logits[0, -1].float()
        past = res.past_key_values
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return out_tokens, t1 - t0, time.perf_counter() - t1


@torch.inference_mode()
def forced_hole(base, ctx: torch.Tensor, truth: np.ndarray) -> list:
    """The body's guess at every hole token when the TRUE hole text stands to its left (teacher forced), one
    pass over the context and the hole."""
    ids = torch.cat([ctx, torch.as_tensor(np.asarray(truth[:-1], dtype=np.int64), device=ctx.device)[None]], 1)
    full = base(input_ids=ids, use_cache=False).logits[0].float()
    first = ctx.shape[1] - 1                      # the middle's position predicts hole token 0; each hole token the next
    return [int(x) for x in full[first:first + len(truth)].argmax(-1)]


def truth_elsewhere(page: np.ndarray, span: DT.Span, written: list) -> int:
    """Of the hole's wrong tokens, how many have their true token somewhere else on the page: the ceiling
    of a pointer that may only copy from the page (the room's proposal, #123 and #125)."""
    outside = set(int(t) for t in np.concatenate([page[:span.a], page[span.b:]]))
    truth = np.asarray(page[span.a:span.b], dtype=np.int64)
    wrong = [j for j in range(len(written)) if written[j] != truth[j]]
    return sum(1 for j in wrong if int(truth[j]) in outside)


def score_hole(written: list, truth: np.ndarray) -> dict:
    """Tokens right and wrong in the hole, the span exact, and the page after the splice."""
    t = np.asarray(truth, dtype=np.int64)
    w = np.asarray(written[:len(t)], dtype=np.int64)
    right = int((w == t).sum())
    return {"hole_tokens": int(len(t)), "right": right, "wrong": int(len(t) - right),
            "hole_acc": 100.0 * right / max(1, len(t)), "exact": bool(len(w) == len(t) and right == len(t))}


def summarize(rows: list) -> dict:
    """Token accuracy over all holes, the per-page accuracy's spread, the exact spans, tokens wrong a page."""
    acc = np.array([r["hole_acc"] for r in rows]) if rows else np.array([0.0])
    tok = sum(r["hole_tokens"] for r in rows)
    return {"pages": len(rows), "hole_tokens": tok, "tokens_right": sum(r["right"] for r in rows),
            "token_acc": round(100.0 * sum(r["right"] for r in rows) / max(1, tok), 3),
            "tokens_wrong": sum(r["wrong"] for r in rows),
            "truth_elsewhere": int(sum(r.get("elsewhere", 0) for r in rows)),
            "truth_elsewhere_pct": round(100.0 * sum(r.get("elsewhere", 0) for r in rows) / max(1, sum(r["wrong"] for r in rows)), 2),
            "wrong_a_page_mean": round(float(np.mean([r["wrong"] for r in rows])), 3) if rows else 0.0,
            "page_acc_mean": round(float(acc.mean()), 3), "page_acc_median": round(float(np.median(acc)), 3),
            "page_acc_p25": round(float(np.percentile(acc, 25)), 3), "page_acc_p75": round(float(np.percentile(acc, 75)), 3),
            "exact_spans": int(sum(r["exact"] for r in rows)), "pages_all_wrong": int((acc == 0).sum()),
            "read_s_mean": round(float(np.mean([r["read_s"] for r in rows])), 4) if rows else 0.0,
            "write_s_mean": round(float(np.mean([r["write_s"] for r in rows])), 4) if rows else 0.0,
            "tokens_a_s_write": round(tok / max(1e-9, sum(r["write_s"] for r in rows)), 2) if rows else 0.0,
            "body_passes": int(sum(r["body_passes"] for r in rows))}


def fixed_span(page_len: int, size: int, rng) -> DT.Span:
    """A hole of exactly `size` tokens at a seeded place, with 64 true tokens kept on both sides."""
    a = int(rng.randrange(64, page_len - size - 64))
    return DT.Span(a, a + size)


def hole_row(base, page: np.ndarray, lang: str, markers: DT.Markers, span: DT.Span, i: int, size: int) -> dict:
    """One hole written by the raw body, timed and scored."""
    ctx = torch.as_tensor(DT.build_context(page, "span", markers, span=span)[0][None], dtype=torch.long,
                          device=next(base.parameters()).device)
    written, t_read, t_write = greedy_hole(base, ctx, span.b - span.a)
    row = {"lang": lang, "page": i, "size": size, "span": [span.a, span.b], "read_s": round(t_read, 4),
           "write_s": round(t_write, 4),           "body_passes": int(ctx.shape[1] + span.b - span.a), "elsewhere": truth_elsewhere(page, span, written),
           **score_hole(written, page[span.a:span.b]),
           "forced": score_hole(forced_hole(base, ctx, page[span.a:span.b]), page[span.a:span.b])}
    print(f"page {i:3d} {lang:6s} hole {row['hole_tokens']:3d} tokens: written right {row['right']:3d} "
          f"forced right {row['forced']['right']:3d}; read {t_read:.3f} s, write {t_write:.3f} s", flush=True)
    return row


def page_rows(base, page: np.ndarray, i: int, lang: str, markers: DT.Markers, seed: int, sizes: list) -> list:
    """The page's holes: one of each size in a sweep, else the trainer's own span (the page index and the seed
    give the place, so the sweep repeats exactly)."""
    rng = DT.seeded_rng(i, seed)
    spans = [(s, fixed_span(len(page), s, rng)) for s in sizes] if sizes else [(0, DT.sample_span(len(page), rng))]
    return [hole_row(base, page, lang, markers, span, i, size) for size, span in spans]


def groups_of(rows: list, sizes: list) -> dict:
    """The rows by language, over all, and in a sweep by size and by size within a language."""
    g: dict = {"all": rows}
    for r in rows:
        g.setdefault(r["lang"], []).append(r)
        if sizes:
            g.setdefault(f"size_{r['size']}", []).append(r)
            g.setdefault(f"size_{r['size']}_{r['lang']}", []).append(r)
    return g


def finish(rows: list) -> dict:
    """A summary with the teacher-forced figures beside the written ones."""
    s = summarize(rows)
    s["forced_token_acc"] = round(100.0 * sum(r["forced"]["right"] for r in rows) / max(1, s["hole_tokens"]), 3)
    s["forced_exact_spans"] = int(sum(r["forced"]["exact"] for r in rows))
    return s


def run(base, pages: np.ndarray, langs: list, markers: DT.Markers, seed: int, sizes: list | None = None) -> dict:
    sizes = sizes or []
    rows = []
    for i, page in enumerate(np.asarray(pages, dtype=np.int64)):
        rows.extend(page_rows(base, page, i, langs[i], markers, seed, sizes))
    out: dict = {"rows": rows}
    for key, rs in groups_of(rows, sizes).items():
        out[key] = finish(rs)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--body", default=B.BODY_NAME)
    p.add_argument("--body-dtype", default="bfloat16")
    p.add_argument("--data", default=str(ROOT / "data" / "stack_v2"))
    p.add_argument("--pages", type=int, default=32, help="held-out pages a language (the trainer's own selection)")
    p.add_argument("--eval-seed", type=int, default=12345, help="the trainer's default: the same spans")
    p.add_argument("--hole-sizes", default="", help="a sweep: hole sizes in tokens, comma separated (16,32,64,128,256); "
                   "one hole of each size a page at a seeded place; empty = the trainer's own spans")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    sizes = [int(x) for x in a.hole_sizes.split(",") if x.strip()]
    t0 = time.time()
    device = torch.device(a.device)
    body = B.Body.load(a.body, device=device, dtype=getattr(torch, a.body_dtype))
    from transformers import AutoTokenizer
    markers = DT.markers_from_tokenizer(AutoTokenizer.from_pretrained(a.body))
    pages, langs = DT.eval_pages_array(DT.load_eval_pages(a.data), a.pages)
    out = run(body.m, pages, langs, markers, a.eval_seed, sizes)
    out.update({"body": body.tag, "dtype": a.body_dtype, "pages_a_language": a.pages, "eval_seed": a.eval_seed,
                "hole_sizes": sizes, "device": a.device, "seconds": round(time.time() - t0, 1)})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    keys = sorted(k for k, v in out.items() if isinstance(v, dict) and k not in ("rows", "all")) + ["all"]
    for lang in sorted(keys, key=lambda k: (k != "all", k)):
        s = out[lang]
        print(f"{lang}: {s['pages']} pages, hole tokens {s['hole_tokens']}, written right {s['token_acc']} percent, "
              f"forced right {s['forced_token_acc']}, spans exact {s['exact_spans']} (forced {s['forced_exact_spans']}), "
              f"wrong a page {s['wrong_a_page_mean']}, page accuracy median {s['page_acc_median']} "
              f"(p25 {s['page_acc_p25']}, p75 {s['page_acc_p75']}), read {s['read_s_mean']} s, write {s['write_s_mean']} s, "
              f"{s['tokens_a_s_write']} tokens a second", flush=True)
    print(f"wrote {a.out} in {out['seconds']} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
