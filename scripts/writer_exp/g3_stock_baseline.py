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
import re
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


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


@torch.inference_mode()
def _decode(base, ctx: torch.Tensor, n: int, temperature: float, top_p: float, gen) -> dict:
    """One try: read the page once, then write n tokens, a pass a token. Greedy at temperature 0; else sampled
    from the softmax at that temperature, cut to the top `top_p` mass. Returns the tokens, the mean
    log-probability the body gave the tokens it wrote, and the seconds reading and writing."""
    _sync()
    t0 = time.perf_counter()
    logits, past = read(base, ctx)
    _sync()
    t1 = time.perf_counter()
    out_tokens, logp = [], 0.0
    for _ in range(n):
        if temperature > 0:
            probs = torch.softmax(logits / temperature, -1)
            sp, si = torch.sort(probs, descending=True)
            keep = (sp.cumsum(-1) - sp) <= top_p                # the tokens whose share comes before the cut
            nxt = int(si[keep][torch.multinomial(sp[keep] / sp[keep].sum(), 1, generator=gen)])
        else:
            nxt = int(logits.argmax(-1))
        logp += float(torch.log_softmax(logits, -1)[nxt])
        out_tokens.append(nxt)
        if len(out_tokens) == n:
            break
        res = base(input_ids=torch.tensor([[nxt]], device=ctx.device), past_key_values=past, use_cache=True)
        logits = res.logits[0, -1].float()
        past = res.past_key_values
    _sync()
    return {"tokens": out_tokens, "logp": logp / max(1, n), "read_s": t1 - t0, "write_s": time.perf_counter() - t1}


def greedy_hole(base, ctx: torch.Tensor, n: int) -> tuple[list, float, float]:
    """(the n tokens the raw body writes, seconds reading, seconds writing). One pass a token."""
    t = _decode(base, ctx, n, 0.0, 1.0, None)
    return t["tokens"], t["read_s"], t["write_s"]


def mean_logprob_pick(tries: list) -> int:
    """The try the body itself was most sure of: the highest mean log-probability."""
    return max(range(len(tries)), key=lambda i: tries[i]["logp"])


def agreement_pick(tokens: list) -> int:
    """The try that agrees most with the others, token for token: a judge that has not seen the answer."""
    a = np.asarray(tokens, dtype=np.int64)
    if a.ndim != 2:
        return 0
    agree = (a[:, None, :] == a[None, :, :]).mean(-1).sum(1)
    return int(agree.argmax())


def lottery(base, ctx: torch.Tensor, truth: np.ndarray, samples: int, temperature: float, top_p: float, seed: int) -> dict:
    """`samples` tries for one hole, and three ways of keeping one: any (what a perfect judge could reach),
    the body's own confidence, and agreement among the tries."""
    tries = [_decode(base, ctx, len(truth), temperature, top_p, torch.Generator(device=ctx.device).manual_seed(seed + s))
             for s in range(samples)]
    scores = [score_hole(t["tokens"], truth) for t in tries]
    lp, ag = mean_logprob_pick(tries), agreement_pick([t["tokens"] for t in tries])
    return {"best_exact": any(s["exact"] for s in scores), "best_acc": max(s["hole_acc"] for s in scores),
            "logp_exact": scores[lp]["exact"], "logp_acc": scores[lp]["hole_acc"],
            "agree_exact": scores[ag]["exact"], "agree_acc": scores[ag]["hole_acc"],
            "lottery_s": round(sum(t["write_s"] for t in tries), 3)}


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


C_RUST_WORDS = frozenset("""auto break case char const continue default do double else enum extern float for goto if inline int long
register restrict return short signed sizeof static struct switch typedef union unsigned void volatile while NULL bool true false
fn impl let mut pub crate mod use match trait type where unsafe ref move as dyn box vec println format u8 u16 u32 u64 u128 usize
i8 i16 i32 i64 i128 isize f32 f64 f128 str String Vec Option Some None Result Ok Err Self""".split())

CLASSES: dict[str, np.ndarray | None] = {"word": None, "space": None}     # set by main from the body's tokenizer


def token_classes(tok) -> tuple[np.ndarray, np.ndarray]:
    """(word, space) over the vocabulary: a token that is a piece of a name (letters, digits or underscore, the
    languages' keywords excluded), and a token that is whitespace only."""
    import keyword
    words = set(keyword.kwlist) | set(getattr(keyword, "softkwlist", ())) | C_RUST_WORDS
    n = max(int(tok.vocab_size), 1 + max(tok.get_added_vocab().values(), default=-1))     # the markers sit above the base vocabulary
    word = np.zeros(n, dtype=bool)
    space = np.zeros(n, dtype=bool)
    for i, t in enumerate(tok.convert_ids_to_tokens(list(range(int(tok.vocab_size))))):
        s = t.replace("Ġ", "").replace("Ċ", "")
        space[i] = t.strip("ĠĊ") == "" and s != t
        word[i] = bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", s)) and s not in words
    return word, space


def split_wrong(page: np.ndarray, span: DT.Span, written: list, word: np.ndarray, space: np.ndarray) -> dict:
    """Of the hole's wrong tokens: how many are pieces of names, how many whitespace, and how many of the name
    pieces have their true piece somewhere else on the page: the size of a pointer over names."""
    outside = set(int(t) for t in np.concatenate([page[:span.a], page[span.b:]]))
    truth = np.asarray(page[span.a:span.b], dtype=np.int64)
    wrong = [int(truth[j]) for j in range(len(written)) if written[j] != truth[j]]
    names = [t for t in wrong if t < len(word) and word[t]]
    return {"wrong_word": len(names), "wrong_space": int(sum(1 for t in wrong if t < len(space) and space[t])),
            "word_elsewhere": int(sum(1 for t in names if t in outside))}


def split_summary(rows: list) -> dict:
    """The wrong tokens of a group: what share are name pieces, what share whitespace, and of the name pieces
    what share live elsewhere on the page."""
    w = max(1, sum(r["wrong"] for r in rows))
    nw = max(1, sum(r["wrong_word"] for r in rows))
    return {"wrong_tokens": int(sum(r["wrong"] for r in rows)),
            "wrong_word_pct": round(100.0 * sum(r["wrong_word"] for r in rows) / w, 2),
            "wrong_space_pct": round(100.0 * sum(r["wrong_space"] for r in rows) / w, 2),
            "word_elsewhere_pct": round(100.0 * sum(r["word_elsewhere"] for r in rows) / nw, 2)}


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


LOTTERY = {"samples": 0, "temperature": 0.8, "top_p": 0.95}     # set by main: how many tries a hole, and how wild


def hole_row(base, page: np.ndarray, lang: str, markers: DT.Markers, span: DT.Span, i: int, size: int) -> dict:
    """One hole written by the raw body, timed and scored; with several tries when the lottery is on."""
    ctx = torch.as_tensor(DT.build_context(page, "span", markers, span=span)[0][None], dtype=torch.long,
                          device=next(base.parameters()).device)
    written, t_read, t_write = greedy_hole(base, ctx, span.b - span.a)
    word, space = CLASSES["word"], CLASSES["space"]
    split = split_wrong(page, span, written, word, space) if word is not None and space is not None else {}
    row = {"lang": lang, "page": i, "size": size, "span": [span.a, span.b], "read_s": round(t_read, 4),
           "write_s": round(t_write, 4), "body_passes": int(ctx.shape[1] + span.b - span.a),
           "elsewhere": truth_elsewhere(page, span, written), **split,
           **score_hole(written, page[span.a:span.b]),
           "forced": score_hole(forced_hole(base, ctx, page[span.a:span.b]), page[span.a:span.b])}
    if LOTTERY["samples"]:
        row.update(lottery(base, ctx, page[span.a:span.b], LOTTERY["samples"], LOTTERY["temperature"],
                           LOTTERY["top_p"], 7919 * i + 31 * size + 13))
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


def lottery_summary(rows: list) -> dict:
    """Of the holes that got several tries: how many held an exact try (a perfect judge's reach), and how many
    the two judges that never saw the answer kept: the body's own confidence, and agreement among the tries."""
    rs = [r for r in rows if "best_exact" in r]
    n, tok = max(1, len(rs)), max(1, sum(r["hole_tokens"] for r in rs))
    return {"lottery_holes": len(rs), "greedy_exact_pct": round(100.0 * sum(r["exact"] for r in rs) / n, 2),
            "best_exact_pct": round(100.0 * sum(r["best_exact"] for r in rs) / n, 2),
            "logp_pick_exact_pct": round(100.0 * sum(r["logp_exact"] for r in rs) / n, 2),
            "agree_pick_exact_pct": round(100.0 * sum(r["agree_exact"] for r in rs) / n, 2),
            "logp_pick_token_acc": round(sum(r["logp_acc"] * r["hole_tokens"] for r in rs) / tok, 3),
            "agree_pick_token_acc": round(sum(r["agree_acc"] * r["hole_tokens"] for r in rs) / tok, 3),
            "lottery_s_mean": round(float(np.mean([r["lottery_s"] for r in rs])), 3) if rs else 0.0}


def finish(rows: list) -> dict:
    """A summary with the teacher-forced figures beside the written ones."""
    s = summarize(rows)
    s["forced_token_acc"] = round(100.0 * sum(r["forced"]["right"] for r in rows) / max(1, s["hole_tokens"]), 3)
    s["forced_exact_spans"] = int(sum(r["forced"]["exact"] for r in rows))
    if any("best_exact" in r for r in rows):
        s.update(lottery_summary(rows))
    if any("wrong_word" in r for r in rows):
        s.update(split_summary(rows))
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
    p.add_argument("--samples", type=int, default=0, help="the lottery: tries a hole at a temperature, 0 = off")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-p", type=float, default=0.95)
    a = p.parse_args(argv)
    sizes = [int(x) for x in a.hole_sizes.split(",") if x.strip()]
    LOTTERY.update(samples=a.samples, temperature=a.temperature, top_p=a.top_p)
    t0 = time.time()
    device = torch.device(a.device)
    body = B.Body.load(a.body, device=device, dtype=getattr(torch, a.body_dtype))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.body)
    markers = DT.markers_from_tokenizer(tok)
    CLASSES["word"], CLASSES["space"] = token_classes(tok)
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
        if "wrong_word_pct" in s:
            print(f"   wrong tokens {s['wrong_tokens']}: name pieces {s['wrong_word_pct']} percent, whitespace {s['wrong_space_pct']} percent; "
                  f"of the name pieces {s['word_elsewhere_pct']} percent live elsewhere on the page", flush=True)
        if "best_exact_pct" in s:
            print(f"   lottery ({s['lottery_holes']} holes): exact, one greedy try {s['greedy_exact_pct']} percent; some try of the "
                  f"lot {s['best_exact_pct']}; kept by the body's confidence {s['logp_pick_exact_pct']}; kept by agreement "
                  f"{s['agree_pick_exact_pct']}; tokens right by confidence {s['logp_pick_token_acc']}, by agreement "
                  f"{s['agree_pick_token_acc']}; the lot took {s['lottery_s_mean']} s", flush=True)
    print(f"wrote {a.out} in {out['seconds']} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
