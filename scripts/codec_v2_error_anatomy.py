"""What stands between "tokens right" and "whole window exact". Read-only.

Loads a checkpoint (never writes it), reads the held-out exam pages with the trainer's own exam path (codes, then
the readout, then its first guess) and records every wrong position: the right token, what came out, where it sits.
Then one page of facts per language: how many wrong tokens a page carries, what kind of token is wrong (names,
numbers, whitespace), and how many whole windows would be right if the worst token types were always right.
Runs on the processor at the lowest priority; nothing here needs the card.

    nice -n 19 uv run python scripts/codec_v2_error_anatomy.py runs/codec_v2/ckpt_a.pt <out folder> \
        [--config runs/codec_v2/config.json] [--threads 10] [--limit 64]

--config: the run's config.json, when the checkpoint is not the shape the trainer builds today (a 32 level run, or
the arm with the body's token tables). --limit: only the first N pages a language (quicker, less exact).

First measurement (6 December 2026, step 156,448, 48 levels, on the processor in float32; it reproduced the card's
bf16 exam within 0.01 everywhere): Python 95.80 right, 43 wrong tokens a page, 4 pages of 256 perfect; 77 percent of
the wrong tokens are names; numbers: none wrong; whitespace: 1 in 1,000.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path = [q for q in sys.path if q and Path(q).resolve() != Path(__file__).resolve().parent]   # this folder must not shadow a bare import
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from scripts import codec_v2_train as T  # noqa: E402

LANGS = ("python", "c", "rust")
BANDS = (("0", 0, 0), ("1", 1, 1), ("2", 2, 2), ("3-5", 3, 5), ("6-10", 6, 10), ("11-20", 11, 20), ("21-50", 21, 50), (">50", 51, 10 ** 9))
NAME_CLASSES = ("name or keyword", "indent + name or keyword")


def klass(s: str) -> str:
    """What kind of token a piece of text is. Names are the classes that start a name (with or without indentation)."""
    if s.strip() == "":
        return "whitespace only"
    body = s.lstrip()
    if body != s:
        return "indent + " + klass(body)
    if body[0].isdigit():
        return "number"
    if body[0] in "\"'`":
        return "string"
    if body[:2] == "//" or body[0] == "#":
        return "comment"
    if body[0].isalpha() or body[0] == "_":
        return "name or keyword"
    return "punctuation or bracket"


def tokenizer(name: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name)


def load_model(checkpoint: Path, config: Path | None, body_source: str = "default"):
    """Strict load, so a checkpoint of another shape is refused. body_source: the body's file for the arm, or "default"."""
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    c = dict(json.loads(config.read_text())["model"] if config else dict(T.FULL))
    model = T.build(c, 0, body_source if c.get("body_tables") else None)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    return model, ck


def collect(model, pages: np.ndarray, bs: int = 4, progress=None):
    """The trainer's exam path. Returns the number of wrong tokens a page and, for every wrong position, a row.
    Gradients stay off only inside: whoever calls this keeps the setting it had."""
    was = torch.is_grad_enabled()
    torch.set_grad_enabled(False)
    try:
        return _collect(model, pages, bs, progress)
    finally:
        torch.set_grad_enabled(was)


def _collect(model, pages, bs, progress):
    errs_page = np.zeros(len(pages), dtype=int)
    rows = []
    for i in range(0, len(pages), bs):
        x = torch.from_numpy(np.ascontiguousarray(pages[i:i + bs])).long()
        z_q = model.vq(model._encode_pre_quant(x))[0]
        h = T.hidden_before_head(model, z_q).reshape(-1, z_q.shape[-1])
        xf, ol = x.reshape(-1), model.decoder.output_layer
        first = torch.cat([ol(h[j:j + 2048]).argmax(-1) for j in range(0, h.shape[0], 2048)])
        wrong = (first != xf).view(x.shape)
        errs_page[i:i + x.shape[0]] = wrong.sum(1).numpy()
        bad = wrong.nonzero()
        rows += [{"page": int(a) + i, "pos": int(b), "target": int(t), "pred": int(p)}
                 for (a, b), t, p in zip(bad.tolist(), x[wrong].tolist(), first.view(x.shape)[wrong].tolist())]
        if progress:
            progress(i + x.shape[0])
    return errs_page, rows


def summarize(errors: list, pages: np.ndarray, text) -> dict:
    """errors: rows from collect. text: id -> its decoded text. Pure: nothing here needs a model."""
    errs_page = np.zeros(len(pages), dtype=int)
    for r in errors:
        errs_page[r["page"]] += 1
    n = pages.size
    occ = collections.Counter(pages.reshape(-1).tolist())
    e_by = collections.Counter(r["target"] for r in errors)
    types = sorted(e_by, key=lambda k: -e_by[k])
    out = {"pages": int(len(pages)), "wrong_tokens": len(errors),
           "tokens_right": round(100.0 * (n - len(errors)) / n, 3),
           "whole_windows_right": round(float(100.0 * (errs_page == 0).sum() / len(pages)), 3),
           "wrong_a_page": {"mean": round(float(errs_page.mean()), 2), "median": float(np.median(errs_page)),
                            "pages": {b: int(((errs_page >= a) & (errs_page <= z)).sum()) for b, a, z in BANDS}}}
    cls_occ, cls_err = collections.Counter(), collections.Counter()
    for t, v in occ.items():
        cls_occ[klass(text(t))] += v
    for t in types:
        cls_err[klass(text(t))] += e_by[t]
    out["by_kind"] = {k: {"share_of_tokens": round(100.0 * v / n, 2), "share_of_errors": round(100.0 * cls_err[k] / max(1, len(errors)), 2),
                          "wrong_per_1000": round(1000.0 * cls_err[k] / v, 2)} for k, v in cls_occ.most_common()}
    name_occ, name_err = sum(cls_occ[k] for k in NAME_CLASSES), sum(cls_err[k] for k in NAME_CLASSES)
    out["names"] = {"share_of_tokens": round(100.0 * name_occ / n, 2), "share_of_errors": round(100.0 * name_err / max(1, len(errors)), 2),
                    "wrong_per_1000": round(1000.0 * name_err / max(1, name_occ), 2)}
    # the owner's measure of 6 December 2026: a page counts as right when only its names are wrong
    e3 = np.zeros(len(pages), dtype=int)
    np.add.at(e3, [r["page"] for r in errors if klass(text(r["target"])) not in NAME_CLASSES], 1)
    out["names"]["non_name_errors_a_page"] = {"mean": round(float(e3.mean()), 2), "variance": round(float(e3.var()), 2)}
    out["names"]["pages_by_non_name_errors"] = {"0": int((e3 == 0).sum()), "1": int((e3 == 1).sum()), "2-3": int(((e3 >= 2) & (e3 <= 3)).sum()),
                                                "4-9": int(((e3 >= 4) & (e3 <= 9)).sum()), "10 or more": int((e3 >= 10).sum())}
    out["names"]["windows_right_with_names_forgiven"] = round(float(100.0 * (e3 == 0).sum() / len(pages)), 3)
    tgt = np.array([r["target"] for r in errors], dtype=int)
    pg = np.array([r["page"] for r in errors], dtype=int)
    out["distinct_token_types_wrong"] = len(types)
    out["worst_tokens"] = [{"text": text(k), "kind": klass(text(k)), "occurrences": occ[k], "errors": e_by[k],
                            "right_percent": round(100.0 * (1 - e_by[k] / occ[k]), 1)} for k in types[:25]]
    fixed = {}
    for K in (10, 100, 1000):
        worst = set(types[:K])
        e2 = np.zeros(len(pages), dtype=int)
        np.add.at(e2, pg[[t not in worst for t in tgt.tolist()]], 1)
        fixed[str(K)] = round(float(100.0 * (e2 == 0).sum() / len(pages)), 3)
    out["whole_windows_right_if_the_K_worst_types_were_always_right"] = fixed
    return out


def report(lang: str, s: dict) -> None:
    print(f"{lang}: tokens right {s['tokens_right']:.2f} | whole windows right {s['whole_windows_right']:.2f} | wrong a page {s['wrong_a_page']['mean']}"
          f" (median {s['wrong_a_page']['median']:.0f}) | names: {s['names']['share_of_errors']:.1f}% of errors, "
          f"{s['names']['wrong_per_1000']} wrong per 1,000 name tokens | numbers {s['by_kind'].get('number', {}).get('wrong_per_1000', 0)} per 1,000",
          flush=True)
    print(f"   pages right with only names wrong: {s['names']['windows_right_with_names_forgiven']:.2f}% "
          f"({s['names']['pages_by_non_name_errors']['0']} of {s['pages']}) | errors that are not names, a page: "
          f"{s['names']['non_name_errors_a_page']['mean']} (variance {s['names']['non_name_errors_a_page']['variance']}) | "
          f"pages by such errors: {s['names']['pages_by_non_name_errors']}", flush=True)


def visible(s: str) -> str:
    return s.replace("\n", "\\n").replace("\t", "\\t")


def render(decode, tokens, wrong: dict) -> str:
    """The page as it came out; at every wrong position {what came out | what went in}. decode: token ids -> text."""
    out, buf = [], []
    for pos, t in enumerate(tokens):
        if pos in wrong:
            out.append(decode(buf))
            buf = []
            out.append("{" + visible(decode([int(wrong[pos][0])])) + " | " + visible(decode([int(wrong[pos][1])])) + "}")
        else:
            buf.append(int(t))
    out.append(decode(buf))
    return "".join(out)


def show(lang: str, rows: list, pages, count: int, per_lang: int, lines: int, decode) -> None:
    """Print a few pages of one language as they came out: an exact one if there is one, the one with the fewest
    wrong tokens, and a typical one."""
    wrong = collections.defaultdict(dict)
    for r in rows:
        wrong[r["page"]][r["pos"]] = (r["pred"], r["target"])
    ranked = sorted(wrong, key=lambda p: len(wrong[p]))
    picks = [p for p in range(count) if p not in wrong][:1] + ranked[:1]
    if per_lang >= 2 and len(ranked) > 1:
        picks.append(ranked[len(ranked) // 2])
    for p in picks:
        k = len(wrong.get(p, {}))
        head = f"exact, all {len(pages[p])} tokens" if not k else f"{k} of {len(pages[p])} tokens wrong"
        print(f"\n--- {lang} page {p}: {head} ---   as it came out; at a wrong token: {{came out | went in}}", flush=True)
        ls = render(decode, pages[p], wrong.get(p, {})).split("\n")
        for ln in ls[:lines]:
            print(ln[:110] + (" ..." if len(ln) > 110 else ""))
        if len(ls) > lines:
            print(f"   ... {len(ls) - lines} more lines")


def from_errors(path: Path, eval_path: Path, out: Path | None, pages: int = 0, text=None, first: int = 0,
                show_n: int = 0, lines: int = 20, decode=None) -> int:
    """Summarise an errors.jsonl written by an earlier run, with no model and no card. pages: how many pages a
    language were examined (0 = the highest page number seen, plus one). first: only pages numbered below it, to
    read an old full run on the same pages as a later --limit run."""
    ev = np.load(eval_path)
    if text is None:
        tok = tokenizer("Qwen/Qwen2.5-Coder-1.5B")
        if decode is None:
            decode = lambda ids: tok.decode([int(i) for i in ids])      # a run of token ids -> text

        def text(i):
            s = tok.decode([int(i)])
            return s if len(s) <= 44 else s[:41] + "..."
    by = collections.defaultdict(list)
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if not first or r["page"] < first:
                by[r["lang"]].append(r)
    result = {"errors_file": str(path), "pages_a_language": pages or "inferred", "first_page_excluded": first or None}
    for lang in LANGS:
        if lang not in by:
            continue
        count = min(first or 10 ** 9, pages or max(r["page"] for r in by[lang]) + 1)
        result[lang] = summarize(by[lang], ev[lang][:count], text)
        report(lang, result[lang])
        if show_n and decode is not None:
            show(lang, by[lang], ev[lang], count, show_n, lines, decode)
    if out:
        out.mkdir(parents=True, exist_ok=True)
        (out / "anatomy.json").write_text(json.dumps(result, indent=1) + "\n")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", nargs="?", default=None, help="checkpoint to examine (not needed with --from-errors)")
    ap.add_argument("out", nargs="?", default=None, help="where errors.jsonl and anatomy.json go")
    ap.add_argument("--config", default=None)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0, help="only the first N pages a language")
    ap.add_argument("--from-errors", default=None, help="no model: summarise an errors.jsonl written by an earlier run")
    ap.add_argument("--eval", default=str(ROOT / "data/stack_v2/eval_v2.npz"), help="the held-out pages (with --from-errors)")
    ap.add_argument("--pages", type=int, default=0, help="pages a language that were examined (with --from-errors; 0 = infer)")
    ap.add_argument("--first", type=int, default=0, help="with --from-errors: only pages numbered below it")
    ap.add_argument("--show", type=int, default=0, help="with --from-errors: pages a language to print (an exact one if there is one, the least wrong, a typical one)")
    ap.add_argument("--lines", type=int, default=20, help="lines of each printed page (default 20)")
    a = ap.parse_args(argv)
    if a.from_errors:
        return from_errors(Path(a.from_errors), Path(a.eval), Path(a.out or a.checkpoint) if (a.out or a.checkpoint) else None, a.pages,
                           first=a.first, show_n=a.show, lines=a.lines)
    if not a.checkpoint or not a.out:
        ap.error("a checkpoint and an out folder are needed, or --from-errors")
    torch.set_num_threads(a.threads)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    model, ck = load_model(Path(a.checkpoint), Path(a.config) if a.config else None)
    tok = tokenizer("Qwen/Qwen2.5-Coder-1.5B")

    def text(i):
        s = tok.decode([int(i)])
        return s if len(s) <= 44 else s[:41] + "..."

    ev = np.load(ROOT / "data/stack_v2/eval_v2.npz")
    result = {"checkpoint": str(a.checkpoint), "step": ck["step"], "update": ck["update"]}
    with open(out / "errors.jsonl", "w") as f:
        for lang in LANGS:
            pages = ev[lang][:a.limit or None]
            errs_page, rows = collect(model, pages, progress=lambda k: print(f"{lang} {k}/{len(pages)} {time.time() - t0:.0f} s", flush=True))
            for r in rows:
                f.write(json.dumps({"lang": lang, **r}) + "\n")
            s = summarize(rows, pages, text)
            result[lang] = s
            report(lang, s)
            f.flush()
    (out / "anatomy.json").write_text(json.dumps(result, indent=1) + "\n")
    print(f"done {time.time() - t0:.0f} s -> {out / 'anatomy.json'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
