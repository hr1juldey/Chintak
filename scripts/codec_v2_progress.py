"""Read the progress of a codebook run from its own records. Read-only. The one tool for "how is training going".

    uv run python scripts/codec_v2_progress.py                       # the live run, last 3 hours
    uv run python scripts/codec_v2_progress.py --hours seg            # since the last start or resume (like with like)
    uv run python scripts/codec_v2_progress.py --hours 6 --bucket 60  # a longer window, hour buckets
    uv run python scripts/codec_v2_progress.py runs/codec_v2_ab/mini24 # another run folder
    uv run python scripts/codec_v2_progress.py --json > progress.json  # the same numbers for a program

Reads <run>/results.jsonl (one "train" row every few minutes, one "eval" row per exam). Prints, in narrow lines:
NOW (the latest row), READING (the gist in four lines, with flags), EXAMS (held-out, change since the previous exam),
PAGES inside READING (what a token accuracy means for whole pages), TREND (the last half hour against the half hour
before it), BUCKETS (means per time bucket, so the noise of single rows falls away), SEGMENTS (one per start or
resume), DATA (the feeder), ON TRACK (exam rows at token marks).

How to read the loss: "loss" is the training loss on fresh pages, = ce + vq_loss. It moves with every batch and with
the language mix; the exam is on a frozen set and moves slowly. Judge training by BUCKETS means and by the exam,
never by one row. vq_loss comes from the quantizer and carries the pull weight, so its level steps at every pull
change: compare it only inside one SEGMENT.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LANGS = ("python", "c", "rust")
MARKS = (0.05e9, 0.1e9, 0.2e9, 0.4e9, 0.6e9, 0.8e9, 1.0e9, 1.25e9, 1.5e9)
PARTS = (("loss", "loss"), ("ce", "ce"), ("vq_loss", "vq"), ("grad_norm", "grad"))
CTX = 1024


def load(run: Path) -> tuple[list, list]:
    """(train rows, eval rows), oldest first, malformed lines skipped."""
    train, ev = [], []
    path = run / "results.jsonl"
    if not path.is_file():
        raise SystemExit(f"no results.jsonl in {run}")
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except ValueError:
            continue
        (ev if r.get("kind") == "eval" else train if r.get("kind") == "train" else []).append(r)
    return train, ev


def when(r) -> datetime:
    return datetime.fromisoformat(str(r["t"])[:19])


def mean(xs) -> float:
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return sum(xs) / len(xs) if xs else float("nan")


def num(r, k):
    v = r.get(k)
    return float(v) if isinstance(v, (int, float)) else float("nan")


def window(rows, hours: float | None):
    """Rows inside the last `hours` of the record (all rows when hours is None)."""
    if not rows or hours is None:
        return list(rows)
    return since(rows, when(rows[-1]) - timedelta(hours=hours))


def since(rows, start: datetime):
    """Rows from a moment on, the cut itself outside; never empty."""
    inside = [r for r in rows if when(r) > start]
    return inside or [rows[-1]]


def bucketize(rows, minutes: float) -> list:
    """[[rows of bucket 0], [rows of bucket 1], ...] from the first row of the window."""
    out = []
    if not rows:
        return out
    t0 = when(rows[0])
    for r in rows:
        i = int((when(r) - t0).total_seconds() // (minutes * 60))
        while len(out) <= i:
            out.append([])
        out[i].append(r)
    return out


def stats(rows) -> dict:
    """Means, lowest and highest of every loss part over some rows. Pure numbers, safe to save as JSON."""
    d = {"n": len(rows)}
    for k, short in PARTS:
        xs = [num(r, k) for r in rows]
        xs = [x for x in xs if not math.isnan(x)]
        d[short] = {"mean": round(mean(xs), 4), "min": round(min(xs), 4) if xs else None, "max": round(max(xs), 4) if xs else None}
    for lang in LANGS:
        d[f"ce_{lang}"] = round(mean([num(r, f"ce_{lang}") for r in rows]), 4)
    d["lr"] = rows[-1].get("lr") if rows else None
    return d


def trend(rows, minutes: float) -> dict:
    """The last bucket against the bucket before it, per loss part: before, after, change."""
    now_rows = window(rows, 2 * minutes / 60)
    cut = when(rows[-1]) - timedelta(minutes=minutes)
    after = [r for r in now_rows if when(r) > cut]            # the last `minutes`, the cut itself belonging to "before"
    before = [r for r in now_rows if when(r) <= cut]
    a, b = stats(after), stats(before)
    out = {"after_n": a["n"], "before_n": b["n"]}
    for _, short in PARTS:
        out[short] = {"before": b[short]["mean"], "after": a[short]["mean"], "change": round(a[short]["mean"] - b[short]["mean"], 4)}
    return out


def segments(train) -> list:
    """One per start or resume: the uptime clock restarts."""
    segs, cur = [], []
    for r in train:
        if "time/uptime_hours" in r and cur and "time/uptime_hours" in cur[-1] and num(r, "time/uptime_hours") < num(cur[-1], "time/uptime_hours"):
            segs.append(cur)
            cur = []
        cur.append(r)
    if cur:
        segs.append(cur)
    out = []
    for s in segs:
        out.append({"start": str(s[0]["t"])[5:16], "updates": [s[0].get("update"), s[-1].get("update")],
                    "hours": round(num(s[-1], "time/uptime_hours"), 2) if "time/uptime_hours" in s[-1] else None,
                    "first": stats(s[:10]), "last": stats(s[-10:]),
                    "best_ce": round(min([stats(s[i:i + 10])["ce"]["mean"] for i in range(0, max(1, len(s) - 9), 10)] + [stats(s[-10:])["ce"]["mean"]]), 4)})
    return out


def last_start(train) -> datetime:
    """When the current start or resume began: the last place the uptime clock restarted."""
    begin = when(train[0])
    for prev, r in zip(train, train[1:]):
        if "time/uptime_hours" in r and "time/uptime_hours" in prev and num(r, "time/uptime_hours") < num(prev, "time/uptime_hours"):
            begin = when(r)
    return begin


def exam_table(ev, n) -> list:
    """The last n exams with the change and the hours since the previous one."""
    out, prev = [], None
    for r in ev[-n:]:
        row = {"t": str(r["t"])[5:16], "step": r.get("step"), "tokens_bn": round(num(r, "tokens") / 1e9, 4)}
        for lang in LANGS:
            row[lang] = round(num(r, f"eval/token_acc_{lang}"), 2)
            row[f"window_{lang}"] = round(num(r, f"eval/window_exact_{lang}"), 2)
            row[f"pages_{lang}"] = round(num(r, f"eval/window_exact_{lang}") * num(r, f"eval/windows_{lang}") / 100, 0)   # stays NaN when unknown
        if prev is not None:
            row["change"] = {lang: round(row[lang] - num(prev, f"eval/token_acc_{lang}"), 2) for lang in LANGS}
            row["hours"] = round((when(r) - when(prev)).total_seconds() / 3600, 2)
        prev = r
        out.append(row)
    return out


def window_math(acc: float, ctx: int = CTX) -> dict:
    """What a token accuracy means for whole pages if the wrong tokens were spread evenly over every page."""
    if acc is None or math.isnan(acc):
        return {"acc": None}
    p = acc / 100.0
    return {"acc": acc, "wrong_a_page": round(ctx * (1 - p), 1), "even_pages_pct": round(100.0 * p ** ctx, 12)}


def on_track(ev) -> list:
    out = []
    for m in MARKS:
        if not ev:
            break
        r = min(ev, key=lambda q: abs(num(q, "tokens") - m))
        if any(o["step"] == r.get("step") for o in out):
            continue
        out.append({"tokens_bn": round(num(r, "tokens") / 1e9, 3), "step": r.get("step"),
                    **{lang: round(num(r, f"eval/token_acc_{lang}"), 2) for lang in LANGS},
                    "window": round(num(r, "eval/window_exact"), 2)})
    return out


def clean(x):
    """The same numbers with every missing value as null, so the output is strict JSON."""
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [clean(v) for v in x]
    if isinstance(x, float) and math.isnan(x):
        return None
    return x


def word(change) -> str:
    if change is None or math.isnan(change) or abs(change) < 0.01:
        return "flat"
    return "down" if change < 0 else "UP"


def reading(exam: list, segment_start: str | None, tr: dict, d: dict, n: dict) -> list:
    """The gist in four lines, computed by fixed rules so it reads the same way every time."""
    here = [e for e in exam if segment_start is None or e["t"] > segment_start]
    if len(here) >= 2:
        a, b = here[0], here[-1]
        hours = sum(e.get("hours", 0) or 0 for e in here[1:])
        delta = {lang: round(b[lang] - a[lang], 2) for lang in LANGS}
        rate = {lang: (round(delta[lang] / hours, 2) if hours > 0 else None) for lang in LANGS}
        first = "exam since the last start: " + "  ".join(f"{lang} {sg(delta[lang])} ({sg(rate[lang])} an hour)" for lang in LANGS) \
                + f"  over {len(here)} exams, {hours:.1f} h"
    else:
        last = exam[-1] if exam else {}
        first = "exam: " + "  ".join(f"{lang} {f(last.get(lang))}" for lang in LANGS) + "  (one exam so far)"
    ce, vq = tr["ce"]["change"], tr["vq"]["change"]
    second = (f"training loss, last half hour: ce {sg(ce, 3)} ({word(ce)}), vq {sg(vq, 3)} ({word(vq)}); "
              f"ce by language {f(num(n, 'ce_python'))} / {f(num(n, 'ce_c'))} / {f(num(n, 'ce_rust'))}")
    parts = []
    if exam:
        last = exam[-1]
        for lang in LANGS:
            m = window_math(last.get(lang))
            if m["acc"] is None:
                continue
            even = "no perfect page" if m["even_pages_pct"] < 1e-6 else f"{m['even_pages_pct']:.2f}% perfect pages"
            seen = f"{f(last[f'window_{lang}'])}% ({f(last[f'pages_{lang}'], 0)} pages)"
            parts.append(f"{lang} {m['wrong_a_page']:.0f} wrong a page, spread evenly {even}, seen {seen}")
    third = "pages: " + (" | ".join(parts) if parts else "no exam yet")
    flags = []
    if exam and exam[-1].get("change"):
        flags += [f"{lang} fell {abs(exam[-1]['change'][lang]):.2f} in the last exam" for lang in LANGS
                  if not math.isnan(exam[-1]["change"][lang]) and exam[-1]["change"][lang] < -0.15]
    if not math.isnan(num(d, "reserve_gb")) and num(d, "reserve_gb") < 10:
        flags.append(f"reserve low, {num(d, 'reserve_gb'):.1f} GB")
    if d.get("net_up") == 0:
        flags.append("network down")
    if num(n, "guard/lr_scale") < 1:
        flags.append(f"guard easing the step, scale {num(n, 'guard/lr_scale'):.2f}")
    if any((d.get(f"dry_{lang}") or 0) > 0 for lang in LANGS):
        flags.append("feeder dry in a language")
    return [first, second, third, "flags: " + ("; ".join(flags) if flags else "none")]


def summarize(run: Path, hours, minutes: float, exams: int) -> dict:
    """Everything the page shows. hours: a number of hours, None for all, or "seg" for since the last start."""
    train, ev = load(run)
    if not train:
        raise SystemExit(f"no train rows in {run / 'results.jsonl'}")
    segs = segments(train)
    begin = last_start(train)                                   # the current start or resume
    if hours == "seg":                                           # like with like: only since then
        win = [r for r in train if when(r) >= begin] or [train[-1]]
        hours = round((when(train[-1]) - begin).total_seconds() / 3600, 2)
    else:
        win = window(train, hours)
    segment_start = begin.strftime("%m-%d %H:%M") if len(segs) > 1 else None
    last = train[-1]
    buckets = [b for b in bucketize(win, minutes) if b]
    now = {k: last.get(k) for k in ("t", "step", "update", "tokens", "loss", "ce", "vq_loss", "grad_norm", "lr",
                                    "ce_python", "ce_c", "ce_rust", "tokens_per_s_wall", "seconds_per_step", "gpu_mem_gb",
                                    "active_codes_frac", "time/train_hours", "time/uptime_hours", "guard/lr_scale")}
    data = {k.split("/", 1)[1]: last.get(k) for k in last if k.startswith("data/")}
    exam = exam_table(ev, exams)
    tr = trend(train, minutes)
    return {"run": str(run), "now": now, "reading": reading(exam, segment_start, tr, data, now), "exam": exam,
            "pages": {lang: {**window_math(exam[-1].get(lang)), "seen_pct": exam[-1][f"window_{lang}"]} for lang in LANGS} if exam else {},
            "trend": tr, "window_hours": hours, "segment_start": segment_start,
            "buckets": {"minutes": minutes, "rows": [{"from": str(b[0]["t"])[11:16], "to": str(b[-1]["t"])[11:16], **stats(b)} for b in buckets]},
            "segments": segs, "data": data, "on_track": on_track(ev)}


def f(x, nd=2):
    return "   -  " if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def sg(x, nd=2):
    """A signed number for a change; a dash when there is none."""
    return "  -  " if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:+.{nd}f}"


def show(s: dict) -> None:
    n = s["now"]
    print(f"RUN {s['run']}")
    print(f"NOW {str(n['t'])[5:16]}  step {n['step']}  update {n['update']}  tokens {num(n, 'tokens') / 1e9:.4f}B  up {f(num(n, 'time/uptime_hours'))} h  "
          f"train hours {f(num(n, 'time/train_hours'), 1)}")
    print(f"     loss {f(num(n, 'loss'), 3)} = ce {f(num(n, 'ce'), 3)} + vq {f(num(n, 'vq_loss'), 3)}   grad {f(num(n, 'grad_norm'))}   lr {n['lr']}   guard scale {n['guard/lr_scale']}")
    print(f"     {f(num(n, 'tokens_per_s_wall'), 0)} tokens/s on the wall   {f(num(n, 'seconds_per_step'), 3)} s a micro-step   {f(num(n, 'gpu_mem_gb'), 2)} GB   codes in use {100 * num(n, 'active_codes_frac'):.1f}%")
    print("\nREADING")
    for i, ln in enumerate(s["reading"], 1):
        for j in range(0, len(ln), 112):                        # narrow lines: the owner reads them in a terminal
            print(("  %d. " % i if j == 0 else "     ") + ln[j:j + 112])
    print("\nEXAMS  held-out set, frozen.  tokens right in percent (change since the previous exam, hours between) | whole windows exact")
    for e in s["exam"]:
        ch, h = e.get("change", {}), e.get("hours")
        span = f" in {h:.1f} h" if h else ""
        print(f"  {e['t']}  step {str(e['step']):>7}  {e['tokens_bn']:.3f}B   py {f(e['python'])} ({sg(ch.get('python'))})   c {f(e['c'])} ({sg(ch.get('c'))})   "
              f"rust {f(e['rust'])} ({sg(ch.get('rust'))}){span}   | windows py {f(e['window_python'])} c {f(e['window_c'])} rust {f(e['window_rust'])}")
    t = s["trend"]
    print(f"\nTREND  last {s['buckets']['minutes']:.0f} min ({t['after_n']} rows) against the {s['buckets']['minutes']:.0f} min before ({t['before_n']} rows)")
    for _, short in PARTS:
        x = t[short]
        print(f"  {short:6s} {f(x['before'], 3)} -> {f(x['after'], 3)}   change {sg(x['change'], 3)}  {word(x['change'])}")
    print(f"\nBUCKETS  means per {s['buckets']['minutes']:.0f} min (single rows swing; means do not). Window {f(s['window_hours'], 2)} h; last start {s['segment_start'] or 'the first'}")
    print("  from-to  n   loss  mean (min..max)      ce  mean (min..max)     vq mean   ce py / c / rust")
    for b in s["buckets"]["rows"]:
        print(f"  {b['from']}-{b['to']}  {b['n']:>2}   {f(b['loss']['mean'], 3)} ({f(b['loss']['min'])}..{f(b['loss']['max'])})    "
              f"{f(b['ce']['mean'], 3)} ({f(b['ce']['min'])}..{f(b['ce']['max'])})    {f(b['vq']['mean'], 3)}    "
              f"{f(b['ce_python'], 2)} / {f(b['ce_c'], 2)} / {f(b['ce_rust'], 2)}")
    print("\nSEGMENTS  one per start or resume (ten-row means: first, last, best). vq compares only inside one segment.")
    for g in s["segments"][-8:]:
        print(f"  {g['start']}  updates {g['updates'][0]}-{g['updates'][1]}  {f(g['hours'], 2)} h   "
              f"ce {f(g['first']['ce']['mean'], 3)} -> {f(g['last']['ce']['mean'], 3)} (best {f(g['best_ce'], 3)})   "
              f"vq {f(g['first']['vq']['mean'], 3)} -> {f(g['last']['vq']['mean'], 3)}")
    d = s["data"]
    print("\nDATA  the feeder")
    print(f"  reserve {f(d.get('reserve_gb'), 2)} GB   queue {f(d.get('queue_blocks'), 0)} blocks   net up {f(d.get('net_up'), 0)}   stream errors {f(d.get('stream_errors'), 0)}   fetched {f((d.get('tokens_fetched') or 0) / 1e9, 3)}B tokens")
    print(f"  buffers py / c / rust {f(d.get('buffer_python'), 0)} / {f(d.get('buffer_c'), 0)} / {f(d.get('buffer_rust'), 0)}   "
          f"serve {f(d.get('served_python'), 2)} / {f(d.get('served_c'), 2)} / {f(d.get('served_rust'), 2)}   "
          f"seen {f(d.get('share_python'), 2)} / {f(d.get('share_c'), 2)} / {f(d.get('share_rust'), 2)}")
    print("\nON TRACK  exam rows nearest to token marks")
    for o in s["on_track"]:
        print(f"  {o['tokens_bn']:.3f}B  step {str(o['step']):>7}   py {f(o['python'])}  c {f(o['c'])}  rust {f(o['rust'])}   windows exact {f(o['window'])}")
    print("\nwhich tokens are wrong and how many a page carries: scripts/codec_v2_error_anatomy.py")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run", nargs="?", default=str(ROOT / "runs/codec_v2"), help="the run folder (default: the live run)")
    ap.add_argument("--hours", default="3", help="window for the trend and the buckets: hours, 'seg' = since the last start (default 3; 0 = all)")
    ap.add_argument("--bucket", type=float, default=30.0, help="minutes per bucket (default 30)")
    ap.add_argument("--exams", type=int, default=8, help="how many exams to list (default 8)")
    ap.add_argument("--json", action="store_true", help="print the computed numbers as JSON instead of the page")
    a = ap.parse_args(argv)
    hours = a.hours if a.hours == "seg" else (None if float(a.hours) == 0 else float(a.hours))
    s = summarize(Path(a.run), hours, a.bucket, a.exams)
    if a.json:
        print(json.dumps(clean(s), indent=1, allow_nan=False))
    else:
        show(s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
