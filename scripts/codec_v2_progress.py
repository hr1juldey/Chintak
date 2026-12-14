"""Read the progress of a codebook run from its own records. Read-only. The one tool for "how is training going".

    uv run python scripts/codec_v2_progress.py                       # the live run, last 3 hours
    uv run python scripts/codec_v2_progress.py --hours seg            # since the last start or resume (like with like)
    uv run python scripts/codec_v2_progress.py --hours 6 --bucket 60  # a longer window, hour buckets
    uv run python scripts/codec_v2_progress.py runs/codec_v2_ab/mini24 # another run folder
    uv run python scripts/codec_v2_progress.py --json > progress.json  # the same numbers for a program
    uv run python scripts/codec_v2_progress.py --fit-target "12-09 00:00"   # where the exam curve points by then (default: that Tuesday night)
    uv run python scripts/codec_v2_progress.py --writer --curve         # the writer's page and section 8: each judge line's fitted curve and prediction
    uv run python scripts/codec_v2_progress.py runs/checks/x --kinds    # the writer's kind log: each lesson kind's loss, first window against last
    uv run python scripts/codec_v2_progress.py --printer               # the printer's page: the live run under runs/printer (or give the run folder)

With --kinds the tool reads <run>/kinds.jsonl, the writer's log of every lesson's own loss by kind (form,
language, source, hole size, each disturbance; docs/design/KIND_LOSS_PLAN_2026-12-11.md), and prints one line
a kind: its mean loss over the run's first window of steps against its last one, clean lessons over the same
languages and levels. A kind that still falls still teaches; a kind that is flat is spent for this model.

Reads <run>/results.jsonl (one "train" row every few minutes, one "eval" row per exam). Prints, in narrow lines:
NOW (the latest row), READING (the gist in four lines, with flags), EXAMS (held-out, change since the previous exam),
PROJECTION (where the exam curve points by a target time: the measured hourly pace since the last start, and the power law in tokens
over the whole run; exact pages follow the errors through a negative binomial whose spread is read off the exams themselves),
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
import re
import sys
import time
import tomllib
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


def wrong_a_page(r, lang) -> float:
    """Wrong tokens a page on an exam row, from its token accuracy."""
    return CTX * (1 - num(r, f"eval/token_acc_{lang}") / 100)


def dispersion(errors: float, exact_pct: float) -> float | None:
    """r of the negative binomial whose mean is `errors` wrong tokens a page and whose share of pages with none is `exact_pct`
    percent. That share falls as r rises (from 1 towards exp(-errors)), so r is found by halving in log space."""
    if not errors > 0 or not 0.0 < exact_pct < 100.0:
        return None
    target, lo, hi = exact_pct / 100.0, 1e-4, 1e7
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        if (mid / (mid + errors)) ** mid > target:
            lo = mid
        else:
            hi = mid
    return math.sqrt(lo * hi)


def exact_share(errors, r) -> float | None:
    """Percent of pages with no wrong token, negative binomial with mean `errors` and dispersion `r`. Nothing is invented:
    no dispersion, no figure."""
    if errors is None or math.isnan(errors):
        return None
    if errors <= 0:
        return 100.0
    if r is None:
        return None
    return round(100.0 * (r / (r + errors)) ** r, 1)


def hourly_ratios(here: list, errs: list) -> list:
    """The error ratio an hour between consecutive exams. A pair without time between them carries none."""
    out = []
    for prev, cur, e0, e1 in zip(here, here[1:], errs, errs[1:]):
        dt = (when(cur) - when(prev)).total_seconds() / 3600
        if dt > 0 and e0 > 0 and e1 >= 0:
            out.append((e1 / e0) ** (1 / dt))
    return out


def log_log_slope(points: list) -> float | None:
    """Least-squares slope in log-log space; None with fewer than three points or no spread."""
    mx, my = mean([x for x, _ in points]), mean([y for _, y in points])
    den = sum((x - mx) ** 2 for x, _ in points)
    return round(sum((x - mx) * (y - my) for x, y in points) / den, 4) if len(points) >= 3 and den > 0 else None


def tokens_an_hour(here: list) -> float | None:
    """Tokens an hour between the first and the last exam of a list."""
    t0, t1 = num(here[0], "tokens"), num(here[-1], "tokens")
    span = (when(here[-1]) - when(here[0])).total_seconds() / 3600
    return (t1 - t0) / span if span > 0 and t1 > t0 > 0 else None


def reading_at(hours: float, e_now, ratio, slope, rate, t1, r_disp) -> dict:
    """One point of the path: wrong tokens a page and exact pages under both readings, `hours` from the last exam."""
    e_exp = e_now * ratio ** hours if ratio is not None else None
    e_pow = e_now * ((t1 + rate * hours) / t1) ** slope if slope is not None and rate else None
    return {"hours": round(hours, 1), "exp_wrong": None if e_exp is None else round(e_exp, 1),
            "exp_exact_pct": exact_share(e_exp, r_disp),
            "pow_wrong": None if e_pow is None else round(e_pow, 1), "pow_exact_pct": exact_share(e_pow, r_disp)}


def project(here: list, whole: list, until: datetime, now: datetime) -> dict:
    """Where the exam curve points, per language. `here`: the exam rows that set the pace (since the last start, so the
    definitions are one); `whole`: every exam of the run, for the power law in tokens. Both readings are anchored on the
    last exam: the errors keep their measured hourly pace, or they keep the power law they followed over the whole run."""
    hours_to = (until - now).total_seconds() / 3600
    horizons = [h for h in (12.0, 24.0, 48.0) if 0.5 < h < hours_to - 0.5] + ([round(hours_to, 1)] if hours_to > 0 else [])
    out = {"exams": len(here), "first": str(here[0]["t"])[5:16] if here else None, "whole_exams": len(whole),
           "until": until.strftime("%m-%d %H:%M"), "hours_to_until": round(hours_to, 1), "langs": {}}
    for lang in LANGS:
        errs = [wrong_a_page(r, lang) for r in here]
        ratios = hourly_ratios(here, errs)
        ratio = math.exp(mean([math.log(x) for x in ratios])) if ratios else None
        halve = math.log(0.5) / math.log(ratio) if ratio is not None and 0 < ratio < 1 else None
        pts = [(math.log(num(r, "tokens")), math.log(wrong_a_page(r, lang))) for r in whole
               if num(r, "tokens") > 0 and wrong_a_page(r, lang) > 0]
        slope = log_log_slope(pts)
        t1, rate = num(here[-1], "tokens"), tokens_an_hour(here)
        rs = [x for x in (dispersion(e, num(r, f"eval/window_exact_{lang}")) for r, e in zip(here, errs)) if x is not None]
        r_disp = rs[-1] if rs else None                          # the spread of the latest exam that has a figure
        e_now = errs[-1]
        path = [reading_at(h, e_now, ratio, slope, rate, t1, r_disp) for h in horizons]
        out["langs"][lang] = {"wrong_now": e_now, "exact_pct_now": exact_share(e_now, r_disp),
                              "ratio": None if ratio is None else round(ratio, 4),
                              "last_ratio": None if not ratios else round(ratios[-1], 4),
                              "halve_hours": None if halve is None else round(halve, 1), "power_exponent": slope,
                              "tokens_an_hour_bn": None if rate is None else round(rate / 1e9, 4), "path": path}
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


def summarize(run: Path, hours, minutes: float, exams: int, target: str = "12-09 00:00") -> dict:
    """Everything the page shows. hours: a number of hours, None for all, or "seg" for since the last start.
    target: 'MM-DD HH:MM' in the year of the last row, the moment the projection aims at."""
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
    since_start = [r for r in ev if when(r) >= begin]
    projection = project(since_start if len(since_start) >= 2 else ev, ev,
                         datetime.strptime(f"{when(last).year} {target}", "%Y %m-%d %H:%M"), when(last)) if ev else None
    return {"run": str(run), "now": now, "reading": reading(exam, segment_start, tr, data, now), "exam": exam,
            "projection": projection,
            "pages": {lang: {**window_math(exam[-1].get(lang)), "seen_pct": exam[-1][f"window_{lang}"]} for lang in LANGS} if exam else {},
            "trend": tr, "window_hours": hours, "segment_start": segment_start,
            "buckets": {"minutes": minutes, "rows": [{"from": str(b[0]["t"])[11:16], "to": str(b[-1]["t"])[11:16], **stats(b)} for b in buckets]},
            "segments": segs, "data": data, "on_track": on_track(ev)}


def f(x, nd=2):
    return "   -  " if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def sg(x, nd=2):
    """A signed number for a change; a dash when there is none."""
    return "  -  " if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:+.{nd}f}"


def pct(x) -> str:
    """A percentage, or a plain word when there is no figure."""
    return "no figure" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.1f}%"


def language_lines(q: dict, lang: str) -> list:
    """The PROJECTION lines of one language: its state, then the path."""
    pace = (f"x{q['ratio']:.3f} an hour (last pair x{q['last_ratio']:.3f})" if q["ratio"] is not None
            else "no pace yet (one exam, or no time between exams)")
    halve = f"halves in {q['halve_hours']:.1f} h" if q["halve_hours"] is not None else "not falling"
    law = f"x tokens^{q['power_exponent']:.3f}" if q["power_exponent"] is not None else "no power law yet"
    head = f"  {lang:6s} {f(q['wrong_now'], 1)} wrong a page now, {pct(q['exact_pct_now'])} exact;  {pace};  {halve};  {law}"
    return [head] + [f"       +{x['hours']:<5.1f}h  exp {f(x['exp_wrong'], 1):>5} wrong, {pct(x['exp_exact_pct']):>9}   "
                     f"pow {f(x['pow_wrong'], 1):>5} wrong, {pct(x['pow_exact_pct']):>9}" for x in q["path"]]


def projection_lines(p: dict) -> list:
    """The PROJECTION section: header, legend, target, then every language."""
    out = [f"PROJECTION  a reading of the exam curve, not a promise. Pace from {p['exams']} exam(s) since {p['first'] or 'the start'}; "
           f"power law over {p['whole_exams']} exam(s) of the whole run, eras mixed.",
           "  exp = the errors keep their hourly pace;  pow = they keep the power law in tokens over the run's life;  exact = pages with no wrong token.",
           f"  target {p['until']}, {f(p['hours_to_until'], 1)} h away."]
    for lang in LANGS:
        out += language_lines(p["langs"][lang], lang)
    return out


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
    if s.get("projection"):
        print("\n".join(projection_lines(s["projection"])))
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


# ---- the TEXT path writer (--writer) ------------------------------------------------------------------------
WRITER_UNIT = "writer-text-v1"
WRITER_MAX_HOURS = 14.0                 # RL-7
TAUGHT = tuple(range(28, 41))           # the taught levels


def read_jsonl(path: Path) -> list:
    """Rows of a JSON-lines file, oldest first; a malformed line is skipped (a power cut can cut the last one)."""
    out = []
    if path.is_file():
        for line in path.read_text().splitlines():
            if line.strip():
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
    return out


def writer_stretch(rows: list) -> list:
    """The update lines since the last start or resume. The run's hours only grow inside one stretch: a line
    whose hours (or step) are not above the line before it is the first line of a new stretch."""
    start = 0
    for i in range(1, len(rows)):
        if rows[i].get("step", 0) < rows[i - 1].get("step", 0) or rows[i].get("hours", 0.0) < rows[i - 1].get("hours", 0.0):
            start = i
    return rows[start:]


HARD_FACTOR, BACK_FACTOR = 1.5, 1.2      # feed_mixer.py's brakes: a line over 1.5 x the lowest before it is too hard
BRAKE_EVERY, BRAKE_AFTER = 200, 1000     # a brake check every 200th step after step 1,000


def ramp_summary(rows: list, every: int = 10) -> dict:
    """The ramp's own history from the update lines, read as the brake read them at the time. From 9 December every
    line carries the brake's own reading (runs of hard and calm checks, flat judges, hold left, offset): it is
    printed at the brake checks (every 200th step after 1,000). The first night's lines carry none: for them (and
    for the record) each line is compared with the lowest line before it, as that brake did. Also the stretches of
    one ramp state with their mean loss and difficulty, and a short table (every `every`-th line, the first line of
    every state, the lowest)."""
    live = [r for r in rows if isinstance(r.get("loss"), (int, float))]
    out = {"lines": len(live), "lowest": None, "over": 0, "too_hard_line": None, "recover_line": None,
           "checks": [], "states": [], "table": []}
    if not live:
        return out
    best, lowest, last_state = None, None, None
    for i, r in enumerate(live):
        loss, step, state = float(r["loss"]), int(r.get("step", 0)), str(r.get("ramp", ""))
        best = loss if best is None else min(best, loss)
        is_lowest = lowest is None or loss < lowest["loss"]
        if is_lowest:
            lowest = {"loss": loss, "step": step, "at": r.get("at", "")}
        hard = loss > HARD_FACTOR * best
        out["over"] += int(hard)
        if step % BRAKE_EVERY == 0 and step > BRAKE_AFTER:
            out["checks"].append({"step": step, "hard": hard, "ramp": state, "own": r.get("brake")})
        if not out["states"] or out["states"][-1]["state"] != state:
            out["states"].append({"state": state, "from_step": step, "lines": 0, "loss": 0.0, "d": 0.0,
                                  "from_at": r.get("at", "")})
        st = out["states"][-1]
        st["to_step"], st["lines"], st["at_to"] = step, st["lines"] + 1, r.get("at", "")
        st["loss"] += loss
        st["d"] += float(r.get("d", 0.0) or 0.0)
        if i % every == 0 or state != last_state or is_lowest:
            out["table"].append({"step": step, "at": r.get("at", ""), "loss": loss, "d": r.get("d"), "ramp": state})
        last_state = state
    for st in out["states"]:
        st["loss"], st["d"] = round(st["loss"] / st["lines"], 3), round(st["d"] / st["lines"], 3)
    assert lowest is not None                       # the loop ran at least once
    out["lowest"] = lowest
    out["too_hard_line"] = round(HARD_FACTOR * lowest["loss"], 4)
    out["recover_line"] = round(BACK_FACTOR * lowest["loss"], 4)
    return out


def show_ramp(rs: dict) -> None:
    print("\n8. THE RAMP   the brake compares the last 200 steps with the 200 before them (from 9 December)")
    if not rs["lines"]:
        print("  no line with a loss")
        return
    lo = rs["lowest"]
    own = [c for c in rs["checks"] if c.get("own")]
    if own:
        print("  THE BRAKE'S OWN READING at its checks (the last 12): hard = hard checks in a row, calm = calm checks in a row,")
        print("  settle = flat judges in a row (3 holds the ramp), hold = checks still held, off = the ramp's offset from its curve")
        print("    step    ramp        hard  calm  settle  hold    off")
        for c in own[-12:]:
            o = c["own"]
            print(f"  {c['step']:>6}  {c['ramp']!s:<9}  {o['hard_run']:>4}  {o['calm_run']:>4}  {o['settle_run']:>6}  {o['hold_left']:>4}  {o['offset']:>5}")
    print("  For the record, the first night's rule (each line against the lowest line before it):")
    print(f"  lowest line {f(lo['loss'], 4)} at step {lo['step']} ({str(lo['at'])[11:16]});  too hard over "
          f"{f(rs['too_hard_line'], 2)}, recovered under {f(rs['recover_line'], 2)}")
    print(f"  lines over the too-hard line at their time: {rs['over']} of {rs['lines']}")
    print("  brake checks, every 200 steps after 1,000, H = too hard:   " + "".join("H" if c["hard"] else "." for c in rs["checks"]))
    print("  state      from step   to step   lines   mean loss   mean d   began")
    for st in rs["states"]:
        print(f"  {st['state']:<9}  {st['from_step']:>9}   {st['to_step']:>7}   {st['lines']:>5}   "
              f"{f(st['loss'], 3):>9}   {f(st['d'], 3):>6}   {str(st['from_at'])[11:16]}")
    print("  time    step     loss      d   ramp")
    for t in rs["table"]:
        print(f"  {str(t['at'])[11:16]}  {t['step']:>6}  {f(t['loss'], 3):>7}  {f(t['d'], 3):>5}   {t['ramp']}")


def writer_summary(run: Path, hours: float | None = None, ramp: bool = False, fit: bool = False) -> dict:
    """The TEXT path writer's page from its own files: train.jsonl (an update line every 20 steps), judge.jsonl
    (the judges), status.json, STOP_REASON.txt, baseline.json. Nothing is read that the run did not write;
    only means and differences over the lines are computed here. `hours`: the window of the pace and the
    machine readings (None = the whole stretch). `ramp`: also the ramp's history (ramp_summary). `fit`: also
    the judges' curves and their prediction (writer_fit), under "fit"."""
    rows = read_jsonl(run / "train.jsonl")
    judges = [r for r in read_jsonl(run / "judge.jsonl") if r.get("kind") == "judge"]

    def read_json(name: str) -> dict:
        p = run / name
        try:
            return json.loads(p.read_text()) if p.is_file() else {}
        except ValueError:
            return {}

    def at(r) -> datetime | None:
        try:
            return datetime.strptime(str(r.get("at", ""))[:19], "%Y-%m-%d %H:%M:%S")
        except ValueError:
            return None

    status, base = read_json("status.json"), read_json("baseline.json")
    reason_file = run / "STOP_REASON.txt"
    stop = reason_file.read_text().strip() if reason_file.is_file() else ""
    stretch = writer_stretch(rows)
    last = stretch[-1] if stretch else {}
    now = datetime.now()
    recent = []
    for r in stretch:
        t = at(r)
        if hours is None or (t is not None and (now - t).total_seconds() <= hours * 3600.0):
            recent.append(r)
    recent = recent or stretch
    nums = lambda xs: [x for x in xs if isinstance(x, (int, float))]  # noqa: E731  numbers only (None and NaN mean not measured)
    temp_max = max(nums(r.get("gpu_temp") for r in recent), default=None)
    out = {"run": str(run), "now": now.strftime("%Y-%m-%d %H:%M:%S"), "lines": len(rows), "stretch_lines": len(stretch),
           "status": status.get("status", "no status file"), "reason": status.get("reason", ""), "stop_reason": stop,
           "alerts": status.get("alerts", []), "red": status.get("red"),
           "step": last.get("step", 0), "lessons": last.get("lessons", 0), "last_at": last.get("at", ""),
           "loss": last.get("loss"), "loss_min": min(nums(r.get("loss") for r in stretch), default=None),
           "d": last.get("d"), "pace": mean([r.get("pace") for r in recent]), "ramp": last.get("ramp", ""),
           "hours_run": last.get("hours", 0.0), "hours_left": max(0.0, WRITER_MAX_HOURS - float(last.get("hours", 0.0) or 0.0)),
           "gpu_temp": last.get("gpu_temp"), "gpu_temp_max": temp_max,
           "gpu_gb": last.get("gpu_gb"), "gpu_gb_max": max(nums(r.get("gpu_gb") for r in recent), default=None),
           "served": last.get("served", {}), "recent_shares": last.get("recent", {}), "dropped": last.get("dropped", {}),
           "no_row": last.get("no_row", 0), "dist": last.get("dist", {}), "repeated": last.get("repeated", 0),
           "fatal": last.get("fatal", 0), "skipped_seen": last.get("skipped_seen", 0), "net_fail": last.get("net_fail", 0),
           "from_buffer": last.get("from_buffer", 0), "impatient": last.get("impatient", 0),
           "reservoirs": last.get("reservoirs", {}), "dry": sorted(k for k, v in last.get("dry", {}).items() if v),
           "baseline": {k: base.get(k) for k in ("floor32", "judge_pages", "ref_pages")} if base else {}, "judges": judges,
           "steps_an_hour": None, "lessons_an_hour": None}
    if ramp:
        out["ramp_history"] = ramp_summary(rows)
    first, latest = (at(recent[0]), at(recent[-1])) if len(recent) >= 2 else (None, None)
    if first is not None and latest is not None:
        span = (latest - first).total_seconds()
        if span > 0:
            out["steps_an_hour"] = (recent[-1].get("step", 0) - recent[0].get("step", 0)) / (span / 3600.0)
            out["lessons_an_hour"] = (recent[-1].get("lessons", 0) - recent[0].get("lessons", 0)) / (span / 3600.0)
    if fit:
        out["fit"] = writer_fit(judges, out["step"], out["steps_an_hour"], out["hours_left"], now)
    return out


def show_writer(s: dict) -> None:
    sv, rs = s["served"], s["recent_shares"]
    lang, src, form = sv.get("lang", {}), sv.get("source", {}), sv.get("form", {})
    rl, dr, di, fr = rs.get("lang", {}), s["dropped"], s["dist"], s["reservoirs"]
    print(f"THE WRITER   TEXT path   {s['run']}")
    print(f"read at {s['now']}   last line {s['last_at'] or 'none'}   {s['lines']} lines, {s['stretch_lines']} this stretch")
    print("\n1. STATE")
    state = "running" if s["status"] == "running" else f"{s['status']}: {s['reason'] or s['stop_reason'] or 'no reason written'}"
    print(f"  {state}")
    print(f"  step {s['step']}   lessons taught {s['lessons']}   run so far {f(s['hours_run'], 2)} h   RL-7 (14 h) in {f(s['hours_left'], 2)} h")
    print("\n2. SPEED   s a row taken (P1 measured 0.55 s a lesson)")
    print(f"  pace {f(s['pace'], 3)}   steps an hour {f(s.get('steps_an_hour'), 0)}   lessons an hour {f(s.get('lessons_an_hour'), 0)}")
    print("\n3. TRAINING LOSS   fresh lessons; it also falls while the run memorises, so judge by section 6")
    print(f"  last {f(s['loss'], 4)}   lowest this stretch {f(s['loss_min'], 4)}   difficulty d {f(s['d'], 3)}   ramp {s['ramp']}")
    print("\n4. SERVED SINCE THE START   percent")
    print(f"  language   python {f(lang.get('python'))}   c {f(lang.get('c'))}   rust {f(lang.get('rust'))}"
          f"   (last 2,000 lessons: {f(rl.get('python'))} / {f(rl.get('c'))} / {f(rl.get('rust'))})")
    print(f"  source     pages {f(src.get('pages'))}   synthetic {f(src.get('synthetic'))}   real {f(src.get('real'))}")
    print(f"  form       F1 fill {f(form.get('F1'))}   F2 fix-by-force {f(form.get('F2'))}   F3 edit {f(form.get('F3'))}   F4 from scratch {f(form.get('F4'))}")
    print(f"  dropped    too long {dr.get('too_long', 0)}   page short {dr.get('page_short', 0)}   no function {dr.get('no_function', 0)}"
          f"   no change {dr.get('no_change', 0)}   no hole {dr.get('no_hole', 0)}   no row {s['no_row']}")
    print(f"  disturb.   surprises {di.get('surprises', 0)}   noisy codes {di.get('swaps', 0)}   wrong instruction {di.get('d2', 0)}"
          f"   vague {di.get('d3', 0)}   noisy code {di.get('d4', 0)}")
    print("\n5. DATA TRUTH   red line RL-5")
    print(f"  served twice {s['repeated']}   readers died {s['fatal']}   skipped as seen {s['skipped_seen']}   net failures {s['net_fail']}"
          f"   from buffer {s['from_buffer']}")
    print("  waiting    " + "   ".join(f"{k} {v}" for k, v in sorted(fr.items())))
    print(f"  dry        {', '.join(s['dry']) or 'none'}   impatient lessons {s['impatient']}")
    print("\n6. THE JUDGES   48 pages never served; gain in nats over knowing only how often each code occurs")
    print("  step      gain    levels above    level 32 pct (floor)    hard units pct    free writing pct (teacher)")
    for jg in s["judges"][-12:]:
        hard = jg.get("hard_pct") or []
        band = mean(hard[27:40]) if len(hard) >= 48 else None
        free = jg.get("free", {})
        print(f"  {jg.get('step', 0):>6}   {f(jg.get('gain'), 3)}    {jg.get('above', 0)} of 13           "
              f"{f(jg.get('level32_pct'))} ({f(jg.get('floor32'))})              {f(band, 2)}             "
              f"{f(free.get('own_tokens_right'))} ({f(free.get('teacher_tokens_right'))})")
    tail = s["judges"][-1].get("level_gain") if s["judges"] else None
    if tail and len(tail) >= 48 and tail[27] is not None:
        print("  gain a level at the last judge, the taught levels 28 to 40:")
        print("   " + "  ".join(f"{k}:{tail[k - 1]:+.2f}" for k in TAUGHT))
        coarse = [g for g in tail[:27] if g is not None]
        fine = [g for g in tail[27:] if g is not None]
        print(f"  coarse sentinels (1, 7, 14, 21, 27) {f(mean(coarse), 3)}    taught 28 to 40 {f(mean(fine), 3)}")
    print("\n7. MACHINE")
    print(f"  GPU {s['gpu_temp']} C (highest in the window {s['gpu_temp_max']})   {f(s['gpu_gb'], 2)} GB allocated (highest {f(s['gpu_gb_max'], 2)})")
    print(f"\nALERTS (never a stop): {'; '.join(s['alerts']) if s['alerts'] else 'none'}")
    print(f"RED LINE READING: {s['red'] or 'none crossed'}")
    if s["status"] != "running":
        print(f"STOPPED: {s['reason'] or s['stop_reason'] or 'no reason written'}")


# ---- the writer's curve (--curve), 9 December 2026: the judges' lines fitted and read forward ----------------------
FAMILIES = ("straight", "log", "bend")                        # simplest first: a tie goes to the simpler curve
PARAMS = {"straight": 2, "log": 2, "bend": 3}
TAUS = tuple(200.0 * 1.04 ** k for k in range(142))             # the bend curve's turn, in steps: 200 to about 49,000
BEND_MIN = 5                                                  # points before the bend curve may spend its third parameter
TARGETS = {"gain": (1.0,), "level32": (75.0, 90.0), "free": (30.0, 50.0)}
UNITS = {"gain": "nats", "level32": "percent", "free": "percent"}
LABELS = {"gain": "GAIN", "level32": "LEVEL 32 RIGHT", "free": "FREE WRITING"}
DIGITS = {"gain": 3, "level32": 1, "free": 2}
SHAPES = {"straight": "straight (a + b x step)", "log": "log (a + b x ln step)", "bend": "bend (rises, then settles)"}


def linfit(pts) -> dict | None:
    """Least squares y = a + b x over (x, y) points: a, b and the sum of squared misses; None with fewer than two
    points or no spread in x."""
    n = len(pts)
    if n < 2:
        return None
    mx, my = mean([x for x, _ in pts]), mean([y for _, y in pts])
    den = sum((x - mx) ** 2 for x, _ in pts)
    if den <= 0.0:
        return None
    b = sum((x - mx) * (y - my) for x, y in pts) / den
    a = my - b * mx
    return {"a": a, "b": b, "sse": sum((y - a - b * x) ** 2 for x, y in pts), "n": n}


def _bend(pts) -> dict | None:
    """The best bend curve y = a + b exp(-s / tau) over the TAUS grid; None when no tau gives a rising curve (b < 0)."""
    best = None
    for tau in TAUS:
        fit = linfit([(math.exp(-s / tau), y) for s, y in pts])
        if fit is not None and fit["b"] < 0.0 and (best is None or fit["sse"] < best["sse"]):
            best = {**fit, "tau": tau}
    return best


def _sigma2(fit: dict, params: int) -> float:
    """The residual variance: the squared misses over the degrees left. An exact fit leaves none."""
    free = fit["n"] - params
    return fit["sse"] if free <= 0 else fit["sse"] / free


def _curve(kind: str, fit: dict) -> dict:
    return {"kind": kind, "a": fit["a"], "b": fit["b"], "tau": fit.get("tau"), "n": fit["n"], "sse": fit["sse"],
            "rmse": math.sqrt(fit["sse"] / fit["n"]), "asymptote": fit["a"] if kind == "bend" else None}


def _pairs(steps, ys) -> list:
    """(step, value) pairs with a positive step and a number for a value; anything else is left out."""
    return [(float(s), float(y)) for s, y in zip(steps, ys)
            if isinstance(s, (int, float)) and s > 0 and isinstance(y, (int, float)) and not (isinstance(y, float) and math.isnan(y))]


def fit_curve(steps, ys) -> dict | None:
    """The best of three curves through the judges' (step, value): straight (a + b s), log (a + b ln s) and bend
    (a + b exp(-s / tau), b below 0: it rises and settles toward a). A step that is not a positive number, or a value
    that is missing or not a number, is left out. The winner has the least residual variance (_sigma2), so the bend
    curve must earn its third parameter with BEND_MIN points; a tie goes to the simpler curve. None when nothing fits."""
    pts = _pairs(steps, ys)
    out = {"straight": linfit(pts), "log": linfit([(math.log(s), y) for s, y in pts]),
           "bend": _bend(pts) if len(pts) >= BEND_MIN else None}
    out = {k: v for k, v in out.items() if v is not None}
    if not out:
        return None
    best = min(FAMILIES, key=lambda k: _sigma2(out[k], PARAMS[k]) if k in out else float("inf"))
    return {"best": _curve(best, out[best]), "all": {k: _curve(k, out[k]) if out.get(k) else None for k in FAMILIES}}


def curve_at(fit: dict, step: float) -> float:
    """A curve's value at a step (a step above 0: the log curve has no value at 0)."""
    if fit["kind"] == "straight":
        return fit["a"] + fit["b"] * step
    if fit["kind"] == "log":
        return fit["a"] + fit["b"] * math.log(step)
    return fit["a"] + fit["b"] * math.exp(-step / fit["tau"])


def reach_step(fit: dict, target: float):
    """The first step at which a curve reaches a value above its last one; None when it never does (a line that does
    not rise, or a ceiling below the target)."""
    a, b = fit["a"], fit["b"]
    if fit["kind"] == "straight":
        return (target - a) / b if b > 0 else None
    if fit["kind"] == "log":
        return math.exp((target - a) / b) if b > 0 else None
    return -fit["tau"] * math.log((target - a) / b) if b < 0 and 0 < (target - a) / b < 1 else None


def _reach(best: dict, target: float, last_step: float, step_now, steps_an_hour, now) -> dict:
    """Where a curve reaches one target: the step, whether that is far (more than twice the last judged step) and,
    with a pace, the clock time."""
    step = reach_step(best, target)
    clock = (now + timedelta(hours=(step - step_now) / steps_an_hour)).strftime("%m-%d %H:%M") + " if the run went on" if step is not None and steps_an_hour and step >= step_now else None
    return {"target": target, "step": step, "far": step is not None and step > 2.0 * last_step, "clock": clock}


def _line_fit(name: str, steps, ys, step_now, end, steps_an_hour, now) -> dict:
    """One judge line with its best curve, read to `end` (None: no end step known). The give-or-take is the wider of the
    curve's own miss and half the gap between the curves that fit about as well. The line is called fairly sure when
    its last judge sits on its curve, those curves disagree by no more than the curve's own miss, and there are
    BEND_MIN judges or more; else shaky."""
    pts = _pairs(steps, ys)
    line = {"name": name, "unit": UNITS[name], "now": pts[-1][1] if pts else None, "judges": len(pts), "kind": None,
            "rmse": None, "ceiling": None, "at_end": None, "give_or_take": None, "others": {}, "how_sure": "too few judges",
            "reaches": []}
    fit = fit_curve(steps, ys)
    if fit is None:
        return line
    best = fit["best"]
    rivals = [c for c in fit["all"].values() if c and c["rmse"] <= 2.0 * max(best["rmse"], 1e-12)]
    at_end = [curve_at(c, end) for c in rivals] if end else []
    spread = (max(at_end) - min(at_end)) / 2 if len(at_end) >= 2 else 0.0
    tol = max(2.0 * best["rmse"], 1e-9 * max(1.0, abs(line["now"])))
    on_curve = abs(pts[-1][1] - curve_at(best, pts[-1][0])) <= tol and spread <= max(best["rmse"], 1e-12)
    line.update(kind=best["kind"], rmse=best["rmse"], ceiling=best["asymptote"], give_or_take=max(best["rmse"], spread),
                at_end=None if not end else curve_at(best, end),
                others={c["kind"]: curve_at(c, end) for c in rivals if c["kind"] != best["kind"]} if end else {},
                how_sure=("too few judges" if best["n"] < BEND_MIN else "fairly sure" if on_curve else "shaky"))
    line["reaches"] = [_reach(best, t, pts[-1][0], step_now, steps_an_hour, now) for t in TARGETS[name] if t > line["now"]]
    return line


def writer_fit(judges: list, step_now, steps_an_hour, hours_left, now=None) -> dict:
    """The judges' three lines (gain, level 32, free writing), each with its curve, read to the step where the run's
    clock ends. The pace is the run's own (steps an hour over the stretch); with no pace there is no end step, and
    the curves are still shown."""
    now = now or datetime.now()
    end = step_now + steps_an_hour * hours_left if steps_an_hour else None
    cols = {"gain": [j.get("gain") for j in judges], "level32": [j.get("level32_pct") for j in judges],
            "free": [(j.get("free") or {}).get("own_tokens_right") for j in judges]}
    return {"end_step": None if end is None else round(end),
            "end_at": None if end is None else (now + timedelta(hours=hours_left)).strftime("%m-%d %H:%M"),
            "steps_an_hour": steps_an_hour, "hours_left": hours_left,
            "lines": {name: _line_fit(name, [j.get("step") for j in judges], ys, step_now, end, steps_an_hour, now)
                      for name, ys in cols.items()}}


def show_fit(ft: dict) -> None:
    """Section 8: the judges' lines with their curves, read to the end of the run's clock."""
    print("\n8. CURVE AND PREDICTION   a curve fitted to the judges and read forward: a reading, not a promise")
    if ft["end_step"] is None:
        print("  the end step is not known yet (no pace in this window); the curves are still shown")
    else:
        print(f"  the clock ends in {f(ft['hours_left'], 2)} h, at about step {ft['end_step']} (that is {ft['end_at']}), at {f(ft['steps_an_hour'], 0)} steps an hour")
    for ln in ft["lines"].values():
        print("\n".join(_fit_lines(ln)))


def _fit_lines(ln: dict) -> list:
    """The lines of one judge line: its curve, its value at the end, how sure, and what it reaches when."""
    nd = DIGITS[ln["name"]]
    out = [f"  {LABELS[ln['name']]} ({ln['unit']})", f"    now {f(ln['now'], nd)}   judges {ln['judges']}"]
    if ln["kind"] is None:
        return out + ["    too few judges for a curve"]
    out.append(f"    curve: {SHAPES[ln['kind']]}   typical miss {f(ln['rmse'], nd)}")
    if ln["at_end"] is not None:
        out.append(f"    at the end {f(ln['at_end'], nd)}, give or take {f(ln['give_or_take'], nd)}")
        others = ", ".join(f"the {k} curve says {f(v, nd)}" for k, v in ln["others"].items())
        out += [f"    {others}"] if others else []
    if ln["ceiling"] is not None:
        out.append(f"    this curve flattens: it settles near {f(ln['ceiling'], nd)}")
    out.append(f"    {ln['how_sure']}")
    return out + [f"    reaches {f(r['target'], nd)} {(_where(r))}" + ("   (far: a long read past the judges)" if r["far"] else "")
                  for r in ln["reaches"]]


def _where(r: dict) -> str:
    if r["step"] is None:
        return "never on this curve"
    return f"at about step {round(r['step'])}" + (f" ({r['clock']})" if r["clock"] else "")


# -- the loss of every lesson, by kind (docs/design/KIND_LOSS_PLAN_2026-12-11.md) ------------------------------
KINDS = (("form", ("F1", "F2", "F3", "F4")), ("lang", LANGS), ("source", ("pages", "real", "synthetic")),
         ("hole", ("16", "32", "64", "128", "256", "512", "1024")), ("flag", ("swap", "d2", "d3", "d4", "surprise", "own")))
KIND_KEYS = ("cells", "n1", "n2", "first", "last", "se1", "se2", "change", "error", "verdict")


def _kind_log():
    """The kind log's module, imported here: the rest of the tool needs nothing new."""
    root = str(ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    from scripts.writer_exp import kind_loss as KL
    return KL


def kind_pairs():
    """(axis, word) for every kind the log can hold, in a fixed order: a kind that vanished from the data
    keeps its line."""
    return tuple((axis, word) for axis, words in KINDS for word in words)


def kinds_summary(run: Path, width: int) -> dict:
    """The first window of `width` steps against the last one, kind by kind, by the log's own comparison: clean
    lessons, the same languages and levels on both sides, every cell weighing the same. Read-only."""
    KL = _kind_log()
    rows, skipped = KL.rows(run)
    out: dict = {"run": str(run), "width": width, "rows": len(rows), "damaged": skipped, "kinds": {}}
    if not rows:
        out["note"] = f"no {KL.FILE} here: a run from before the kind log, or no row written yet"
        return out
    first, last = rows[0]["step"], rows[-1]["step"]
    start = first - KL.EVERY
    out.update(steps=[first, last], mode=rows[-1].get("mode") or {}, lessons=rows[-1].get("lessons"),
               rejected=rows[-1].get("rejected"), pooled=None)
    out["lies"] = [f"step {r['step']}: {m}" for r in rows for m in KL.lies(r)]       # every row of the stretch
    if last - width <= first:
        out["note"] = (f"run too short for two windows of {width} steps: it needs about {2 * width + KL.EVERY} steps"
                       " of rows. Nothing is compared yet.")
        return out
    out["windows"] = [[start, start + width], [last - width, last]]
    early = KL.window(KL.at(rows, start), KL.at(rows, start + width))
    late = KL.window(KL.at(rows, last - width), rows[-1]["cells"])
    for axis, word in kind_pairs():
        name = f"{axis} {word}"
        if axis != "flag":                       # clean lessons only: what a lesson costs with nothing added
            got = KL.compare(early, late, f"{axis}={word}|", "|clean|")
            out["kinds"][name] = {k: got[k] for k in KIND_KEYS}
        got = KL.compare(early, late, f"{axis}={word}|")     # all the kind's lessons, clean and disturbed
        out["kinds"][name if axis == "flag" else f"{name} all"] = {k: got[k] for k in KIND_KEYS}
    pool = []
    for part in (early, late):
        n = sum(c[0] for k, c in part.items() if k.startswith("form="))
        pool.append(sum(c[1] for k, c in part.items() if k.startswith("form=")) / n if n else None)
    out["pooled"] = pool if None not in pool else None
    return out


def show_kinds(s: dict) -> None:
    where = s["run"].replace(str(ROOT) + "/", "")
    if len(where) > 60:
        where = ".../" + "/".join(Path(where).parts[-2:])
    title = f"THE LOSS OF EVERY LESSON, BY KIND   {where}"
    print(title if len(title) <= 100 else f"THE LOSS OF EVERY LESSON, BY KIND\n{where}")
    if "steps" not in s:
        print(s["note"])
        return
    first, last = s["steps"]
    print(f"rows from step {first} to {last}. Rows {s['rows']}, damaged {s['damaged']}. "
          f"Lessons logged {s['lessons']}, rejected {s['rejected']}.")
    print("Counts agree across kinds: yes" if not s["lies"] else "Counts agree across kinds: NO")
    for lie in s["lies"]:
        print(f"  {lie}")
    mode = s["mode"]
    print(f"mode: one pass {'on' if mode.get('one_pass') else 'off'}, noise {'on' if mode.get('noise') else 'off'}, "
          f"own share {mode.get('own_frac', 0)}")
    if "note" in s:
        print(s["note"])
        return
    (a, b), (c, d) = s["windows"]
    print(f"window 1: after step {a} to {b}. Window 2: after step {c} to {d}.")
    print("Per kind: its mean loss in window 1, in window 2, the change with its error. Two errors decide.")
    print("clean: no disturbance. all: clean and disturbed together. Most lessons here are disturbed.")
    KL = _kind_log()
    for name, k in s["kinds"].items():
        base, cls = (name[:-4], "all") if name.endswith(" all") else (name, "all" if name.startswith("flag") else "clean")
        if k["verdict"] == KL.TOO_FEW:
            print(f"{base:<16}  {cls:<5}  too few: no cell with {KL.MIN_N} lessons in both windows")
            continue
        print(f"{base:<16}  {cls:<5}  {k['first']:>7.3f} -> {k['last']:>7.3f}"
              f"  {k['change']:>+7.3f} +- {k['error']:<6.3f}  {k['verdict']:<7}  cells {k['cells']:>3}  {k['n1']}/{k['n2']}")
    if s["pooled"]:
        print(f"every lesson, mixed: {s['pooled'][0]:.3f} -> {s['pooled'][1]:.3f}. This is the number that moves with the mix.")


E2E_ROW = ("step", "level", "loss", "step_loss", "loss_steps", "right_pct", "s_per_step", "lr", "moved")
E2E_END = ("steps_run", "steps_planned", "seconds", "taught_s", "pace_s_per_step", "peak_gb", "parameters", "dropped_cost", "last_train_loss")
E2E_ARGS = ("budget_minutes", "steps", "row_every", "judge_every", "lr", "new_lr", "warmup", "mlflow")


def _json_file(path: Path):
    """What a JSON file holds, or None when it is not there."""
    return json.loads(path.read_text()) if path.is_file() else None


def _e2e_run(path: str | None) -> Path:
    """The B run folder asked for, or the newest under runs/e2e (by the last write to its rows)."""
    if path:
        return Path(path)
    runs = sorted((ROOT / "runs" / "e2e").glob("*/rows.jsonl"), key=lambda p: p.stat().st_mtime)
    if not runs:
        raise FileNotFoundError("no B run under runs/e2e: give the run folder")
    return runs[-1].parent


def _e2e_side(x: dict) -> dict:
    """One exam: its step and, for each of its two parts (A the exam's lessons, B the judge holes), the holes exact,
    how many were judged, the tokens right, the yardsticks and the verdict."""
    out = {"step": x.get("step"), "seconds": x.get("seconds")}
    for side in ("A", "B"):
        a, ln, w = x[side]["answer"], x[side]["lines"], x[side]["watched"]
        out[side] = {"holes_exact": a["holes_exact"], "judged": a["judged"], "tokens_right": a["tokens_right"]["mean"],
                     "p_right": a["p_right"], "ceiling": ln["ceiling"]["mean"], "blind": ln["blind_guess"]["mean"],
                     "verdict": x[side]["verdict"],
                     "by_form": {k: v["tokens_right"] for k, v in a["by_form"].items()},
                     "by_lang": {k: v["tokens_right"] for k, v in a["by_lang"].items()},
                     "own_codes_right": dict(zip([int(l) for l in w["levels"]], [float(p) for p in w["codes_right_pct"]], strict=True))}
    return out


def _e2e_row(e: dict) -> dict:
    """One exam as a line: the step, the tokens right on each exam, the holes exact on each."""
    a, b = e["A"]["answer"], e["B"]["answer"]
    return {"step": e["step"], "A": a["tokens_right"]["mean"], "B": b["tokens_right"]["mean"],
            "A_exact": a["holes_exact"], "B_exact": b["holes_exact"]}


def e2e_summary(run: Path, exams: int = 8) -> dict:
    """A B run (scripts/writer_exp/e2e_train.py: rows.jsonl, exams.jsonl, exam_final.json, summary.json): the loss
    from the first row to the last, the exam before the first lesson, the exams on the way, the final exam and the
    best reading on the judge holes. The final exam is read from its own file, never taken for the last line of
    exams.jsonl: a run stopped between two exams still has its last reading there."""
    rows, way = read_jsonl(run / "rows.jsonl"), read_jsonl(run / "exams.jsonl")
    args, summ, fin = _json_file(run / "args.json") or {}, _json_file(run / "summary.json"), _json_file(run / "exam_final.json")
    table = [_e2e_row(e) for e in way] + ([_e2e_row(fin)] if fin and not (way and way[-1].get("step") == fin.get("step")) else [])
    loss, end, yard = None, None, None
    if len(rows) >= 2:
        loss = {"first": rows[0]["loss"], "last": rows[-1]["loss"], "fell": bool(rows[-1]["loss"] < rows[0]["loss"])}
    if summ:
        end = {k: summ.get(k) for k in E2E_END}
    if fin:
        yard = {"writer_of_record": fin["B"]["lines"]["writer_of_record_given_1_to_27"]["free"],
                "codebook_own": fin["B"]["lines"]["codebook_own"]["mean"]}
    return {"kind": "e2e", "run": str(run), "state": "finished" if summ else "running",
            "args": {k: args[k] for k in E2E_ARGS if k in args},
            "steps": {"planned": summ.get("steps_planned"), "run": summ.get("steps_run")} if summ
            else {"planned": None, "run": rows[-1]["step"] if rows else 0},
            "last_row": {k: rows[-1].get(k) for k in E2E_ROW} if rows else None,
            "loss": loss, "before": _e2e_side(way[0]) if way and way[0].get("step") == 0 else None,
            "last": _e2e_side(fin) if fin else None,
            "best_B": max(table, key=lambda t: t["B"]) if table else None,
            "n_exams": len(way), "exams": table[-exams:] if exams > 0 else [], "yard": yard, "end": end}


def show_e2e(s: dict) -> None:
    """B's page: the loss, the exams, the final exam, the yardsticks."""
    print(f"B RUN {Path(s['run']).name}: {s['state']}")
    steps = s["steps"]
    print(f"steps: {steps['run']}" + (f" of {steps['planned']} planned" if steps["planned"] else " (the plan is cut at the first row)"))
    loss = s["loss"]
    if loss:
        print(f"loss: {loss['first']} at the first row, {loss['last']} at the last (the mean over every taught level): "
              + ("it fell" if loss["fell"] else "it did NOT fall: the run is no reading"))
    row = s["last_row"]
    if row:
        print(f"last row: step {row['step']}, level {row['level']}, own codes right {row['right_pct']} of 100, "
              f"{row['s_per_step']} s a step")
    before = s["before"]
    if before:
        print(f"before any lesson: exam lessons {before['A']['tokens_right']} of 100, judge holes "
              f"{before['B']['tokens_right']} of 100, {before['B']['holes_exact']} of {before['B']['judged']} exact")
    print("exams (tokens right of 100; the final one included):")
    for t in s["exams"]:
        print(f"  step {t['step']}: lessons {t['A']}, judge holes {t['B']}, {t['B_exact']} of 48 exact")
    best = s["best_B"]
    if best:
        print(f"best on the judge holes: {best['B']} of 100 at step {best['step']}")
    last = s["last"]
    if last:
        print(f"final exam, step {last['step']}")
        print(f"  exam lessons: {last['A']['tokens_right']} of 100 tokens right, {last['A']['holes_exact']} of "
              f"{last['A']['judged']} exact (ceiling {last['A']['ceiling']})")
        print(f"  judge holes: {last['B']['tokens_right']} of 100 tokens right, {last['B']['holes_exact']} of "
              f"{last['B']['judged']} exact (blind {last['B']['blind']})")
        print("  exam lessons by form: " + ", ".join(f"{k} {v}" for k, v in last['A']['by_form'].items()) + " of 100")
        print("  judge holes by language: " + ", ".join(f"{k} {v}" for k, v in last['B']['by_lang'].items()) + " of 100")
        parts = [f"{k}: {v}" for k, v in last['B']['own_codes_right'].items()]
        print("  own codes right by level, the judge holes: " + ", ".join(parts[:6]))
        for i in range(6, len(parts), 6):
            print("      " + ", ".join(parts[i:i + 6]))
    yard = s["yard"]
    if yard:
        print(f"yardsticks on the judge holes: writer of record {yard['writer_of_record']}, the codebook's own "
              f"{yard['codebook_own']} of 100")
    end = s["end"]
    if end:
        print(f"end: {end['steps_run']} steps of {end['steps_planned']} planned, {end['seconds']} s, taught "
              f"{end['taught_s']} s, {end['pace_s_per_step']} s a step, peak {end['peak_gb']} GB, "
              f"{end['parameters']:,} parameters, the dropped levels cost {end['dropped_cost']} of 100")


def show_e2e_or_json(s: dict, as_json: bool) -> None:
    """B's page, or the same numbers as JSON for a program."""
    if as_json:
        print(json.dumps(clean(s), indent=1, allow_nan=False))
    else:
        show_e2e(s)


PRINTER_BAR, PRINTER_FLOOR, PRINTER_FLAT = 80.0, 6.0, (10, 0.5)   # the needle's bar; the floor of the common codes; (exams, tolerance) of "flat"
PRINTER_END = ("steps_run", "examples_seen", "pages_a_second", "seconds", "phase", "parameters", "compiled")
PRINTER_LEVEL = (6, 20)                                             # "level_" and "_codes_right_percent", the two ends of a level's key
PRINTER_STEP_LINE = re.compile(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) IST\] GATEWAY run=\S+: step (\d+): ")
PRINTER_LAUNCH_LINE = re.compile(r"^=== \d{4}-\d\d-\d\d \d\d:\d\d:\d\d launch", re.M)   # the guard's banner, a launch a line


def _r3(x):
    """A reading rounded to three places; None stays None."""
    return None if x is None else round(float(x), 3)


def _printer_run(path: str | None) -> Path:
    """The printer run folder asked for, or the newest under runs/printer (by the last write to its rows)."""
    if path:
        return Path(path)
    runs = sorted((ROOT / "runs" / "printer").glob("*/rows.jsonl"), key=lambda p: p.stat().st_mtime)
    if not runs:
        raise FileNotFoundError("no printer run under runs/printer: give the run folder")
    return runs[-1].parent


def _printer_plan(phases: list) -> list:
    """The phases in order, each budget counted from its own start: the step it begins at and ends at, and the
    last level its lesson asks."""
    out, start = [], 0
    for p in phases:
        n = int(p["max_steps"])
        out.append({"name": str(p["name"]), "budget": n, "from_step": start, "to_step": start + n,
                    "top_level": p.get("set", {}).get("signals.ce_codes.top_level")})
        start += n
    return out


def _printer_phases(path: str | None) -> list:
    """The gym file's phases; a file that cannot be read gives an empty list, never a guess."""
    if not path or not Path(path).is_file():
        return []
    try:
        return _printer_plan(tomllib.loads(Path(path).read_text())["phases"])
    except (KeyError, TypeError, ValueError, OSError):              # a half-written file is among the errors
        return []


def _printer_stamped(pairs: list) -> list:
    out = []
    for when, step in pairs:
        try:
            out.append((int(step), datetime.strptime(when, "%Y-%m-%d %H:%M:%S")))
        except ValueError:
            pass                                                   # a line the power cut in half
    return out


def _printer_clock(path: Path) -> dict:
    """The wall clock of every window, read from the trainer's own stamped lines in run.log: the step and when
    its row was written. A row carries no clock, and its window_seconds is training alone; the log's time holds
    the exam's and the checkpoint's seconds too. Only the lines after the last launch banner count: the minutes
    a relaunch spent dead, or loading, are not training time, and a pace read across them is a lie. So for its
    first window or two after a relaunch the pace is not read at all."""
    text = path.read_text(errors="replace") if path.is_file() else ""
    starts = [m.end() for m in PRINTER_LAUNCH_LINE.finditer(text)]
    if starts:
        text = text[starts[-1]:]
    return dict(_printer_stamped(PRINTER_STEP_LINE.findall(text)))


def _printer_pace(clock: dict, rows: list, window: int, last: int = 10) -> dict:
    """The wall pace over the last windows that have a clock: seconds a step and a window, the exam and the
    checkpoint included. Fewer than two stamped windows: None, never a guess."""
    steps = sorted({r["step"] for r in rows if r.get("step") in clock})
    if len(steps) < 2:
        return {"seconds_a_step": None, "window_seconds": None, "windows": len(steps)}
    first, end = (steps[-last] if len(steps) >= last else steps[0]), steps[-1]
    span = (clock[end] - clock[first]).total_seconds() / (end - first)
    return {"seconds_a_step": span, "window_seconds": span * window, "windows": len(steps)}


def _printer_needle(exams: list) -> dict:
    """The needle over the exams: its last reading and its best, how far it moved over the last PRINTER_FLAT
    exams, and the two things a person must hear: flat (it moved no more than the tolerance) and on its floor."""
    if not exams:
        return {"last": None, "at_step": None, "best": None, "best_step": None, "moved": None, "flat": None, "on_floor": None,
                "bar": PRINTER_BAR}
    vals = [(e["step"], float(e["sketch_codes_right_percent"])) for e in exams]
    n, tol = PRINTER_FLAT
    back = vals[-1 - n] if len(vals) > n else vals[0]
    best = max(vals, key=lambda t: t[1])
    moved = vals[-1][1] - back[1]
    return {"last": _r3(vals[-1][1]), "at_step": vals[-1][0], "best": _r3(best[1]), "best_step": best[0], "moved": _r3(moved),
            "flat": bool(abs(moved) <= tol and len(vals) > n), "on_floor": bool(vals[-1][1] <= PRINTER_FLOOR), "bar": PRINTER_BAR}


def _printer_level(row: dict, k: int):
    return row.get(f"level_{k}_codes_right_percent")


def _printer_levels(row: dict) -> int | None:
    """The codebook's count of levels: the largest level the exam row carries a key for."""
    ks = [int(k[PRINTER_LEVEL[0]:-PRINTER_LEVEL[1]]) for k in row if k.startswith("level_") and k.endswith("_codes_right_percent")]
    return max(ks) if ks else None


def _printer_by_level(row: dict) -> dict:
    """The last exam by level: the mean over the coarse levels (1 to 32) and over the fine ones (33 to 48), each
    over the levels the row holds a reading for; None when it holds none of them."""
    coarse = [v for k in range(1, 33) if (v := _printer_level(row, k)) is not None]
    fine = [v for k in range(33, 49) if (v := _printer_level(row, k)) is not None]
    return {"coarse_1_32": _r3(sum(coarse) / len(coarse)) if coarse else None, "fine_33_48": _r3(sum(fine) / len(fine)) if fine else None}


PRINTER_LEVEL_SIGMA = 3.0   # a level counts as moving only when the change of its typical value is more than this
                            # many times what its own wobble would shift it by chance (the owner, 13 Dec)


def _level_codes(history: list) -> int | None:
    """How many codes a level's reading rests on, read from the smallest step the reading has ever taken over the
    run: 6.25 points is one code in 16. A step under a fifth of a point cannot be told from the rounding: None."""
    uniq = sorted({round(float(v), 2) for v in history})
    gaps = [b - a for a, b in zip(uniq[:-1], uniq[1:], strict=True) if b - a > 0.0]
    grain = min(gaps) if gaps else None
    return round(100.0 / grain) if grain is not None and grain >= 0.2 else None


def _persist(vals: list) -> float:
    """How much of a level a straight line through it leaves over: the correlation of what is left between two
    exams. Near 0 for a level that merely jitters, near 0.9 for one that walks. Never negative, never above 0.9."""
    xs = list(range(len(vals)))
    mx, my = mean(xs), mean(vals)
    vx = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (v - my) for x, v in zip(xs, vals, strict=True)) / vx if vx else 0.0
    res = [v - (my + slope * (x - mx)) for x, v in zip(xs, vals, strict=True)]
    den = sum(r * r for r in res)
    return min(0.9, max(0.0, sum(a * b for a, b in zip(res[:-1], res[1:], strict=True)) / den)) if den > 1e-12 else 0.0


def _level_verdict(vals: list, history: list) -> dict:
    """One level over the window. change: where it began against where it is. net: the change of its typical value,
    the mean of its last third against the mean of its first third, so one jump cannot move it. wobble: the root
    mean square of its change between two exams, less the half of it that is the reading's own noise. bar: what
    its typical value would shift by chance, PRINTER_LEVEL_SIGMA times, widened when the level walks (by its
    persistence). A level moves only when its net beats its bar: up, or down; everything else is flat, however its
    last jump looks. Four exams are the least it is judged on."""
    out = {"first": _r3(vals[0]) if vals else None, "last": _r3(vals[-1]) if vals else None, "change": None, "net": None,
           "wobble": None, "bar": None, "codes": _level_codes(history), "verdict": "not read"}
    if len(vals) < 4:
        return out
    diffs = [b - a for a, b in zip(vals[:-1], vals[1:], strict=True)]
    wobble = (sum(d * d for d in diffs) / len(diffs)) ** 0.5 / 2 ** 0.5
    m = max(1, len(vals) // 3)
    net = mean(vals[-m:]) - mean(vals[:m])
    phi = _persist(vals)
    bar = PRINTER_LEVEL_SIGMA * wobble * (2.0 * (1.0 + phi) / (1.0 - phi) / m) ** 0.5
    verdict = "flat" if abs(net) <= bar else ("up" if net > 0 else "down")
    return dict(out, change=_r3(vals[-1] - vals[0]), net=_r3(net), wobble=_r3(wobble), bar=_r3(bar), verdict=verdict)


def level_trends(exam_rows: list, exams: int = 20, keep: bool = False) -> dict:
    """Each level over the last `exams` exams (the owner, 13 Dec: some levels up, some middle ones down: progress,
    or noise?). A level counts as moving only when the change of its typical value beats its bar (_level_verdict);
    everything else is flat, however big its last jump looks. The levels are those the last exam row carries.
    keep: also each level's readings over the window, for the drawing; never in the JSON. No exam row: an empty
    reading whose count says zero, never a guess."""
    out = {"exams": 0, "from_step": None, "to_step": None, "levels": {}, "up": [], "down": [], "flat": []}
    if keep:
        out["series"] = {}
    rows = exam_rows[-exams:] if exams > 0 else []
    out["exams"] = len(rows)
    if not rows:
        return out
    out["from_step"], out["to_step"] = rows[0].get("step"), rows[-1].get("step")
    ks = sorted({int(k[PRINTER_LEVEL[0]:-PRINTER_LEVEL[1]]) for k in rows[-1]
                 if k.startswith("level_") and k.endswith("_codes_right_percent")})
    for k in ks:
        key = f"level_{k}_codes_right_percent"
        hist = [r[key] for r in exam_rows if r.get(key) is not None]
        vals = hist[-exams:] if exams > 0 else []
        out["levels"][k] = _level_verdict(vals, hist)
        if keep:
            out["series"][k] = vals
    out["up"] = [k for k in ks if out["levels"][k]["verdict"] == "up"]
    out["down"] = [k for k in ks if out["levels"][k]["verdict"] == "down"]
    out["flat"] = [k for k in ks if out["levels"][k]["verdict"] == "flat"]
    return out


def _printer_phase(phases: list, idx, step: int) -> dict:
    """The phase the run is in, by the row's own index; nothing is guessed when the file is not read."""
    cur = phases[idx] if idx is not None and 0 <= idx < len(phases) else None
    return {"index": idx, "name": cur["name"] if cur else None, "of": len(phases) or None, "budget": cur["budget"] if cur else None,
            "step_in_phase": step - cur["from_step"] if cur else None, "left": max(cur["to_step"] - step, 0) if cur else None,
            "top_level": cur["top_level"] if cur else None}


def _printer_road(phase: dict, phases: list, step: int, pace: dict) -> dict:
    """What is ahead: the steps left in the phase the run is in and the hours they take at the present pace, and
    the steps after it. The hours of the later phases are not guessed: a pace is known only for a phase that ran."""
    left = max(phases[-1]["to_step"] - step, 0) if phases else None
    in_phase, s = phase["left"], pace["seconds_a_step"]
    return {"phase_left": in_phase, "phase_hours": round(in_phase * s / 3600, 2) if in_phase is not None and s else None,
            "steps_after": left - in_phase if left is not None and in_phase is not None else None,
            "days_at_this_pace": round(left * s / 86400, 2) if left is not None and s else None}


def _printer_stale(run: Path, window, live: list, now: float) -> float | None:
    """The age of the last row in hours when it is older than three windows: then the run is stopped or stuck.
    None when it is fresh, when no window has been paced, or when there is no row to judge."""
    if not (run / "rows.jsonl").is_file():
        return None
    span = window or (live[-1].get("window_seconds") + 20 if live else None)
    age = (now - (run / "rows.jsonl").stat().st_mtime) / 3600
    return _r3(age) if span and age * 3600 > 3 * span else None


def _printer_beams(rows: list) -> list:
    """The beams that have fired, by name, from the rows' own flags."""
    return sorted({k[5:-6] for r in rows for k, v in r.items() if k.startswith("beam_") and k.endswith("_fired") and v})


def _printer_changes(changes: list) -> dict:
    return {"accepted": sum(bool(c.get("accepted")) for c in changes), "refused": sum(not c.get("accepted") for c in changes)}


def _printer_exam(e: dict) -> dict:
    return {"step": e["step"], "needle": _r3(e["sketch_codes_right_percent"]), "hole_tokens": _r3(e.get("hole_tokens_right_percent")),
            "rouge_l": _r3(e.get("hole_rouge_l_percent")), "text_ppl": _r3(e.get("hole_text_ppl"))}


def _printer_judge(exam_rows: list) -> dict:
    """The paper's judge (14 December 2026, the recipe run): ROUGE-L of the spelled hole against the truth, its best
    and where; the spelled text's perplexity and the true text's own, from the last exam that carries them. A run
    that never measured them reads None, never a zero."""
    none = {"rouge_l": None, "rouge_l_best": None, "rouge_l_best_step": None, "text_ppl": None, "truth_ppl": None}
    scored = [e for e in exam_rows if e.get("hole_rouge_l_percent") is not None]
    if not scored:
        return none
    best = max(scored, key=lambda e: e["hole_rouge_l_percent"])
    return {"rouge_l": _r3(scored[-1]["hole_rouge_l_percent"]), "rouge_l_best": _r3(best["hole_rouge_l_percent"]),
            "rouge_l_best_step": best["step"], "text_ppl": _r3(scored[-1].get("hole_text_ppl")),
            "truth_ppl": _r3(scored[-1].get("truth_text_ppl"))}


def _printer_model_grade(run: Path) -> dict:
    """The model's grade (15 December 2026, the owner: "do it like that"): GLM-5.3-Flash, a bare call, reading what
    the exam kept (scripts/writer_exp/paper_grade.py; grades.jsonl beside the run, a hole a line). The last exam
    graded whole: the mean score of the holes that were read, how many parse and fit, the holes, the step; the best
    and where; the truth's own grade (the calibration); the dollars spent over every line. A run with no grade
    yet reads None, never a zero."""
    none = {"step": None, "score": None, "valid": None, "fits": None, "holes": None, "best": None, "best_step": None,
            "truth_score": None, "dollars": 0.0, "n_exams": 0}
    f = run / "grades.jsonl"
    if not f.is_file():
        return none
    exams, out = {}, {"dollars": 0.0}
    for r in read_jsonl(f):
        out["dollars"] += float(r.get("dollars") or 0.0)
        if r.get("complete"):
            exams.setdefault((int(r["step"]), bool(r.get("calibration"))), []).append(r)
    if not exams:
        return {**none, **out}

    def one(rows: list) -> dict:
        read = [x for x in rows if x.get("scored")]
        return {"score": (sum(x["score"] for x in read) / len(read)) if read else None, "valid": sum(x["valid_code"] for x in read),
                "fits": sum(x["fits"] for x in read), "holes": len(rows), "read": len(read)}

    spelled = sorted((s, one(rs)) for (s, c), rs in exams.items() if not c)
    truth = sorted((s, one(rs)) for (s, c), rs in exams.items() if c)
    out.update(n_exams=len(spelled))
    if spelled:
        s, last = spelled[-1]
        best = max(spelled, key=lambda t: (t[1]["score"] is not None, t[1]["score"] or 0))
        out.update(step=s, **{k: _r3(v) if k == "score" else v for k, v in last.items()},
                   best=_r3(best[1]["score"]), best_step=best[0])
    if truth:
        out["truth_score"] = _r3(truth[-1][1]["score"])
    return {**none, **{k: v for k, v in out.items() if v is not None}}


def _printer_flags(s: dict) -> list:
    """What a person must hear first, in plain words; an empty list when there is nothing to flag."""
    n, out = s["needle"], []
    out = out + ([f"stopped by itself: {s['stop']}"] if s["stop"] else [])
    out = out + ([f"the needle is on the floor ({_n(n['last'])} of 100): the common codes, not learning yet"] if n["on_floor"] else [])
    out = out + ([f"the needle has not moved over the last {PRINTER_FLAT[0]} exams"] if n["flat"] else [])
    out = out + ([f"the last row is {s['stale_hours']} hours old: the run is stopped or stuck"]
                 if s["stale_hours"] is not None and s["state"] == "running" else [])
    return out + ([f"a beam fired: {', '.join(s['beams'])}"] if s["beams"] else [])


def printer_summary(run: Path, exams: int = 8, now: float | None = None, levels: int = 0, plot: Path | None = None) -> dict:
    """A printer run (scripts/writer_exp/printer_train.py: rows.jsonl, run.log, gym.toml, gym_changes.jsonl,
    summary.json): where it is, the lesson it asks, the needle, the pace and the road ahead. A number that cannot
    be read stays None: never a zero, never a guess."""
    rows, args = read_jsonl(run / "rows.jsonl"), _json_file(run / "args.json") or {}
    phases, clock = _printer_phases(args.get("gym_config")), _printer_clock(run / "run.log")
    last = rows[-1] if rows else {}
    exam_rows = [r for r in rows if r.get("sketch_codes_right_percent") is not None]
    live = [r for r in rows if r.get("pages_a_second")]
    stop = (run / "STOP_REASON.txt").read_text().strip() if (run / "STOP_REASON.txt").is_file() else None
    summ = _json_file(run / "summary.json")
    s = {"kind": "printer", "run": str(run), "state": "stopped" if stop else ("finished" if summ else "running"), "stop": stop,
         "steps": {"ceiling": args.get("steps"), "planned": phases[-1]["to_step"] if phases else None, "run": last.get("step", 0),
                   "percent": round(100.0 * last.get("step", 0) / phases[-1]["to_step"], 2) if phases else None},
         "phase": _printer_phase(phases, last.get("gym_phase_index"), last.get("step", 0)),
         "lesson_top_level": last.get("asked_top_level"), "levels": _printer_levels(exam_rows[-1]) if exam_rows else None,
         "window": args.get("window"),
         "needle": _printer_needle(exam_rows), "hole_tokens": _r3(exam_rows[-1].get("hole_tokens_right_percent")) if exam_rows else None,
         "loss": _r3(live[-1].get("train_loss_codes_nats")) if live else None,
         "by_level": _printer_by_level(exam_rows[-1]) if exam_rows else {"coarse_1_32": None, "fine_33_48": None},
         "levels_trend": level_trends(exam_rows, levels, keep=plot is not None) if levels > 0 else None,
         "pace": dict(_printer_pace(clock, rows, int(args.get("window") or 100)), pages_a_second=live[-1]["pages_a_second"] if live else None),
         "stale_hours": None, "beams": _printer_beams(rows), "changes": _printer_changes(read_jsonl(run / "gym_changes.jsonl")),
         "n_exams": len(exam_rows), "exams": [_printer_exam(e) for e in (exam_rows[-exams:] if exams > 0 else [])],
         "judge": _printer_judge(exam_rows),
         "model_grade": _printer_model_grade(run),
         "end": {k: summ.get(k) for k in PRINTER_END} if summ else None}
    s["road"] = _printer_road(s["phase"], phases, s["steps"]["run"], s["pace"])
    s["stale_hours"] = _printer_stale(run, s["pace"]["window_seconds"], live, now or time.time())
    s["flags"] = _printer_flags(s)
    return s


def _n(x, nd: int = 2) -> str:
    """A number for the page; what was not read says so."""
    return "not read" if x is None else str(round(float(x), nd))


def _i(x) -> str:
    """A whole number for the page, thousands apart; what was not read says so."""
    return "not read" if x is None else f"{int(x):,}"


def _printer_kind(s: dict) -> str:
    """B or A, by the last level the lesson asks against the codebook's count; not read when either is missing."""
    top, k = s["lesson_top_level"], s["levels"]
    if not top or not k:
        return "not read"
    return "A, every level" if top >= k else "B, the sketch alone"


def _show_levels(t: dict) -> None:
    """The levels over the window: those that moved, the flat ones, the largest moves among the flat, and the level
    that rests on the fewest codes."""
    print(f"levels over the last {t['exams']} exams (step {_i(t['from_step'])} to {_i(t['to_step'])}): {len(t['levels'])} read, "
          f"{len(t['up'])} up, {len(t['down'])} down, {len(t['flat'])} flat; a level moves only when the change of its typical value beats its bar")
    for k in t["up"] + t["down"]:
        v = t["levels"][k]
        print(f"  level {k}: {v['verdict']}, {v['first']} -> {v['last']}; its typical value moved {sg(v['net'])} (wobble {v['wobble']}, the bar {v['bar']})")
    print(f"  flat: levels {', '.join(str(k) for k in t['flat'])}" if t["flat"] else "  flat: none")
    near = sorted(t["flat"], key=lambda k: -abs(t["levels"][k]["net"] or 0.0))[:3]
    if near:
        print("  the largest moves among the flat, each under its bar: "
              + "; ".join(f"level {k} {sg(t['levels'][k]['net'])} (bar {t['levels'][k]['bar']})" for k in near))
    few = sorted((v["codes"], k) for k, v in t["levels"].items() if v["codes"])
    if few:
        c, k = few[0]
        print(f"  level {k} rests on the fewest codes, {c}: one code is {_n(100.0 / c)} points, so one code moving is what an up or a down looks like there")


SVG_COLORS = {"up": "#1a7f37", "down": "#b42318", "flat": "#5b6470", "not read": "#9aa1ab"}


def _svg_panel(t: dict, k, x0: int, y0: int, pw: int, ph: int, top: int, bottom: int, left: int) -> str:
    """One level's panel: its border, its number, its verdict, its line over the window, the two marks of its typical
    value at the ends of the window, its height scale at the left edge, and how many codes it rests on."""
    v, series = t["levels"][k], t.get("series", {}).get(k, [])
    iw, ih = pw - left - 8, ph - top - bottom
    high = max(series) * 1.08 if series and max(series) > 0 else 1.0

    def px(i: int) -> float:
        return x0 + left + iw * i / max(1, len(series) - 1)

    def py(val: float) -> float:
        return y0 + top + ih * (1.0 - val / high)

    marks = ""
    if series:
        m = max(1, len(series) // 3)
        marks = (f'<line x1="{px(0):.1f}" x2="{px(m - 1):.1f}" y1="{py(mean(series[:m])):.1f}" y2="{py(mean(series[:m])):.1f}" '
                 f'stroke="#1d4ed8" stroke-width="3"/>'
                 f'<line x1="{px(len(series) - m):.1f}" x2="{px(len(series) - 1):.1f}" y1="{py(mean(series[-m:])):.1f}" '
                 f'y2="{py(mean(series[-m:])):.1f}" stroke="#ea580c" stroke-width="3"/>')
    points = " ".join(f"{px(i):.1f},{py(val):.1f}" for i, val in enumerate(series))
    note = (f"rests on {v['codes']} codes; one code is {_n(100.0 / v['codes'])} points" if v["codes"]
            else "rests on more codes than the reading can tell")
    return (f'<g class="panel"><rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#fbfbfb" stroke="#d9dce1"/>'
            f'<text x="{x0 + 8}" y="{y0 + 20}" font-size="15" font-weight="bold" fill="#111">L{k}</text>'
            f'<text x="{x0 + pw - 8}" y="{y0 + 20}" font-size="14" font-weight="bold" fill="{SVG_COLORS[v["verdict"]]}" '
            f'text-anchor="end">{v["verdict"].upper()}</text>'
            f'<polyline points="{points}" fill="none" stroke="#222" stroke-width="1.3"/>{marks}'
            f'<text x="{x0 + left - 5}" y="{y0 + top + ih + 4}" font-size="10" fill="#777" text-anchor="end">0</text>'
            f'<text x="{x0 + left - 5}" y="{y0 + top + 4}" font-size="10" fill="#777" text-anchor="end">{high:.1f}</text>'
            f'<text x="{x0 + 8}" y="{y0 + ph - 8}" font-size="11" fill="#555">{note}</text></g>')


def levels_svg(t: dict) -> str:
    """The levels as one drawing a browser opens: a panel a level, in order. Plain text and no library, so nothing
    here fails on a machine without a plotting package."""
    pw, ph, top, bottom, left, gap, cols = 236, 150, 30, 26, 36, 8, 8
    ks = sorted(t["levels"], key=int)
    width, height = cols * (pw + gap) + gap, 100 + max(1, -(-len(ks) // cols)) * (ph + gap) + gap
    return "\n".join(
        [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
         f'font-family="Atkinson Hyperlegible, Verdana, DejaVu Sans, sans-serif">',
         f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
         f'<text x="14" y="28" font-size="21" font-weight="bold" fill="#111">every level of the printer: step '
         f'{_i(t["from_step"])} to {_i(t["to_step"])}, {_i(t["exams"])} exams</text>',
         '<text x="14" y="50" font-size="13" fill="#222">A level is stamped UP or DOWN only when the change of its '
         'typical value beats what its own jumping explains. Everything else is FLAT.</text>',
         '<text x="14" y="70" font-size="13" fill="#222">Each panel has its own height scale, the two numbers at its '
         'left edge. One exam is one point of the line.</text>',
         '<line x1="14" x2="40" y1="82" y2="82" stroke="#1d4ed8" stroke-width="3"/>'
         '<text x="46" y="86" font-size="12" fill="#222">typical value at the start of the window</text>',
         '<line x1="300" x2="326" y1="82" y2="82" stroke="#ea580c" stroke-width="3"/>'
         '<text x="332" y="86" font-size="12" fill="#222">typical value at the end of it</text>']
        + [_svg_panel(t, k, gap + (i % cols) * (pw + gap), 100 + (i // cols) * (ph + gap), pw, ph, top, bottom, left)
           for i, k in enumerate(ks)]) + "\n</svg>\n"


def _write_levels_picture(t: dict | None, path: Path | None) -> None:
    """The levels as one drawing at the path asked for; the page is told where on its error stream, so a JSON page
    stays pure JSON. Nothing to draw: nothing written, nothing said."""
    if path is None or not t or not t["exams"]:
        return
    path.write_text(levels_svg(t))
    print(f"the levels as a picture: {path}", file=sys.stderr)


def show_printer(s: dict) -> None:
    """The printer's page: what must be heard first, then where the run is, the needle, the pace and the road."""
    st, ph, n, p, r = s["steps"], s["phase"], s["needle"], s["pace"], s["road"]
    print(f"PRINTER RUN {Path(s['run']).name}: {s['state']}")
    flags = s["flags"] or ["nothing to flag"]
    for f in flags:
        print(f"FLAG: {f}")
    plan = f" of {_i(st['planned'])} planned ({_n(st['percent'])} percent; the ceiling {_i(st['ceiling'])})" if st["planned"] else ""
    print(f"now: step {_i(st['run'])}{plan}")
    where = f"phase {_i(ph['index'] + 1)} of {_i(ph['of'])} ({ph['name']}): {_i(ph['step_in_phase'])} steps into its {_i(ph['budget'])}"
    print(where if ph["name"] else "phase: not read from the gym file")
    print(f"the lesson asks levels 1 to {_i(s['lesson_top_level'])} of {_i(s['levels'])}: {_printer_kind(s)}")
    needle = (f"the needle: {_n(n['last'])} of 100 coarse codes right at step {_i(n['at_step'])}; its best {_n(n['best'])} "
              f"at step {_i(n['best_step'])}; the bar is {_i(n['bar'])}, the floor of the common codes about {_i(PRINTER_FLOOR)}")
    print(needle if n["last"] is not None else "the needle: not read (no exam yet)")
    moved = f"over the last {PRINTER_FLAT[0]} exams it moved {_n(n['moved'])}" + (", flat" if n["flat"] else "")
    print(moved if n["moved"] is not None else "")
    j = s["judge"]
    if j["rouge_l"] is not None:
        print(f"the judge (the paper's): the spelled hole's ROUGE-L {_n(j['rouge_l'])} of 100, its best {_n(j['rouge_l_best'])} "
              f"at step {_i(j['rouge_l_best_step'])}; the spelled text's perplexity {_n(j['text_ppl'])} against the "
              f"true text's {_n(j['truth_ppl'])} (lower is better text; read it beside ROUGE-L, repetition scores low too)")
    m = s.get("model_grade") or {}
    if m.get("score") is not None:
        print(f"the model's grade (GLM-5.3-Flash, a bare call, on the holes the exam kept): the spelled hole scores {_n(m['score'])} "
              f"of 10 at step {_i(m['step'])}, {_i(m['valid'])} of {_i(m['holes'])} parse, {_i(m['fits'])} fit; its best {_n(m['best'])} "
              f"at step {_i(m['best_step'])}; the truth graded {_n(m.get('truth_score'))} of 10; {m['n_exams']} exam(s), "
              f"${m['dollars']:.2f} spent")
    else:
        print("the model's grade: none yet (the grader reads the kept exams after a window; it waits out the 12 to 18 curfew)")
    print(f"the hole's tokens: {_n(s['hole_tokens'])} of 100; the loss {_n(s['loss'])} nats a code")
    b = s["by_level"]
    print(f"by level, the last exam: coarse 1 to 32 mean {_n(b['coarse_1_32'])}; fine 33 to 48 mean {_n(b['fine_33_48'])}")
    t = s.get("levels_trend")
    if t and t["exams"]:
        _show_levels(t)
    pace = (f"pace: {_n(p['pages_a_second'], 4)} pages a second; {_n(p['seconds_a_step'])} s a step, a window of {_i(s['window'])} "
            f"updates {_n(p['window_seconds'])} s (the exam and the checkpoint included), over the last {p['windows']} windows")
    print(pace)
    road = (f"the road: this phase has {_i(r['phase_left'])} steps left, about {_n(r['phase_hours'])} hours at this pace; "
            f"{_i(r['steps_after'])} steps stand after it")
    print(road if r["phase_left"] is not None and r["phase_hours"] is not None else "the road: not read (no pace yet, or no gym file)")
    ahead = f"        every phase at this pace: {_n(r['days_at_this_pace'])} days; the fine phases run slower, so the truth is longer"
    print(ahead if r["days_at_this_pace"] is not None else "")
    print("last exams (the needle of 100 coarse codes right; the hole's tokens of 100):")
    for e in s["exams"]:
        more = f", ROUGE-L {_n(e['rouge_l'])}" if e.get("rouge_l") is not None else ""
        print(f"  step {_i(e['step'])}: needle {_n(e['needle'])}, the hole's tokens {_n(e['hole_tokens'])}{more}")
    e = s["end"]
    if e:
        print(f"end: {_i(e['steps_run'])} steps, {_i(e['seconds'])} s, {_n(e['pages_a_second'], 4)} pages a second, phase "
              f"{e['phase']}, {_i(e['parameters'])} parameters, compiled {e['compiled']}")


def show_printer_or_json(s: dict, as_json: bool) -> None:
    """The printer's page, or the same numbers as JSON for a program."""
    if as_json:
        print(json.dumps(clean(s), indent=1, allow_nan=False))
    else:
        show_printer(s)


def show_or_json(s: dict, as_json: bool) -> None:
    """The kinds page, or the same numbers as JSON for a program."""
    if as_json:
        print(json.dumps(clean(s), indent=1, allow_nan=False))
    else:
        show_kinds(s)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run", nargs="?", default=None, help="the run folder (default: the live codebook run; with --writer the live writer run)")
    ap.add_argument("--hours", default="3", help="window for the trend and the buckets: hours, 'seg' = since the last start (default 3; 0 = all)")
    ap.add_argument("--bucket", type=float, default=30.0, help="minutes per bucket (default 30)")
    ap.add_argument("--exams", type=int, default=8, help="how many exams to list (default 8)")
    ap.add_argument("--json", action="store_true", help="print the computed numbers as JSON instead of the page")
    ap.add_argument("--fit-target", default="12-09 00:00", help="where the projection aims, 'MM-DD HH:MM' (default: the Tuesday night of the stop)")
    ap.add_argument("--writer", action="store_true", help="read a TEXT-path writer run (train.jsonl, judge.jsonl, status.json): the writer's page")
    ap.add_argument("--ramp", action="store_true", help="with --writer: also the ramp's history, the brake read as it read itself")
    ap.add_argument("--curve", action="store_true", help="with --writer: also section 8, a curve fitted to each judge line and read to the end of the run's clock")
    ap.add_argument("--kinds", nargs="?", type=int, const=500, default=None, help="the loss of every lesson by kind (kinds.jsonl): the first window of steps against the last; the window in steps (default 500)")
    ap.add_argument("--e2e", action="store_true", help="read a B run (rows.jsonl, exams.jsonl, exam_final.json, summary.json): B's page; the run folder or the newest under runs/e2e")
    ap.add_argument("--printer", action="store_true", help="read a printer run (rows.jsonl, run.log, gym.toml, summary.json): the printer's page; the run folder or the newest under runs/printer")
    ap.add_argument("--levels", type=int, default=0, help="with --printer: each level over the last N exams, up, down or flat against its own wobble (default 0 = off)")
    ap.add_argument("--levels-plot", type=Path, default=None, help="with --levels: also write the levels as one drawing (an SVG a browser opens) at this path")
    a = ap.parse_args(argv)
    hours = a.hours if a.hours == "seg" else (None if float(a.hours) == 0 else float(a.hours))
    if a.kinds is not None and int(a.kinds) < 1:
        ap.error("--kinds takes a window in steps, 1 or more")
    if a.levels < 0:
        ap.error("--levels takes a number of exams, 0 or more")
    if a.levels and not a.printer:
        ap.error("--levels goes with --printer")
    if a.levels_plot is not None and a.levels <= 0:
        ap.error("--levels-plot goes with --levels")
    if a.kinds is not None:
        show_or_json(kinds_summary(Path(a.run) if a.run else ROOT / "runs" / "writer_v1", int(a.kinds)), a.json)
        return 0
    if a.e2e:
        show_e2e_or_json(e2e_summary(_e2e_run(a.run), a.exams), a.json)
        return 0
    if a.printer:
        s = printer_summary(_printer_run(a.run), a.exams, levels=a.levels, plot=a.levels_plot)
        _write_levels_picture(s["levels_trend"], a.levels_plot)
        show_printer_or_json(s, a.json)
        return 0
    if a.writer:
        whours: float | None = None if a.hours == "seg" or hours is None else float(hours)
        s = writer_summary(Path(a.run) if a.run else ROOT / "runs" / "writer_v1", whours, a.ramp, a.curve)
        if a.json:
            print(json.dumps(clean(s), indent=1, allow_nan=False))
        else:
            show_writer(s)
            if a.ramp:
                show_ramp(s["ramp_history"])
            if a.curve:
                show_fit(s["fit"])
        return 0
    if a.curve:
        ap.error("--curve goes with --writer")
    try:
        datetime.strptime(f"2000 {a.fit_target}", "%Y %m-%d %H:%M")
    except ValueError:
        ap.error(f"--fit-target must look like '12-09 00:00', not {a.fit_target!r}")
    s = summarize(Path(a.run) if a.run else ROOT / "runs/codec_v2", hours, a.bucket, a.exams, a.fit_target)
    if a.json:
        print(json.dumps(clean(s), indent=1, allow_nan=False))
    else:
        show(s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
