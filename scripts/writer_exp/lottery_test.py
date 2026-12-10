"""The lottery through the code path (plan: docs/design/WRITER_RECIPE_PLAN_2026-12-09.md, section 10.8).

The judge's free-writing walk, run several times with the codes drawn instead of taken, and three ways of keeping
one try: by the answer key (what a perfect judge could reach), by the writer's own confidence, and by agreement
among the tries. The plain body's lottery of 8 December (`g3_stock_baseline.py`) keeps a try by the same rules.

Three kinds of code, kept apart (the owner, 10 December):
A. REBUILT EXACTLY: `judge_walk` is `Run.free_write` (writer_train.py), statement for statement. The one changed
   statement is the choice of the code, made by `choose(scores, gen)`.
B. THE SAME LOGIC, NEW NAMES: `draw` (the 8 December sampler), `keep_key`, `keep_confidence`,
   `keep_agreement`.
C. NEW: `summarise`, `text_page`, `run`.
"""
from __future__ import annotations

import functools
import time

import numpy as np
import torch

from scripts.writer_exp import p1_codes as P1
from scripts.writer_exp import targets as TG
from scripts.writer_exp.body import autocast_ctx

SEED = 104729                               # a try is seeded SEED + its number: a run repeats, no two tries share a seed
FIRST_TRIES = 8                             # the best of the first so many tries is told beside the best of all
HEADROOM_MUCH, HEADROOM_NONE = 12.0, 5.0    # points of free writing: the best try kept by the key over the plain walk
BLIND_WORKS = 3.0                           # points the better of the two blind keeps must add over the plain walk
KEEPS = ("plain", "best8", "best", "confidence", "agreement")


# ------------------------------------------------------- kind B: the 8 December logic, new names
def draw(scores, gen, temperature=1.0, top_p=0.95):
    """One code a row of `scores` [..., V], the 8 December rule (`g3_stock_baseline._decode`): the row's argmax at
    temperature 0; else a draw from the softmax at that temperature, cut to the top `top_p` mass (a code is kept
    while the mass before it is at most `top_p`). Returns (the codes, the log-probability the plain softmax gave
    each code drawn), both shaped like `scores` without its last axis."""
    scores = scores.float()
    shape = scores.shape
    rows = scores.reshape(-1, shape[-1])
    if temperature <= 0:
        nxt = rows.argmax(-1)
    else:
        sp, si = torch.sort(torch.softmax(rows / temperature, -1), descending=True)
        keep = (sp.cumsum(-1) - sp) <= top_p                # the codes whose share comes before the cut
        reach = keep.sum(-1)
        nxt = torch.empty(rows.shape[0], dtype=torch.long, device=rows.device)
        for n in sorted(set(reach.tolist())):               # the rows are drawn in groups of equal reach, one draw a row
            r = (reach == n).nonzero(as_tuple=True)[0]
            mass = sp[r][keep[r]].reshape(len(r), n)
            col = torch.multinomial(mass / mass.sum(-1, keepdim=True), 1, generator=gen).squeeze(-1)
            nxt[r] = si[r].gather(-1, col[:, None]).squeeze(-1)
    logp = torch.log_softmax(rows, -1).gather(-1, nxt[:, None]).squeeze(-1)
    return nxt.reshape(shape[:-1]), logp.reshape(shape[:-1])


def take_argmax(scores, gen=None):
    """The judge's own choice of a code: the row's argmax. No probability is kept, so none is returned."""
    own = scores.argmax(-1)
    return own, torch.zeros(own.shape, dtype=torch.float32, device=own.device)


def keep_key(tries) -> int:
    """The try with the most tokens right (of equals, the first): what a judge that has seen the answer can keep."""
    return max(range(len(tries)), key=lambda i: tries[i]["right"])


def keep_confidence(tries) -> int:
    """The try the writer was surest of: the highest mean log-probability of its own codes. It has not seen the answer."""
    return max(range(len(tries)), key=lambda i: tries[i]["logp"])


def keep_agreement(tokens) -> int:
    """The try whose decoded tokens agree most with the others', token for token: a judge that has not seen the answer."""
    a = np.asarray(tokens, dtype=np.int64)
    if a.ndim != 2:
        return 0
    agree = (a[:, None, :] == a[None, :, :]).mean(-1).sum(1)
    return int(agree.argmax())


# ---------------------------------------------------------------- kind A: the judge's walk, rebuilt
def judge_walk(t, choose, gen=None):
    """`Run.free_write` (writer_train.py), rebuilt statement for statement: the taught levels with the body's OWN
    codes as the text of the next level; the hole decoded; every second judge page, four pages at a time. The ONE
    changed statement is the choice of the code: `choose(scores, gen)` (the judge's is `take_argmax`, a try's is
    `draw`). Returns what `free_write` counts (own_tokens_right, codes_right_pct, level_codes_right_pct) and, a
    walked page: its tokens right (0 to 1), the mean log-probability of its own codes, its decoded tokens, its codes."""
    import scripts.writer_exp.writer_train as W  # here, not above: the trainer loads this module only when asked

    t.model.eval()
    span, dev, amp = t.judge_span, t.dev, t.amp
    pick = slice(None, None, 2)
    ctxs = t.judge_contexts()[pick]
    pages = t.judge_pages[pick]
    truth = [torch.as_tensor(np.asarray(pg[span.a:span.b], dtype=np.int64), device=dev) for pg in pages]
    own_right, teach_right = [], []
    right, logps, toks, codes_page = [], [], [], []
    codes_right = 0
    per_level = {k: [0, 0] for k in W.TAUGHT}       # the body's own codes equal to the teacher's: [right, units], a level
    cl = [c[pick] for c in TG.split_codes(t.bank_judge, t.levels)]
    for i in range(0, len(pages), 4):
        sl = slice(i, i + 4)
        codes = [c[sl].clone() for c in cl]
        ctx = torch.as_tensor(ctxs[sl], device=dev)
        want = torch.stack(truth[sl])
        lp_sum, lp_n = torch.zeros(want.shape[0], device=dev), 0
        for k in range(W.TAUGHT[0], W.TAUGHT[-1] + 1):
            with torch.no_grad():
                z = P1.cum_latent(t.rel.model.vq, codes, k - 1)
                hole = P1.hole_input(t.rel, "text", z, span, dev, amp)
                u, places = P1.unit_rows(t.levels[k - 1], W.FRAME, span)
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                    scores = P1.code_logits(t.model, t.head, None, "text", ctx, hole, torch.as_tensor(places, device=dev), k - 1)
            own, lp = choose(scores, gen)
            codes[k - 1][:, torch.as_tensor(u, device=dev)] = own
            hits = int((own == cl[k - 1][sl][:, torch.as_tensor(u, device=dev)]).sum())
            codes_right += hits
            per_level[k][0] += hits
            per_level[k][1] += int(own.numel())
            lp_sum, lp_n = lp_sum + lp.sum(-1).float(), lp_n + int(own.shape[1])
        with torch.no_grad(), autocast_ctx(dev, amp):
            own_t = TG.readout_tokens(t.rel.model, P1.cum_latent(t.rel.model.vq, codes, W.TAUGHT[-1])[:, span.a:span.b])
            teach_t = TG.readout_tokens(t.rel.model, P1.cum_latent(t.rel.model.vq, [c[sl] for c in cl], W.TAUGHT[-1])[:, span.a:span.b])
        own_right.append(float((own_t == want).float().mean()))
        teach_right.append(float((teach_t == want).float().mean()))
        right += [float(x) for x in (own_t == want).float().mean(-1)]
        logps += [float(x) / max(1, lp_n) for x in lp_sum]
        toks += [tk.tolist() for tk in own_t]
        codes_page += [[c[b].clone() for c in codes] for b in range(want.shape[0])]
    t.model.train()
    return {"own_tokens_right": round(100.0 * float(np.mean(own_right)), 2),
            "teacher_tokens_right": round(100.0 * float(np.mean(teach_right)), 2), "levels": list(W.TAUGHT),
            "pages": len(pages),
            "codes_right_pct": round(100.0 * codes_right / max(1, sum(int(cl[k - 1].numel()) for k in W.TAUGHT)), 3),
            "level_codes_right_pct": [round(100.0 * per_level[k][0] / max(1, per_level[k][1]), 2) for k in W.TAUGHT],
            "right": right, "logp": logps, "tokens": toks, "codes": codes_page}


# ----------------------------------------------------------------------------------- kind C: new
def _pct(values) -> float:
    return round(100.0 * float(np.mean(values)), 2) if len(values) else 0.0


def _five(p: dict, first: int) -> dict:
    """One page's tokens right under the five keeps."""
    tries = [{"right": r, "logp": l} for r, l in zip(p["right"], p["logp"])]
    return {"plain": p["plain"], "best8": max(p["right"][:first]), "best": max(p["right"]),
            "confidence": p["right"][keep_confidence(tries)], "agreement": p["right"][keep_agreement(p["tokens"])]}


def summarise(pages: list, samples=None, temperature=1.0, top_p=0.95, first: int = FIRST_TRIES) -> dict:
    """Tokens right as the mean a page (percent) and whole holes exact (percent), for the five keeps: the plain walk,
    the best of the first `first` tries kept by the key, the best of all, the try kept by confidence, the try kept
    by agreement; a language at a time; the pages where some try beat the plain walk; then the two readings of
    section 10.8 by the rule fixed before any number: headroom and the blind picker."""
    if not pages:
        raise ValueError("no page was walked")
    five = [_five(p, first) for p in pages]
    out = {"pages": len(pages), "samples": int(samples if samples is not None else len(pages[0]["right"])),
           "temperature": temperature, "top_p": top_p, "tries_per_page": first}
    for keep in KEEPS:
        out[keep] = _pct([f[keep] for f in five])
        out[keep + "_exact"] = _pct([1.0 if f[keep] >= 1.0 else 0.0 for f in five])
    out["langs"] = {}
    for lang in sorted({str(p["lang"]) for p in pages}):
        mine = [f for p, f in zip(pages, five) if str(p["lang"]) == lang]
        out["langs"][lang] = {"pages": len(mine), **{keep: _pct([f[keep] for f in mine]) for keep in KEEPS}}
    out["pages_better"] = sum(1 for f in five if f["best"] > f["plain"] + 1e-9)
    out["headroom"] = round(out["best"] - out["plain"], 2)
    out["blind"] = round(max(out["confidence"], out["agreement"]) - out["plain"], 2)
    out["headroom_reading"] = "much" if out["headroom"] >= HEADROOM_MUCH else ("none" if out["headroom"] < HEADROOM_NONE else "thin")
    out["blind_reading"] = "works" if out["blind"] >= BLIND_WORKS else "cannot"
    out["rule"] = {"headroom_much": HEADROOM_MUCH, "headroom_none": HEADROOM_NONE, "blind_works": BLIND_WORKS}
    return out


def text_page(s: dict) -> str:
    """The page for the owner: the five walks, a language at a time, the rule as it was written, the two readings."""
    n = s["samples"]
    lines = [(f"THE LOTTERY THROUGH THE CODE PATH  (step {s.get('step')}, {s['pages']} pages never served, "
              f"{n} tries at temperature {s['temperature']}, top-p {s['top_p']})"), "",
             "Tokens right out of 100 on unseen pages (the mean a page):"]
    for keep, name in (("plain", "the plain walk (the judge's own)"),
                       ("best8", f"the best of {s.get('tries_per_page', FIRST_TRIES)} (its first tries), kept by the answer key"),
                       ("best", f"the best of {n}, kept by the answer key"),
                       ("confidence", "the try kept by the writer's own confidence"),
                       ("agreement", "the try kept by agreement among the tries")):
        lines.append(f"  {name:50s} {s[keep]:6.2f}   whole holes exact {s[keep + '_exact']:5.1f}")
    lines += ["", f"Pages where some try beat the plain walk: {s['pages_better']} of {s['pages']}", "",
              "A language at a time (plain / best / confidence / agreement):"]
    for lang, v in s["langs"].items():
        lines.append(f"  {lang}:  {v['pages']:2d} pages   {v['plain']:6.2f} / {v['best']:6.2f} / "
                     f"{v['confidence']:6.2f} / {v['agreement']:6.2f}")
    lines += ["", f"The teacher's own codes read through the last taught level: {s.get('teacher')} (the hand).",
              f"The plain walk's own codes equal to the teacher's: {s.get('codes_right_pct')} of 100.", "",
              (f"The rule, written before the numbers: headroom {HEADROOM_MUCH:g} points or more is much, "
               f"under {HEADROOM_NONE:g} is none; a blind picker {BLIND_WORKS:g} points or more works."), "",
              (f"Headroom (the best of {n} kept by the key, over the plain walk): {s['headroom']:+.2f} points. "
               f"Reading: {s['headroom_reading']}."),
              (f"The blind picker (the better of confidence and agreement, over the plain walk): {s['blind']:+.2f} points. "
               f"Reading: {s['blind_reading']}."), "",
              "The figure kept by the key is an upper bound with a perfect judge. It is not what a loop would reach.", ""]
    return "\n".join(lines)


def _add_try(walked: list, w: dict) -> None:
    """One try's readings go onto its pages: the tokens right, the confidence, the decoded tokens."""
    for p, r, lp, tk in zip(walked, w["right"], w["logp"], w["tokens"]):
        p["right"].append(r)
        p["logp"].append(lp)
        p["tokens"].append(tk)


def run(t, samples, temperature=1.0, top_p=0.95) -> dict:
    """The flag --lottery: one plain walk (the judge's own, the argmax), then `samples` tries, a seed a try, each
    on the judge's own pages; then `summarise`. It judges nothing: the judge's row keeps the block beside its own
    readings. The tries come back without their tokens (a page a try: its tokens right and its confidence)."""
    if int(samples) < 1:
        raise ValueError("the lottery needs one try or more")
    t0 = time.time()
    temperature, top_p = float(temperature), float(top_p)
    plain = judge_walk(t, take_argmax)
    walked = [{"lang": str(t.judge_langs[i]), "plain": r, "right": [], "logp": [], "tokens": []}
              for i, r in zip(range(0, len(t.judge_pages), 2), plain["right"])]
    for s in range(int(samples)):
        gen = torch.Generator(device=t.dev).manual_seed(SEED + s)
        _add_try(walked, judge_walk(t, functools.partial(draw, temperature=temperature, top_p=top_p), gen))
    out = summarise(walked, samples=int(samples), temperature=temperature, top_p=top_p)
    out.update(step=getattr(t, "step", None), own_tokens_right=plain["own_tokens_right"], teacher=plain["teacher_tokens_right"],
               codes_right_pct=plain["codes_right_pct"], level_codes_right_pct=plain["level_codes_right_pct"],
               tries=[{k: v for k, v in p.items() if k != "tokens"} for p in walked],
               seconds=round(time.time() - t0, 1))
    return out


if __name__ == "__main__":
    raise SystemExit("this module is run by the trainer's flag --lottery; it has no command of its own")
