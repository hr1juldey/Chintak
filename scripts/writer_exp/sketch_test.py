"""The sketch test and its ladder (plan: docs/design/FIRST_TESTS_ROAD2_ROAD3_PLAN_2026-12-11.md, tests 21, 21b and 23).

The plain body writes a hole as text; the teacher encodes the page with that draft in it; the draft's codes are laid
under the writer's hand on the sketch levels (the taught band's first five); the writer writes only what comes after
them. Beside it, on the same pages: the true sketch alone and written on; the page's own hole carried through the whole
road (the check: a true draft must change nothing); a true sketch with a share of its codes drawn again at random (the
ladder); and the loop, where what the writer wrote is encoded and laid under its hand again, round on round.

Three kinds of code, kept apart (the owner, 10 December):
A. REBUILT EXACTLY: `walk` is the judge's free-writing walk (`Run.free_write`, `Run.map_cascade`): the three calls of a
   level, made through `Run.score_level`. `text_of` is the same walk's readout.
B. THE SAME LOGIC, NEW NAMES: `damaged` is `map_test.corrupt` with the damage kept to the hole's units (the same order
   of draws on the same seed).
C. NEW: `hole_units`, `with_draft`, `agrees`, `page_with`, `encode`, `draft`, `pass_`, `summarise`, `verdict`,
   `text_page`, `write`.
It imports no trainer.

The rules were written before any number (the plan, tests 21, 21b and 23): the draft's codes at the sketch levels must
equal the truth's TIMES as often as the writer's own do, and a sketch made of them must read GAIN points above the
writer's own first answer; a true sketch with 25 of 100 codes wrong must still read above RUNG, alone; a round of the
loop is ABOVE round 0 when it reads LOOP_GAIN points higher.

Measured by the break-tests on 11 December (a scratch copy of the code, the suite green before and after): 38 breaks in
this module and 7 in the trainer's switch, every one caught by `tests/test_sketch_test.py`, none skipped, both files
restored byte for byte. The breaks are named after their faults in `sketch_breaks_module.json` and
`sketch_breaks_trainer.json` (scratch); a fault the lists do not hold can still be unseen.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from scripts.writer_exp import p1_codes as P1
from scripts.writer_exp import targets as TG
from scripts.writer_exp.body import autocast_ctx

SEED = 20261211                  # every batch of the ladder draws from this seed: a run repeats, batch beside batch
DEPTH = 5                        # the sketch is the taught band's first DEPTH levels (28 to 32); the writer writes the rest
LADDER = (10, 25, 50, 75, 100)   # of 100 codes of the true sketch, this many are drawn again at random
TIMES = 3.0                      # the draft's agreement against the writer's own
GAIN = 5.0                       # points of free writing a sketch must add over the writer's own first answer
RUNG = 70.0                      # a true sketch with 25 of 100 codes wrong must read above this, alone
LOOP_GAIN = 5.0                  # a round of the loop is ABOVE round 0 when it reads this much higher


def mean(xs):
    """The mean a page, to two decimals; None when nothing was read."""
    return round(float(np.mean(xs)), 2) if len(xs) else None


# ---------------------------------------------------------------- kind C: the draft's codes under the writer's hand
def hole_units(levels, frame, span, kmax, unit_rows):
    """The units that touch the hole, a level 1 to kmax: the hole's own rows at that level (`P1.unit_rows`)."""
    return {k: np.asarray(unit_rows(levels[k - 1], frame, span)[0], dtype=np.int64) for k in range(1, kmax + 1)}


def with_draft(given, per, units, hi, lo=1):
    """A copy of `given` (a code tensor a level) whose codes at the hole's units, on levels lo to hi, are the draft's
    (`per`: the teacher's codes of the draft page, split a level). Nothing else moves."""
    out = [c.clone() for c in given]
    for k in range(lo, hi + 1):
        u = torch.as_tensor(units[k], device=out[k - 1].device)
        out[k - 1][:, u] = per[k - 1][:, u].to(out[k - 1].dtype)
    return out


def damaged(given, units, lo, hi, rate, gen, n_codes):
    """A copy of `given` where, on levels lo to hi, a share `rate` of the HOLE's codes is drawn again uniformly from 0
    to n_codes - 1 (`map_test.corrupt`'s rule and order of draws, on the hole's units only). At rate 0 the copy is the
    original, value for value."""
    out = [c.clone() for c in given]
    for k in range(lo, hi + 1):
        u = torch.as_tensor(units[k], device=out[k - 1].device)
        sub = out[k - 1][:, u]
        mask = torch.rand(sub.shape, generator=gen, device=sub.device) < rate
        sub[mask] = torch.randint(0, n_codes, (int(mask.sum()),), generator=gen, device=sub.device)
        out[k - 1][:, u] = sub
    return out


def agrees(per_a, per_b, units, ks):
    """`[right, units]` a level in ks, over every page: the codes of `per_a` equal to `per_b`'s at the hole's units."""
    out = {}
    for k in ks:
        u = torch.as_tensor(units[k], device=per_a[k - 1].device)
        same = per_a[k - 1][:, u] == per_b[k - 1][:, u]
        out[k] = [int(same.sum()), int(same.numel())]
    return out


def page_with(page, text, span):
    """The page with `text` in its hole; every token outside the hole is the page's own."""
    page = np.asarray(page, dtype=np.int64)
    return np.concatenate([page[:span.a], np.asarray(text, dtype=np.int64), page[span.b:]])


# ---------------------------------------------------------------- kind A: the judge's walk
def walk(run, given, j, last, ctx, span):
    """The judge's own walk from level j to `last` (`Run.free_write`, `Run.map_cascade`): the body's own code at the
    hole's units, level on level, on its own codes below. The three calls of a level are `Run.score_level`'s."""
    codes = [c.clone() for c in given]
    for k in range(j, last + 1):
        own, _, u = run.score_level(codes, k, ctx, span)
        codes[k - 1][:, u] = own
    return codes


def text_of(run, codes, last, span):
    """The hole's tokens as `codes` read out through level `last` (`Run.free_write`'s own readout)."""
    with torch.no_grad(), autocast_ctx(run.dev, run.amp):
        t = TG.readout_tokens(run.rel.model, P1.cum_latent(run.rel.model.vq, codes, last)[:, span.a:span.b])
    return t.cpu().numpy()


def encode(run, pages):
    """The teacher's codes of `pages` (the judge's own encoder, `P1.encode_bank`): a row a page, the levels side by side."""
    return P1.encode_bank(run.rel, np.stack([np.asarray(pg, dtype=np.int64) for pg in pages]), run.dev, run.amp)


def draft(run, ctxs, pages, span):
    """The plain body's draft of each hole (`Run.fill_raw`: greedy, the LoRA scales at zero while it writes), and the
    teacher's codes of the page with that draft in its hole."""
    n = span.b - span.a
    texts = [np.asarray(run.fill_raw(ctx, n), dtype=np.int64)[:n] for ctx in ctxs]
    return texts, encode(run, [page_with(pg, tx, span) for pg, tx in zip(pages, texts)])


# ---------------------------------------------------------------- the pass
def read_written(run, given, j, ctx, want, last, span):
    """The hole's tokens right after the writer writes from level j to the last, read out at the last."""
    return run.read_pct(walk(run, given, j, last, ctx, span), last, want, span)


def new_keep(rounds, lo, kmax):
    """Empty ledgers: a reading a page, a list a reading."""
    return {"true": {"sketch": [], "finish": []}, "check": {"sketch": [], "finish": []},
            "ladder": {x: {"sketch": [], "finish": []} for x in LADDER},
            "draft": {"tokens": [], "agree": {k: [0, 0] for k in range(1, kmax + 1)}, "sketch": [], "finish": []},
            "loop": {"tokens": [[] for _ in range(rounds + 1)], "sketch": [[] for _ in range(rounds)]} if rounds else None}


def draft_of(run, given, ctx, want, pages, ctxs, units, lo, kmax, fin, last, span):
    """The draft of one batch: its own tokens right, its agreement with the truth a level, and what it reads laid under
    the writer (alone, and written on)."""
    texts, idx = draft(run, ctxs, pages, span)
    per = TG.split_codes(idx, run.levels)
    under = with_draft(given, per, units, kmax)
    return {"tokens": [100.0 * float((tx == tr[:len(tx)]).mean())
                       for tx, tr in zip(texts, want.cpu().numpy())],
            "agree": agrees(per, given, units, range(1, kmax + 1)),
            "sketch": run.read_pct(under, kmax, want, span),
            "finish": read_written(run, under, fin, ctx, want, last, span)}


def loop_of(run, given, ctx, want, pages, units, lo, kmax, fin, last, span, rounds, keep):
    """Round 0 is today's writing. Each round after it: the text the writer left is put into the page, the teacher
    encodes it, its codes are laid under the sketch, and the writer writes again."""
    truth = want.cpu().numpy()
    text = text_of(run, walk(run, given, lo, last, ctx, span), last, span)
    keep["tokens"][0] += [100.0 * float((tx == tr).mean()) for tx, tr in zip(text, truth)]
    for r in range(rounds):
        per = TG.split_codes(encode(run, [page_with(pg, tx, span) for pg, tx in zip(pages, text)]), run.levels)
        under = with_draft(given, per, units, kmax)
        keep["sketch"][r] += run.read_pct(under, kmax, want, span)
        text = text_of(run, walk(run, under, fin, last, ctx, span), last, span)
        keep["tokens"][r + 1] += [100.0 * float((tx == tr).mean()) for tx, tr in zip(text, truth)]


def one_batch(run, i, ctxs, pages, cl, units, band, keep):
    """One batch of up to four pages: the truth, the check, the ladder, the draft, and the loop when it is asked for."""
    sl = slice(i, i + 4)
    span = run.judge_span
    lo, kmax, fin, last = band
    ctx = torch.as_tensor(ctxs[sl], device=run.dev)
    given = [c[sl] for c in cl]
    want = torch.stack([torch.as_tensor(np.asarray(pg[span.a:span.b], dtype=np.int64), device=run.dev) for pg in pages[sl]])
    keep["true"]["sketch"] += run.read_pct(given, kmax, want, span)
    keep["true"]["finish"] += read_written(run, given, fin, ctx, want, last, span)
    check = with_draft(given, TG.split_codes(encode(run, pages[sl]), run.levels), units, kmax)
    keep["check"]["sketch"] += run.read_pct(check, kmax, want, span)
    keep["check"]["finish"] += read_written(run, check, fin, ctx, want, last, span)
    gen = torch.Generator(device=run.dev).manual_seed(SEED)
    for x in LADDER:
        codes = damaged(given, units, lo, kmax, x / 100.0, gen, run.n_codes)
        keep["ladder"][x]["sketch"] += run.read_pct(codes, kmax, want, span)
        keep["ladder"][x]["finish"] += read_written(run, codes, fin, ctx, want, last, span)
    d = draft_of(run, given, ctx, want, pages[sl], ctxs[sl], units, lo, kmax, fin, last, span)
    keep["draft"]["tokens"] += d["tokens"]
    keep["draft"]["sketch"] += d["sketch"]
    keep["draft"]["finish"] += d["finish"]
    for k, ru in d["agree"].items():
        keep["draft"]["agree"][k] = [keep["draft"]["agree"][k][0] + ru[0], keep["draft"]["agree"][k][1] + ru[1]]
    if keep["loop"] is not None:
        loop_of(run, given, ctx, want, pages[sl], units, lo, kmax, fin, last, span, len(keep["loop"]["sketch"]), keep["loop"])


def pass_(run, n, rounds, taught, frame, own):
    """The whole test on the free writing's own pages (every second judge page), the first `n` of them (all of them when
    `n` is past the end). `taught`: the trainer's taught band; `own`: the writer's own first answer (`free`) and its own
    agreement at the sketch levels (`agree`), from the judge's row; `rounds` above 0 adds the loop."""
    t0 = time.time()
    span, lo = run.judge_span, taught[0]
    band = (lo, lo + DEPTH - 1, lo + DEPTH, taught[-1])
    pick = slice(None, None, 2)
    ctxs, pages = run.judge_contexts()[pick][:n], run.judge_pages[pick][:n]
    cl = [c[pick][:n] for c in TG.split_codes(run.bank_judge, run.levels)]
    units = hole_units(run.levels, frame, span, band[1], P1.unit_rows)
    keep = new_keep(rounds, band[0], band[1])
    for i in range(0, len(pages), 4):
        one_batch(run, i, ctxs, pages, cl, units, band, keep)
    res = summarise(keep, band, own)
    res["seconds"] = round(time.time() - t0, 1)
    return res


def summarise(keep, band, own):
    """The readings: the mean a page, and the verdict by the rules written before the numbers."""
    lo, kmax, fin, _ = band
    agree = keep["draft"]["agree"]

    def pooled(ks):
        return [sum(agree[k][0] for k in ks), sum(agree[k][1] for k in ks)]

    def share(ru):
        return round(100.0 * ru[0] / max(1, ru[1]), 2)

    res = {"pages": len(keep["true"]["sketch"]), "sketch_levels": list(range(lo, kmax + 1)), "written_from": fin,
           "true": {"sketch_alone": mean(keep["true"]["sketch"]), "finish": mean(keep["true"]["finish"])},
           "check": {"sketch_alone": mean(keep["check"]["sketch"]), "finish": mean(keep["check"]["finish"])},
           "ladder": [{"wrong": x, "sketch_alone": mean(keep["ladder"][x]["sketch"]),
                       "finish": mean(keep["ladder"][x]["finish"])} for x in LADDER],
           "draft": {"tokens_right": mean(keep["draft"]["tokens"]),
                     "agreement": {"levels": {k: share(agree[k]) for k in agree}, "sketch": share(pooled(range(lo, kmax + 1))),
                                  "all": share(pooled(range(1, kmax + 1)))},
                     "sketch_alone": mean(keep["draft"]["sketch"]), "finish": mean(keep["draft"]["finish"])},
           "loop": None}
    if keep["loop"] is not None:
        res["loop"] = {"rounds": len(keep["loop"]["sketch"]), "tokens_right": [mean(x) for x in keep["loop"]["tokens"]],
                       "sketch_alone": [mean(x) for x in keep["loop"]["sketch"]]}
    res["verdict"] = verdict(res, own)
    return res


def verdict(res, own):
    """The readings by the rules written before the numbers (the plan, tests 21, 21b and 23)."""
    d = res["draft"]
    times = d["agreement"]["sketch"] / max(1e-9, own["agree"])
    adds = d["sketch_alone"] - own["free"]
    rung = res["ladder"][1]["sketch_alone"]
    loop = "not run"
    if res["loop"] is not None:
        gain = res["loop"]["tokens_right"][1] - res["loop"]["tokens_right"][0]
        loop = f"round 1 against round 0, {gain:+.2f}: " + ("ABOVE" if gain >= LOOP_GAIN else "BELOW" if gain <= -LOOP_GAIN else "LEVEL")
    return {"draft_agrees": f"{times:.2f} times the writer's own agreement: " + ("HOLDS" if times >= TIMES else "NO"),
            "draft_sketch": f"{adds:+.2f} over the writer's own first answer: " + ("ADDS" if adds >= GAIN else "DOES NOT ADD"),
            "draft_is_a_sketch": "YES" if times >= TIMES and adds >= GAIN else "NO",
            "rung_25": f"a true sketch with 25 of 100 codes wrong reads {rung:.2f} alone: " + ("HOLDS" if rung > RUNG else "NO"),
            "loop": loop}


def text_page(res, own, verdict_, head):
    """One page for the owner: what is given and what it reads, the ladder, the draft, the loop, the verdict."""
    def two(x):
        return "  none" if x is None else f"{x:6.2f}"

    lo, kmax = res["sketch_levels"][0], res["sketch_levels"][-1]
    lines = [head,
             f"tokens right of 100 in the judge's hole, the mean a page, on {res['pages']} pages",
             f"in {res['seconds']} s. The rules were written before the numbers.", "",
             "WHAT IS GIVEN -> WHAT IT READS",
             f"  the true sketch (levels {lo} to {kmax}) alone .......... {two(res['true']['sketch_alone'])}",
             f"  the same, written on from {res['written_from']} to 40 .......... {two(res['true']['finish'])}",
             f"  the writer's own first answer today ................... {two(own['free'])}",
             f"  the check: the true hole carried through the road ... {two(res['check']['sketch_alone'])}, written on {two(res['check']['finish'])}",
             "",
             "THE LADDER: of 100 codes of the true sketch, this many drawn again at random"]
    lines += [f"  {rung['wrong']:3d} wrong: alone {two(rung['sketch_alone'])}, written on {two(rung['finish'])}" for rung in res["ladder"]]
    d = res["draft"]
    lines += ["",
              "THE DRAFT: the plain body writes the hole as text. The teacher encodes the page.",
              f"  The draft's codes are laid under the writer on levels {lo} to {kmax}.",
              f"  the draft's own tokens right ........................ {two(d['tokens_right'])}",
              f"  its codes equal to the truth's, sketch levels ....... {d['agreement']['sketch']:6.2f} % (writer's own: {own['agree']:.2f} %)",
              f"  laid under the writer: alone ......................... {two(d['sketch_alone'])}",
              f"  the same, written on ................................. {two(d['finish'])}",
              "",
              "THE LOOP: round 0 is today's writing; each round is given what the last one wrote"]
    if res["loop"] is None:
        lines.append("  not run")
    else:
        lines.append(f"  round 0, the writer's own text ...................... {two(res['loop']['tokens_right'][0])}")
        lines += [f"  round {r + 1}: its sketch alone {two(s)}, written on {two(t)}" for r, (s, t) in enumerate(zip(res["loop"]["sketch_alone"], res["loop"]["tokens_right"][1:]))]
    lines += ["", "THE VERDICT"] + [f"  {k}: {v}" for k, v in verdict_.items()]
    return "\n".join(lines) + "\n"


def write(out, text):
    """The page under the run's examples, as `sketch.txt`; its path."""
    path = Path(out) / "examples"
    path.mkdir(parents=True, exist_ok=True)
    (path / "sketch.txt").write_text(text)
    return path / "sketch.txt"
