"""G0: the repair loop's two rates, and the selective rule (design section 7).

Given the readout tokens of pages and the truth, the frozen body proposes a token at every position t = 1..1023
from the readout text as causal context, and gives the probability of the readout's own token there.

  fix rate       = (readout wrong and proposal == truth) / (readout wrong)
  false-fix rate = (readout right and proposal != truth) / (readout right)
  selective(tau) = the same two rates over the positions where the proposal differs from the readout AND the
                   readout token's probability under the body is below tau

Names are counted separately: a position is a name when its TRUE token, as a string (the tokenizer's piece with
its leading space marker removed), is identifier characters only, starts with a letter or underscore and is not a
Python keyword. A cheap definition: it cannot tell a C or Rust keyword, and a piece that continues an identifier
counts too. Position 0 has no causal context and is left out of every rate.

Script: --release, --data, --pages (per language), --out. Gate: go on if fix rate >= 0.5 with false-fix <= 0.001.
"""
from __future__ import annotations

import argparse
import json
import keyword
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.writer_exp import release as R  # noqa: E402
from scripts.writer_exp import data as DT  # noqa: E402
from scripts.writer_exp import targets as TG  # noqa: E402
from scripts.writer_exp.body import BODY_NAME, Body, autocast_ctx  # noqa: E402

GATE_FIX, GATE_FALSE = 0.5, 0.001
IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
KEYWORDS = set(keyword.kwlist)
THRESHOLDS = (0.1, 0.3, 0.5)


def token_pieces(tok, ids: np.ndarray) -> dict[int, str]:
    """{id: piece} for every id in ids: the tokenizer's piece with its leading space marker removed. The tiny
    byte tokenizer (one byte per id) gives the character."""
    fn = getattr(tok, "convert_ids_to_tokens", None)
    out = {}
    for i in np.unique(ids).tolist():
        i = int(i)
        if fn is not None:
            p = fn(i) or ""
        else:
            p = chr(i - 1) if 0 < i < 257 else ""
        out[i] = p[1:] if p.startswith("\u0120") else p
    return out


def name_mask(tok, truth: torch.Tensor) -> torch.Tensor:
    """[N, T] bool: the TRUE token at this position is a name by the cheap definition above."""
    t = truth.cpu().numpy()
    pieces = token_pieces(tok, t)
    lut = np.zeros(max(pieces, default=0) + 1, dtype=bool)
    for i, p in pieces.items():
        lut[i] = bool(IDENT.match(p)) and p not in KEYWORDS
    return torch.from_numpy(lut[t])


def g0_rates(readout: torch.Tensor, truth: torch.Tensor, proposal: torch.Tensor, p_readout: torch.Tensor,
             tau: float | None = None, subset: torch.Tensor | None = None, p_dict: torch.Tensor | None = None,
             select: str = "body") -> dict:
    """The two rates over the valid positions (t >= 1, and inside `subset` when given). tau=None is the plain
    rule (every differing proposal is applied). A number is the selective rule: select="body" keeps the positions
    where the body's probability of the readout token is below tau (the brief's rule); select="dict" those where
    the dictionary's own probability of its token is below tau; select="both" needs both."""
    valid = torch.ones_like(readout, dtype=torch.bool)
    valid[:, 0] = False
    if subset is not None:
        valid &= subset
    wrong = valid & (readout != truth)
    right = valid & (readout == truth)
    sel = proposal != readout
    if tau is not None:
        if select == "body":
            sel = sel & (p_readout < tau)
        elif select in ("dict", "both"):
            if p_dict is None:
                raise ValueError("select='dict' and 'both' need the dictionary's token probabilities")
            sel = sel & (p_dict < tau)
            if select == "both":
                sel = sel & (p_readout < tau)
        else:
            raise ValueError(f"select must be body, dict or both, got {select!r}")
    fixed = wrong & sel & (proposal == truth)
    false = right & sel
    nw, nr = int(wrong.sum()), int(right.sum())
    return {"fix_rate": int(fixed.sum()) / max(1, nw), "false_fix_rate": int(false.sum()) / max(1, nr),
            "n_wrong": nw, "n_right": nr, "n_fixed": int(fixed.sum()), "n_false": int(false.sum()),
            "n_selected": int((sel & valid).sum())}


def apply_repair(readout: torch.Tensor, proposal: torch.Tensor, p_readout: torch.Tensor, tau: float,
                 p_dict: torch.Tensor | None = None, select: str = "body") -> torch.Tensor:
    """The selective rule applied: the proposal replaces the readout where it differs and the doubt is below tau."""
    sel = proposal != readout
    if select == "body":
        sel &= p_readout < tau
    elif select in ("dict", "both"):
        if p_dict is None:
            raise ValueError("select='dict' and 'both' need the dictionary's token probabilities")
        sel &= p_dict < tau
        if select == "both":
            sel &= p_readout < tau
    else:
        raise ValueError(f"select must be body, dict or both, got {select!r}")
    sel[:, 0] = False
    out = readout.clone()
    out[sel] = proposal[sel]
    return out


def repair(body, readout: torch.Tensor, truth: torch.Tensor, thresholds=THRESHOLDS,
           names: torch.Tensor | None = None, p_dict: torch.Tensor | None = None) -> dict:
    """Everything G0 reports about a set of pages: rates for the plain rule and every threshold (the brief's
    rule: the body's doubt; and, when the dictionary's token probabilities are given, the dictionary's doubt and
    both together), names and other tokens separately, and the repaired pages per threshold (brief's rule)."""
    proposal, p = body.propose(readout, readout)
    res = {"all": {None: g0_rates(readout, truth, proposal, p)}, "names": {}, "other": {}, "dict": {}, "both": {},
           "repaired": {}, "proposal": proposal, "p_readout": p}
    for tau in thresholds:
        res["all"][tau] = g0_rates(readout, truth, proposal, p, tau)
        res["repaired"][tau] = apply_repair(readout, proposal, p, tau)
        if names is not None:
            res["names"][tau] = g0_rates(readout, truth, proposal, p, tau, subset=names)
            res["other"][tau] = g0_rates(readout, truth, proposal, p, tau, subset=~names)
        if p_dict is not None:
            res["dict"][tau] = g0_rates(readout, truth, proposal, p, tau, p_dict=p_dict, select="dict")
            res["both"][tau] = g0_rates(readout, truth, proposal, p, tau, p_dict=p_dict, select="both")
    if names is not None:
        res["names"][None] = g0_rates(readout, truth, proposal, p, subset=names)
        res["other"][None] = g0_rates(readout, truth, proposal, p, subset=~names)
    return res


def merge_rates(parts: list[dict]) -> dict:
    """Rates over several batches from their counts (never an average of averages)."""
    if len(parts) == 1:
        return dict(parts[0])
    n_fixed = sum(p["n_fixed"] for p in parts)
    n_wrong = sum(p["n_wrong"] for p in parts)
    n_false = sum(p["n_false"] for p in parts)
    n_right = sum(p["n_right"] for p in parts)
    return {"fix_rate": n_fixed / max(1, n_wrong), "false_fix_rate": n_false / max(1, n_right), "n_wrong": n_wrong,
            "n_right": n_right, "n_fixed": n_fixed, "n_false": n_false,
            "n_selected": sum(p["n_selected"] for p in parts)}


def aggregate(per_batch: list[dict], thresholds) -> dict:
    """Merge a list of repair() results: rates for all / names / other / dict / both, without the tensors."""
    out = {"all": {}, "names": {}, "other": {}, "dict": {}, "both": {}}
    for rule in ("all", "names", "other", "dict", "both"):
        if not per_batch[0].get(rule):
            continue
        for tau in (None, *thresholds) if rule in ("all", "names", "other") else thresholds:
            out[rule][tau] = merge_rates([b[rule][tau] for b in per_batch])
    return out


def dictionary_readouts(model, pages: torch.Tensor, device, amp: bool, batch: int = 8, with_prob: bool = False):
    """The dictionary's own codes read out to tokens, page by page in batches (the exam path). With with_prob
    also the dictionary's probability of its own token [N, ctx]."""
    outs, probs = [], []
    for s in range(0, pages.shape[0], batch):
        x = pages[s:s + batch].to(device)
        with autocast_ctx(device, amp):
            idx, _ = TG.teacher_codes(model, x)
            toks, pr = TG.readout_tokens(model, model.vq.idx_to_z_q(idx), return_prob=True)
        outs.append(toks.cpu())
        probs.append(pr.cpu())
    return (torch.cat(outs), torch.cat(probs)) if with_prob else torch.cat(outs)


def _rule_rows(name: str, res: dict, thresholds) -> list[str]:
    rows = [f"{name}:"]
    for tau in (None, *thresholds):
        if tau not in res:
            continue
        r = res[tau]
        rows.append(f"{'plain' if tau is None else f'select {tau:<4}':13} {r['fix_rate']:.4f}  {r['false_fix_rate']:.5f}  "
                    f"{r['n_wrong']:6d} {r['n_right']:7d} {r['n_fixed']:6d} {r['n_false']:6d}")
    return rows


def g0_table(res: dict, thresholds=THRESHOLDS) -> list[str]:
    """The brief's rule first (the body's doubt), then names, then the extra rules if present."""
    rows = ["rule          fix     false-fix   wrong   right   fixed   false"]
    rows += _rule_rows("the brief's rule: the body's doubt (p of the readout token under the body)", res["all"], thresholds)
    if res.get("names"):
        rows += _rule_rows("names (truth token is a name), the brief's rule", res["names"], thresholds)
    if res.get("dict"):
        rows += _rule_rows("extra, not the brief's rule: the dictionary's doubt (its own p of its token)", res["dict"], thresholds)
        rows += _rule_rows("extra, not the brief's rule: both doubts", res["both"], thresholds)
    return rows


def gate(res: dict, tau: float) -> dict:
    r = res["all"][tau]
    return {"fix_rate": r["fix_rate"], "false_fix_rate": r["false_fix_rate"],
            "go_on": bool(r["fix_rate"] >= GATE_FIX and r["false_fix_rate"] <= GATE_FALSE)}


def say(label: str | None, msg: str) -> None:
    print(f"{label or ''}{msg}", flush=True)


def parse_args(argv=None, description: str = "", extra=None):
    """The flags G0 and G1 share. `extra(parser)` adds a script's own flags."""
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--release", required=True)
    p.add_argument("--data", default=str(ROOT / "data" / "stack_v2"))
    p.add_argument("--pages", type=int, default=256, help="held-out pages per language")
    p.add_argument("--threshold", type=float, default=0.3, help="the one threshold of the selective rule (G1)")
    p.add_argument("--out", default=None, help="json file to write")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--body", default=BODY_NAME)
    p.add_argument("--body-layer", type=int, default=-1)
    p.add_argument("--no-verify", action="store_true", help="skip the sha256 check of weights.pt (never for a result)")
    p.add_argument("--dry-run-label", action="store_true", help="prefix every printed line: a dry run, not a result")
    if extra is not None:
        extra(p)
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    label = "DRY RUN, not a result: " if a.dry_run_label else ""
    t0 = time.time()
    device = torch.device(a.device)
    amp = device.type == "cuda"
    rel = R.load_release(a.release, verify_sha=not a.no_verify, device=device)
    say(label, f"release {rel.name} sha256 {rel.sha256} step {rel.step} params {rel.params:,} device {device}")
    pages, langs = DT.eval_pages_array(DT.load_eval_pages(a.data), a.pages)
    truth = torch.from_numpy(pages.astype(np.int64))
    body = Body.load(a.body, device, dtype=torch.float32, layer=a.body_layer)
    say(label, f"body {body.tag} on {device}; pages {pages.shape[0]} x {pages.shape[1]}")
    per_lang = {}
    for lang in DT.LANGS:
        rows = [i for i, l in enumerate(langs) if l == lang]
        if not rows:
            continue
        t = truth[rows]
        ro, p_dict = dictionary_readouts(rel.model, t, device, amp, a.batch, with_prob=True)
        before = TG.summarize_right(TG.tokens_right(ro, t))
        names = name_mask(rel.tokenizer, t)
        parts = []
        for s in range(0, len(rows), a.batch):
            with autocast_ctx(device, amp):
                parts.append(repair(body, ro[s:s + a.batch].to(device), t[s:s + a.batch].to(device), THRESHOLDS,
                                    names[s:s + a.batch].to(device), p_dict[s:s + a.batch].to(device)))
            for p in parts[-1:]:
                for k in ("proposal", "p_readout"):
                    p[k] = p[k].cpu()
                p["repaired"] = {k: v.cpu() for k, v in p["repaired"].items()}
        res = aggregate(parts, THRESHOLDS)
        after = {tau: TG.summarize_right(TG.tokens_right(torch.cat([p["repaired"][tau] for p in parts]), t)) for tau in THRESHOLDS}
        per_lang[lang] = {"before": before, "after": after, "g0": res, "gate": {tau: gate(res, tau) for tau in THRESHOLDS},
                          "name_share": float(names.float().mean())}
        say(label, f"{lang}: {len(rows)} pages, tokens right before repair {before['tokens_right']:.2f} percent, "
                   f"names {100 * per_lang[lang]['name_share']:.1f} percent of positions")
        for row in g0_table(res, THRESHOLDS):
            say(label, "  " + row)
        for tau in THRESHOLDS:
            say(label, f"  after repair at {tau} (the brief's rule): tokens right {after[tau]['tokens_right']:.2f}, pages exact "
                       f"{after[tau]['pages_exact']}/{after[tau]['pages']}; gate go_on={per_lang[lang]['gate'][tau]['go_on']}")
        d = res["dict"][THRESHOLDS[1]]
        say(label, f"  extra, not the brief's rule, dictionary's doubt < {THRESHOLDS[1]}: fix {d['fix_rate']:.4f} false-fix "
                   f"{d['false_fix_rate']:.5f} (selected {d['n_selected']} of {d['n_right'] + d['n_wrong']} positions)")
    out = {"release": rel.name, "sha256": rel.sha256, "step": rel.step, "pages_per_lang": a.pages, "thresholds": THRESHOLDS,
           "per_lang": per_lang, "seconds": time.time() - t0, "dry_run": bool(a.dry_run_label)}
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1, default=str))
        say(label, f"wrote {a.out} in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
