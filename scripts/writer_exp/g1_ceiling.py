"""G1: the ceiling test (design section 8). N held-out pages through the dictionary, readout and the repair loop
(selective rule at one threshold). Reports exact pages and tokens right before and after repair, per language and
overall, and the G0 rates on the same pages.

Script: --release, --data, --pages (per language), --threshold, --out.

The decoder's resilience (8 December): --corrupt RATE makes wrong a share RATE of the codes in the band
--corrupt-levels LO-HI (levels counted from 1, both ends in, "all" for every level) before the readout. A
wrong code is another code of its level, never its own. "before" is then the readout decoder alone on wrong
codes and "after" the body repairing that. With rate 0 nothing is broken and the script is the exam path.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.writer_exp import data as DT  # noqa: E402
from scripts.writer_exp import g0_loop as G0  # noqa: E402
from scripts.writer_exp import release as R  # noqa: E402
from scripts.writer_exp import targets as TG  # noqa: E402
from scripts.writer_exp.body import Body, autocast_ctx  # noqa: E402


def corrupt_codes(idx: torch.Tensor, levels: list, lo: int, hi: int, rate: float, n_codes: int, seed: int = 0) -> tuple[torch.Tensor, dict]:
    """A copy of the codes [B, sum(L)] where, in levels lo to hi (counted from 1, both in), a share `rate` of the
    codes is made wrong: each chosen code becomes another code of its level, never its own. The other levels are
    copied untouched. With rate 0 the copy equals the original."""
    if not (1 <= lo <= hi <= len(levels)):
        raise SystemExit(f"corrupt levels {lo}-{hi} outside 1-{len(levels)}")
    if not (0.0 <= rate <= 1.0):
        raise SystemExit(f"corrupt rate {rate} outside 0..1")
    bounds = np.cumsum([0] + [int(x) for x in levels])
    band = torch.zeros(idx.shape[1], dtype=torch.bool, device=idx.device)
    band[bounds[lo - 1]:bounds[hi]] = True
    g = torch.Generator(device=idx.device).manual_seed(seed)
    chosen = (torch.rand(idx.shape, generator=g, device=idx.device) < rate) & band
    step = 1 + (torch.rand(idx.shape, generator=g, device=idx.device) * (n_codes - 1)).long()
    out = idx.clone()
    out[chosen] = (idx[chosen] + step[chosen]) % n_codes
    return out, {"levels": [lo, hi], "rate": rate, "seed": seed, "codes_in_band": int(band.sum()) * idx.shape[0],
                 "codes_changed": int(chosen.sum())}


def corrupt_readouts(model, pages: torch.Tensor, device, amp: bool, batch: int, levels: list, lo: int, hi: int,
                     rate: float, n_codes: int, seed: int = 0) -> tuple[torch.Tensor, dict]:
    """The dictionary's readout after a share of the codes in a band of levels is made wrong, page by page in
    batches (the exam path with one step added). The counts are summed over the batches."""
    outs = []
    info = {"levels": [lo, hi], "rate": rate, "seed": seed, "codes_in_band": 0, "codes_changed": 0}
    for s in range(0, pages.shape[0], batch):
        with autocast_ctx(device, amp):
            idx, _ = TG.teacher_codes(model, pages[s:s + batch].to(device))
            bad, part = corrupt_codes(idx, levels, lo, hi, rate, n_codes, seed + s)
            outs.append(TG.readout_tokens(model, model.vq.idx_to_z_q(bad)).cpu())
        info["codes_in_band"] += part["codes_in_band"]
        info["codes_changed"] += part["codes_changed"]
    return torch.cat(outs), info


def parse_band(text: str, n_levels: int) -> tuple[int, int]:
    """'LO-HI' with levels counted from 1 and both ends in; 'all' is every level."""
    if text == "all":
        return 1, n_levels
    lo, hi = (int(x) for x in text.split("-"))
    if not (1 <= lo <= hi <= n_levels):
        raise SystemExit(f"corrupt levels {text} outside 1-{n_levels}")
    return lo, hi


def corrupt_flags(p) -> None:
    p.add_argument("--corrupt", type=float, default=0.0, help="share of the codes in the band that are made wrong (0: none, the exam path)")
    p.add_argument("--corrupt-levels", default="all", help="the band of levels, counted from 1, both ends in; all")
    p.add_argument("--corrupt-seed", type=int, default=0)


def ceiling_from_readouts(readout: torch.Tensor, truth: torch.Tensor, langs: list[str], body, tau: float,
                          tok, device, amp: bool = False, batch: int = 8) -> dict:
    """End-state numbers for pages whose dictionary readout already exists: before = the readout as is,
    after = the selective repair at tau. Per language and overall, with the G0 rates on the same pages."""
    per_lang, parts_all = {}, []
    for lang in DT.LANGS:
        rows = [i for i, l in enumerate(langs) if l == lang]
        if not rows:
            continue
        t, ro = truth[rows], readout[rows]
        names = G0.name_mask(tok, t)
        parts = []
        for s in range(0, len(rows), batch):
            with autocast_ctx(device, amp):
                parts.append(G0.repair(body, ro[s:s + batch].to(device), t[s:s + batch].to(device), (tau,),
                                       names[s:s + batch].to(device)))
            for p in parts[-1:]:
                p["proposal"], p["p_readout"] = p["proposal"].cpu(), p["p_readout"].cpu()
                p["repaired"] = {k: v.cpu() for k, v in p["repaired"].items()}
        after = torch.cat([p["repaired"][tau] for p in parts])
        eq_b, eq_a = TG.tokens_right(ro, t), TG.tokens_right(after, t)
        changed = (after != ro).sum(1)
        per_lang[lang] = {"before": TG.summarize_right(eq_b), "after": TG.summarize_right(eq_a),
                          "tokens_changed_per_page": {"mean": float(changed.float().mean()), "max": int(changed.max())},
                          "g0": G0.aggregate(parts, (tau,)), "gate": G0.gate(G0.aggregate(parts, (tau,)), tau)}
        parts_all.append((eq_b, eq_a))
    eb, ea = torch.cat([x[0] for x in parts_all]), torch.cat([x[1] for x in parts_all])
    return {"per_lang": per_lang, "overall": {"before": TG.summarize_right(eb), "after": TG.summarize_right(ea)},
            "threshold": tau}


def main(argv=None) -> int:
    a = G0.parse_args(argv, description=__doc__ or "", extra=corrupt_flags)
    label = "DRY RUN, not a result: " if a.dry_run_label else ""
    t0 = time.time()
    device = torch.device(a.device)
    amp = device.type == "cuda"
    rel = R.load_release(a.release, verify_sha=not a.no_verify, device=device)
    lo, hi = parse_band(a.corrupt_levels, len(rel.levels))
    n_codes = rel.model.vq.embeddings[0].num_embeddings
    G0.say(label, f"release {rel.name} sha256 {rel.sha256} step {rel.step}; threshold {a.threshold}")
    pages, langs = DT.eval_pages_array(DT.load_eval_pages(a.data), a.pages)
    truth = torch.from_numpy(pages.astype(np.int64))
    body = Body.load(a.body, device, dtype=torch.float32, layer=a.body_layer)
    if a.corrupt > 0:
        ro, cinfo = corrupt_readouts(rel.model, truth, device, amp, a.batch, rel.levels, lo, hi, a.corrupt, n_codes, a.corrupt_seed)
        G0.say(label, f"codes made wrong: {cinfo['codes_changed']} of {cinfo['codes_in_band']} in levels {lo}-{hi} (rate {a.corrupt})")
    else:
        ro = G0.dictionary_readouts(rel.model, truth, device, amp, a.batch)
        cinfo = {"levels": [lo, hi], "rate": 0.0, "seed": a.corrupt_seed, "codes_in_band": 0, "codes_changed": 0}
    before = TG.summarize_right(TG.tokens_right(ro, truth))
    G0.say(label, f"{len(pages)} pages: dictionary readout tokens right {before['tokens_right']:.2f} percent, "
                  f"pages exact {before['pages_exact']}/{before['pages']}")
    res = ceiling_from_readouts(ro, truth, langs, body, a.threshold, rel.tokenizer, device, amp, a.batch)
    o = res["overall"]
    G0.say(label, f"ceiling: before exact {o['before']['pages_exact']}/{o['before']['pages']} tokens right "
                  f"{o['before']['tokens_right']:.2f}; after repair at {a.threshold}: exact {o['after']['pages_exact']}/"
                  f"{o['after']['pages']} tokens right {o['after']['tokens_right']:.2f}")
    for lang, r in res["per_lang"].items():
        G0.say(label, f"  {lang}: before exact {r['before']['pages_exact']}/{r['before']['pages']} tokens right "
                      f"{r['before']['tokens_right']:.2f}; after exact {r['after']['pages_exact']}/{r['after']['pages']} "
                      f"tokens right {r['after']['tokens_right']:.2f}; tokens changed per page mean "
                      f"{r['tokens_changed_per_page']['mean']:.1f} max {r['tokens_changed_per_page']['max']}; "
                      f"G0 fix {r['g0']['all'][a.threshold]['fix_rate']:.4f} false-fix "
                      f"{r['g0']['all'][a.threshold]['false_fix_rate']:.5f} go_on={r['gate']['go_on']}")
    out = {"release": rel.name, "sha256": rel.sha256, "step": rel.step, "pages_per_lang": a.pages, "corrupt": cinfo, **res,
           "seconds": time.time() - t0, "dry_run": bool(a.dry_run_label)}
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1, default=str))
        G0.say(label, f"wrote {a.out} in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
