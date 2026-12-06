"""G1: the ceiling test (design section 8). N held-out pages through the dictionary, readout and the repair loop
(selective rule at one threshold). Reports exact pages and tokens right before and after repair, per language and
overall, and the G0 rates on the same pages.

Script: --release, --data, --pages (per language), --threshold, --out.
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
    a = G0.parse_args(argv, description=__doc__ or "")
    label = "DRY RUN, not a result: " if a.dry_run_label else ""
    t0 = time.time()
    device = torch.device(a.device)
    amp = device.type == "cuda"
    rel = R.load_release(a.release, verify_sha=not a.no_verify, device=device)
    G0.say(label, f"release {rel.name} sha256 {rel.sha256} step {rel.step}; threshold {a.threshold}")
    pages, langs = DT.eval_pages_array(DT.load_eval_pages(a.data), a.pages)
    truth = torch.from_numpy(pages.astype(np.int64))
    body = Body.load(a.body, device, dtype=torch.float32, layer=a.body_layer)
    ro = G0.dictionary_readouts(rel.model, truth, device, amp, a.batch)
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
    out = {"release": rel.name, "sha256": rel.sha256, "step": rel.step, "pages_per_lang": a.pages, **res,
           "seconds": time.time() - t0, "dry_run": bool(a.dry_run_label)}
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1, default=str))
        G0.say(label, f"wrote {a.out} in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
