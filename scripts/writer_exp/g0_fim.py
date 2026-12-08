"""Stage 3, the second measurement: the body's proposal at the DICTIONARY'S doubtful positions given BOTH
contexts (fill-in-the-middle), against the left-context proposal g0_loop measured (fix 0.126 / 0.042 / 0.123).

g0_loop re-reads the decoded page as a plain sequence, so its proposal at position i comes from the left context
only. Here every doubtful position gets its own fill-in-the-middle context, the page's own layout (data.py):
<|fim_prefix|> + decoded[:i] + <|fim_suffix|> + decoded[i+1:] + <|fim_middle|>, and the body's next token at the
middle is the proposal. The dictionary's doubt selects the positions (its readout probability of its own token
below tau); the rule replaces the token when the proposal differs, optionally only when the body is confident
(p of its proposal above c). Reported per language: fix (wrong -> right over all wrong), false-fix (right ->
wrong over all right), net, and the oracle: the fill-in-the-middle proposal right at the doubtful wrong
positions, over all wrong.

    HF_HUB_OFFLINE=1 uv run python scripts/writer_exp/g0_fim.py --release runs/exports/codebook/v2.0 \
        --data data/stack_v2 --pages 64 --out runs/prep/g0_fim.json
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
sys.path.insert(0, str(ROOT / "scripts"))

from writer_exp import body as B          # noqa: E402
from writer_exp import data as DT         # noqa: E402
from writer_exp import release as R       # noqa: E402
from writer_exp import targets as TG      # noqa: E402

TAUS = (0.1, 0.3, 0.5)
CONFS = (0.0, 0.3, 0.5, 0.9)


def fim_context(page: np.ndarray, i: int, markers: DT.Markers) -> np.ndarray:
    """The page with position i as the middle: prefix + page[:i] + suffix + page[i+1:] + middle."""
    return DT.build_context(page, "span", markers, span=DT.Span(i, i + 1))[0]


def fim_batch(ctxs: list[np.ndarray], pad_id: int, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """LEFT-padded ids [B, T] (the middle is the last column), the attention mask (1 = real) and position ids
    that ignore the padding, so a batched pass equals B single passes."""
    T = max(len(c) for c in ctxs)
    ids = torch.full((len(ctxs), T), pad_id, dtype=torch.long)
    for b, c in enumerate(ctxs):
        ids[b, T - len(c):] = torch.as_tensor(np.asarray(c, dtype=np.int64))
    mask = (ids != pad_id).long()
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    return ids.to(device), mask.to(device), pos.to(device)


@torch.no_grad()
def fim_proposals(body: B.Body, ctxs: list[np.ndarray], pad_id: int, device, batch: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(proposal [n], confidence [n]): the body's next token at the middle of every context, and its probability."""
    props, confs = [], []
    for s in range(0, len(ctxs), batch):
        ids, mask, pos = fim_batch(ctxs[s:s + batch], pad_id, device)
        h = body.m.base_model(input_ids=ids, attention_mask=mask, position_ids=pos).last_hidden_state[:, -1]
        lg = body.m.lm_head(h).float()
        p = torch.softmax(lg, -1)
        top = lg.argmax(-1)
        props.append(top)
        confs.append(p.gather(1, top[:, None]).squeeze(1))
    return torch.cat(props).cpu(), torch.cat(confs).cpu()


@torch.no_grad()
def dictionary_pass(rel, pages: np.ndarray, device, bs: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
    """(tokens [N, ctx], own probability [N, ctx]) through the dictionary's codes, the writer's read path."""
    toks, probs = [], []
    for i in range(0, len(pages), bs):
        x = torch.as_tensor(pages[i:i + bs], dtype=torch.long, device=device)
        idx, _ = TG.teacher_codes(rel.model, x)
        zq = TG.codes_to_z_q(rel.model.vq, TG.split_codes(idx, rel.levels), rel.levels)
        t, p = TG.readout_tokens(rel.model, zq, return_prob=True)
        toks.append(t.cpu())
        probs.append(p.cpu())
    return torch.cat(toks), torch.cat(probs)


def score(wrong: np.ndarray, pred: np.ndarray, truth: np.ndarray, p_own: np.ndarray, prop: np.ndarray,
          conf: np.ndarray, tau: float, c: float) -> dict:
    sel = (p_own < tau) & (prop != pred) & (conf > c)
    fixed = int((sel & wrong & (prop == truth)).sum())
    broken = int((sel & ~wrong).sum())
    n_wrong, n_right = int(wrong.sum()), int((~wrong).sum())
    return {"tau": tau, "conf": c, "selected": int(sel.sum()), "fixed": fixed, "broken": broken, "net": fixed - broken,
            "fix": round(fixed / max(1, n_wrong), 4), "false_fix": round(broken / max(1, n_right), 6)}


def run_language(rel, body, pages: np.ndarray, markers: DT.Markers, device, args) -> dict:
    toks, p_own = dictionary_pass(rel, pages, device)
    truth = torch.as_tensor(pages, dtype=torch.long)
    wrong = (toks != truth).numpy()
    pi, pj = (p_own < max(TAUS)).nonzero(as_tuple=True)
    ctxs = [fim_context(toks[b].numpy(), int(j), markers) for b, j in zip(pi.tolist(), pj.tolist())]
    prop_all = toks.clone()
    conf_all = torch.ones_like(p_own)
    if ctxs:
        prop, conf = fim_proposals(body, ctxs, markers.pad, device, args.batch)
        prop_all[pi, pj] = prop.to(prop_all.device)
        conf_all[pi, pj] = conf
    oracle = float(((prop_all == truth) & torch.as_tensor(wrong)).sum()) / max(1, int(wrong.sum()))   # FIM right at the doubtful wrong positions, over all wrong
    rows = [score(wrong, toks.numpy(), truth.numpy(), p_own.numpy(), prop_all.numpy(), conf_all.numpy(), t, c)
            for t in TAUS for c in CONFS]
    return {"pages": int(len(pages)), "wrong": int(wrong.sum()), "doubtful_positions": len(ctxs),
            "tokens_right_before": round(100 * float((toks == truth).float().mean()), 3),
            "oracle_fim_right_at_wrong": round(oracle, 4), "rows": rows}


def print_rows(res: dict) -> None:
    for r in res["rows"]:
        if r["conf"] in (0.0, 0.5):
            print(f"  tau {r['tau']} conf {r['conf']}: selected {r['selected']} fixed {r['fixed']} broken {r['broken']} "
                  f"net {r['net']:+d} fix {r['fix']} false-fix {r['false_fix']}", flush=True)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--release", required=True)
    p.add_argument("--data", default=str(ROOT / "data" / "stack_v2"))
    p.add_argument("--pages", type=int, default=64, help="held-out pages a language")
    p.add_argument("--batch", type=int, default=16, help="middle positions a body pass")
    p.add_argument("--body", default=B.BODY_NAME)
    p.add_argument("--body-dtype", default="bfloat16")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    t0 = time.time()
    device = torch.device(a.device)
    rel = R.load_release(a.release, verify_sha=True, device=device)
    body = B.Body.load(a.body, device=device, dtype=getattr(torch, a.body_dtype), layer=-1)
    pages_by_lang = DT.load_eval_pages(a.data)
    markers = DT.Markers(*rel.tokenizer.convert_tokens_to_ids(["<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>", "<|fim_pad|>"]))
    out = {"release": rel.name, "sha256": rel.sha256, "step": rel.step, "body": body.tag, "pages": a.pages, "taus": TAUS, "confs": CONFS}
    for lang, pages in pages_by_lang.items():
        res = run_language(rel, body, np.asarray(pages[:a.pages], dtype=np.int64), markers, device, a)
        out[lang] = res
        print(f"{lang}: {res['pages']} pages, tokens right {res['tokens_right_before']}, wrong {res['wrong']}, "
              f"doubtful positions {res['doubtful_positions']}, oracle FIM right at the wrong {res['oracle_fim_right_at_wrong']}", flush=True)
        print_rows(res)
    out["seconds"] = round(time.time() - t0, 1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"wrote {a.out} in {out['seconds']} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
