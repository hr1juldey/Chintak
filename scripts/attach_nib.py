"""Attach driver (Dec 2 e2e): the NCM head writes a real repo edit.

The bench (bench_one.py) uses the trunk's FIM; this is the same
protocol with the NCM head as the writer: same episode, same canvas-
holdout workspace, same F2P referee - only the generator changes.
This is the first end-to-end measurement of the product path:
task + repo context -> head codes -> codec decode -> text -> splice
-> tests.

Selection: best-of-K by self-confidence (teacher-forced self-scoring
- no gold peeking); every candidate's code-level accuracy also
recorded for the measurement.

Usage:
  uv run python scripts/attach_nib.py REPO PR [--k 8] [--temp 0.4]
Output: runs/nib/attach_e2e.json (appended) + stdout JSON line
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.bench_one import find_episode            # noqa: E402
from scripts.diagnose_text_examples import codes_to_text  # noqa: E402


def selfconf_pick(model, ctx, task, cands):
    """Teacher-forced self-scoring: mean log-prob of each candidate's
    own codes. No gold. Returns the argmax index."""
    import torch
    K, n = cands.shape
    ti = torch.zeros(K, n, dtype=torch.long, device=cands.device)
    ti[:, 1:] = cands[:, :-1]
    with torch.no_grad():
        lg = model(ctx.repeat(K, 1, 1), task.repeat(K, 1, 1), ti)
        lp = torch.log_softmax(lg.float().transpose(1, 2), dim=-1)
        conf = lp.gather(2, cands.unsqueeze(-1)).squeeze(-1).mean(-1)
    return int(conf.argmax())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("pr", type=int)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--temp", type=float, default=0.4)
    ap.add_argument("--ckpt", default="runs/nib/best.pt")
    ap.add_argument("--writer-device", default="cuda",
                    choices=["cuda", "cpu"])
    args = ap.parse_args()

    import torch

    from src.audit import _pytest
    from src.nib import Nib
    from src.nib_data import NibDataset, attach_task_pool
    from src.writer import load_writer, trunk_hidden
    from scripts.bench_base import hunk_split, prepare_workspace, WORKROOT

    ep = find_episode(args.repo, args.pr)
    split = hunk_split(ep)
    if split is None:
        print(json.dumps({"repo": args.repo, "pr": args.pr,
                          "skipped": "no code hunk"}))
        return
    path, prefix, gold, suffix = split

    ds = NibDataset("data/episodes/*.jsonl",
                    ROOT / "models" / "codec_v1.pt", device="cuda",
                    extra_mined="data/nib_sft/episodes.jsonl")
    attach_task_pool(ds, torch.load(
        ROOT / "runs" / "nib" / "task_cache_pl001.pt").float())

    if (args.repo, args.pr) in ds.keys:
        i = ds.keys.index((args.repo, args.pr))
        ctx, tgt, task, mask, meta = ds[i]
    else:
        raise SystemExit(
            f"episode not in dataset: {args.repo} {args.pr}")

    # fresh task latents if the cache has zeros for this key
    if float(task.abs().sum()) == 0.0 and ep.task_text:
        w, wtok = load_writer()
        w = w.to(args.writer_device)
        with torch.no_grad():
            h = trunk_hidden(w, wtok,
                             (ep.task_text or "")[:1000]).cpu()
        h = h[0] if h.dim() == 3 else h
        if h.shape[0] > 0:
            idx = torch.linspace(0, h.shape[0] - 1,
                                 ds.task_latents).long()
            task = h[idx].float()

    model = Nib().to("cuda")
    st = torch.load(ROOT / args.ckpt, map_location="cuda")
    model.load_state_dict(st["model"] if "model" in st else st)
    model.eval()

    n_real = min(800, int(meta["n_real_tgt_codes"]))
    t0 = time.time()
    torch.manual_seed(args.pr)
    with torch.no_grad():
        cands = model.sample(ctx.unsqueeze(0).cuda(),
                             task.unsqueeze(0).cuda(),
                             n=args.k, temperature=args.temp,
                             max_len=n_real)          # (K, n_real)
    texts = [codes_to_text(ds.model, ds.tok,
                           cands[j].tolist()) for j in range(args.k)]
    pick = selfconf_pick(model, ctx.unsqueeze(0).cuda(),
                         task.unsqueeze(0).cuda(), cands)
    gen = texts[pick]

    # measurement: per-candidate code-level content accuracy
    from scripts.diagnose_decode_sweep import per_code_acc
    gold_codes = tgt.tolist()
    accs = [per_code_acc(cands[j].tolist(), gold_codes, n_real)
            for j in range(args.k)]

    venv = None
    rec = ROOT / "runs" / "overnight" / "audit" / \
        f"{args.repo}_{args.pr}.json"
    if rec.exists():
        venv = Path(json.loads(rec.read_text()).get("venv") or "")
        if not venv.exists():
            venv = None
    wd = WORKROOT / f"attach_{args.repo}_{args.pr}"
    p = prepare_workspace(ep, gen, wd, venv)
    targets = ep.f2p_nodes or ep.f2p_files
    res = _pytest(venv, wd, targets) if (venv and p) else {
        "exit": -1, "err": "no venv or prep failed"}
    try:
        import shutil
        shutil.rmtree(wd, ignore_errors=True)
    except Exception:
        pass

    out = {
        "repo": args.repo, "pr": args.pr, "path": path,
        "k": args.k, "temp": args.temp, "pick": pick,
        "f2p_pass": res["exit"] == 0,
        "acc_content_best": max(accs),
        "acc_content_pick": accs[pick],
        "acc_content_mean": sum(accs) / len(accs),
        "text_exact": texts[pick].strip() == gold.strip(),
        "gen_chars": len(gen), "gold_chars": len(gold),
        "gen_text_head": gen[:400],
        "seconds": round(time.time() - t0, 1),
    }
    outp = ROOT / "runs" / "nib" / "attach_e2e.jsonl"
    with outp.open("a") as f:
        f.write(json.dumps(out) + "\n")
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
