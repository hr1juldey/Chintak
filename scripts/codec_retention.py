"""Codec gold-edit RETENTION gate harness (external review proposal, user
gate law: task-truth, able to fail, pre-registered BEFORE measuring).

Question it answers: when the 160 verified episodes' GOLD edit text is pushed
through the codec (encode -> decode, 48-token windows) and the decoded text is
spliced into the repo, do the failing tests still pass? That is the codec's
actual job — the downstream ceiling — instead of the proxy window-exact 95%.

Modes:
  --text-only        no test runs: window/token-exact on gold-edit text only
                     (diagnostic; does NOT measure the retention gate)
  default            full retention: splice decoded gold, run F2P per episode
  --keep-failing     windows whose decode is not exact are bypassed (gold text
                     kept verbatim — the KEEP-region policy); dual-report arm

PROTOCOL NOTE (pre-registration discipline): the retention threshold is set
by USER RULING before the first full (non-text-only) run. Do not run the full
gate and then pick a threshold the result clears. Recorded in docs/gates.

Per-episode subprocess isolation follows bench_one.py (crash containment).
Usage:
  uv run python scripts/codec_retention.py --text-only
  uv run python scripts/codec_retention.py [--keep-failing] [--limit N]
  uv run python scripts/codec_retention.py --one click 1402 [--keep-failing]
"""
from __future__ import annotations
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reference" / "ncm"))

from models.vqvae import VQVAE  # noqa: E402
from scripts.codec_probe import build_model  # noqa: E402
from src.audit import WORKROOT, _pytest  # noqa: E402
from src.episodes import load_episodes  # noqa: E402
from src.tracking import mlflow_run  # noqa: E402

OUTDIR = ROOT / "runs" / "codec_retention"
CTX = 48


def pass_episodes():
    eps = {}
    for f in sorted((ROOT / "data" / "episodes").glob("*.jsonl")):
        for e in load_episodes(f):
            eps[(e.repo, e.pr_number)] = e
    out = []
    for f in sorted((ROOT / "runs" / "overnight" / "audit").glob("*.json")):
        rec = json.loads(f.read_text())
        if rec.get("g1v_status") == "pass":
            ep = eps.get((rec["repo"], rec["pr"]))
            if ep:
                out.append((ep, rec))
    return out


def _windows(ids: list[int]):
    """48-token windowing law (shared with src/nib_data):
    non-overlapping windows; short inputs get an EOS(50256)-padded tail;
    a final leftover r>0 backs the last window up to the final 48 tokens.
    Returns (windows, tails, backup) — for a backed-up window the real
    positions are its LAST r tokens (F16)."""
    L = len(ids)
    if L == 0:
        return [], [], []
    if L < CTX:
        return [ids + [50256] * (CTX - L)], [L], [False]
    ws = [ids[i:i + CTX] for i in range(0, L - CTX + 1, CTX)]
    r = L - CTX * len(ws)
    if r > 0:
        ws.append(ids[L - CTX:L])
        return ws, [CTX] * (len(ws) - 1) + [r], [False] * (len(ws) - 1) + [True]
    return ws, [CTX] * len(ws), [False] * len(ws)


@torch.no_grad()
def codec_roundtrip(model, tok, text: str, keep_failing: bool,
                    device: str = "cuda"):
    """text -> 48-token windows -> encode/decode -> reassembled text.

    Windows are non-overlapping except the final one, which backs up to the
    last 48 tokens (no padding — training windows were all-real-tokens, and
    padded tails would be distribution shift). The backed-up window's REAL
    positions are its LAST r tokens (F16: the first r were a duplicate of
    earlier text — found by the full-mode smoke 2026-11-28, click#1455).
    Returns (text, stats).
    """
    ids = tok.encode(text)
    windows, tails, backup = _windows(ids)
    if not windows:
        return text, {"n_windows": 0, "window_exact": 1.0, "token_exact": 1.0}
    x = torch.tensor([w for w in windows], dtype=torch.long, device=device)
    idx = model.encode(x)
    pred = torch.argmax(model.decode(idx), dim=-1)
    eq = pred == x
    exact = int(eq.all(dim=-1).sum())
    # token stats only over REAL token positions (pad tail excluded); for the
    # backed-up final window the real positions are the LAST r
    tok_c = tok_t = 0
    for j, t in enumerate(tails):
        sl = slice(-t, None) if backup[j] else slice(0, t)
        tok_c += int(eq[j, sl].sum())
        tok_t += t
    pieces = []
    for j, t in enumerate(tails):
        sl = slice(-t, None) if backup[j] else slice(0, t)
        if keep_failing and not bool(eq[j].all()):
            pieces.append(tok.decode(windows[j][sl]))  # KEEP region: bypass
        else:
            pieces.append(tok.decode(pred[j][sl].tolist()))
    return "".join(pieces), {"n_windows": len(windows),
                             "window_exact": exact / len(windows),
                             "token_exact": tok_c / max(1, tok_t)}


def one(repo: str, pr: int, checkpoint: str, keep_failing: bool,
        text_only: bool):
    from scripts.bench_base import hunk_split, prepare_workspace
    rec = json.loads((ROOT / "runs" / "overnight" / "audit"
                      / f"{repo}_{pr}.json").read_text())
    ep = None
    for e2, r2 in pass_episodes():
        if e2.repo == repo and e2.pr_number == pr:
            ep = e2
            break
    if ep is None:
        print(json.dumps({"repo": repo, "pr": pr, "error": "no episode"}))
        return
    split = hunk_split(ep)
    if split is None:
        print(json.dumps({"repo": repo, "pr": pr, "skipped": "test_only"}))
        return
    path, prefix, gold, suffix = split
    model = build_model("60m", 3).cuda()
    model.load_state_dict(torch.load(checkpoint, map_location="cuda"))
    model.eval()
    from transformers import GPT2TokenizerFast
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    decoded, stats = codec_roundtrip(model, tok, gold, keep_failing)
    rec_out = {"repo": repo, "pr": pr, "path": path, **{
        k: round(v, 4) if isinstance(v, float) else v for k, v in stats.items()},
        "gold_chars": len(gold), "decoded_chars": len(decoded),
        "identical": decoded == gold}
    if text_only:
        print(json.dumps(rec_out))
        return
    venv = Path(rec.get("venv") or "")
    wd = WORKROOT / f"ret_{repo}_{pr}"
    from src import arena
    try:
        arena.cleanup(ROOT / "data" / "repos" / repo, wd)
    except Exception:
        pass
    p = prepare_workspace(ep, decoded, wd, venv if venv.exists() else None)
    if p is None:
        print(json.dumps({**rec_out, "skipped": "workspace prep failed"}))
        return
    targets = ep.f2p_nodes or ep.f2p_files
    res = _pytest(venv, wd, targets) if venv else {"exit": -1}
    rec_out["retained_f2p_pass"] = res["exit"] == 0
    print(json.dumps(rec_out))
    from src import arena
    try:
        arena.cleanup(ROOT / "data" / "repos" / repo, wd)
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", nargs=2, metavar=("REPO", "PR"))
    ap.add_argument("--checkpoint", default=str(ROOT / "runs" / "codec" / "best.pt"))
    ap.add_argument("--keep-failing", action="store_true")
    ap.add_argument("--text-only", action="store_true")
    ap.add_argument("--limit", type=int, default=10**9)
    ap.add_argument("--tag", default="run")
    args = ap.parse_args()
    OUTDIR.mkdir(parents=True, exist_ok=True)
    if args.one:
        one(args.one[0], int(args.one[1]), args.checkpoint,
            args.keep_failing, args.text_only)
        return
    out = OUTDIR / f"{args.tag}.jsonl"
    eps = pass_episodes()[:args.limit]
    mode = ("text_only" if args.text_only
            else ("keep_failing" if args.keep_failing else "full"))
    with mlflow_run(f"retention-{args.tag}", experiment="g1b-codec",
                    gate="retention", mode=mode,
                    pre_registered="threshold set by user ruling before "
                                   "first full run") as mrun:
        import mlflow
        mlflow.log_params({
            "checkpoint": args.checkpoint, "episodes": len(eps),
            "mode": mode, "limit": args.limit, "tag": args.tag,
        })
        n = passed = skipped = 0
        for ep, rec in eps:
            t0 = time.time()
            r = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()),
                 "--one", ep.repo, str(ep.pr_number),
                 "--checkpoint", args.checkpoint]
                + (["--keep-failing"] if args.keep_failing else [])
                + (["--text-only"] if args.text_only else []),
                cwd=ROOT, capture_output=True, text=True, timeout=600)
            line = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "{}"
            try:
                d = json.loads(line)
            except Exception:
                d = {"repo": ep.repo, "pr": ep.pr_number, "error": r.stderr[-300:]}
            d["seconds"] = round(time.time() - t0, 1)
            with open(out, "a") as f:
                f.write(json.dumps(d) + "\n")
            n += 1
            if "skipped" in d:
                skipped += 1
            elif not args.text_only and d.get("retained_f2p_pass"):
                passed += 1
            # live per-episode metrics (step = episode index)
            em = {"episode_seconds": d["seconds"]}
            for k in ("window_exact", "token_exact", "n_windows"):
                if k in d and isinstance(d[k], (int, float)):
                    em[k] = float(d[k])
            if "identical" in d:
                em["identical"] = float(bool(d["identical"]))
            if not args.text_only:
                em["retained_f2p_pass"] = float(
                    bool(d.get("retained_f2p_pass")))
                if "skipped" in d:
                    em["skipped_flag"] = 1.0
            mlflow.log_metrics(em, step=n - 1)
            print(f"[{n}/{len(eps)}] {ep.repo}#{ep.pr_number} "
                  f"{d.get('retained_f2p_pass', d.get('skipped', 'text'))}",
                  flush=True)
        summary = {"episodes": n, "skipped": skipped,
                   "mode": mode,
                   "retained_pass": passed,
                   "retention": round(passed / max(1, n - skipped), 4)
                   if not args.text_only else None}
        (OUTDIR / f"{args.tag}_summary.json").write_text(
            json.dumps(summary, indent=2))
        mlflow.log_metrics({k: float(v) for k, v in summary.items()
                            if isinstance(v, (int, float))})
        mlflow.log_artifact(str(out))
        mlflow.log_artifact(str(OUTDIR / f"{args.tag}_summary.json"))
        print(json.dumps(summary), flush=True)
        print("mlflow run:", mrun.info.run_id, flush=True)


if __name__ == "__main__":
    main()
