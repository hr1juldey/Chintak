"""Dry run of W1 on the processor: the real release, the real body, a tiny writer. Every number is DRY RUN.

Phases, because the body in float32 (6.1 GB) and the release (1.0 GB) do not fit the 8 GB cap together on this
processor (bf16 matmul has no native path here: 1.2 against 220 GFLOP/s float32, measured 2026-12-05). Every
phase runs in its own fresh process (a second body load into a used heap was killed by the cap):

  0  the live trainer's speed before (runs/codec_v2/results.jsonl, read-only)
  1  the release alone: sha256 verified; the dictionary's own codes read out on check pages (A1 against the
     manifest's exam); the path check; teacher codes, readouts and the dictionary's token probabilities of the
     dry pages; saved to <scratch>/dry_<stamp>/phase1.pt
  2  the body alone: context features of every (page, arm, seed) into the cache; G0 on 2 pages; G1 on 4 pages
  3  the release again, no body: three training steps of a tiny writer in each arm on cached features, one
     evaluation (A_writer, A1, per level), through the trainer's own run()
  4  the body again: A2, the writer's readout after the G0 selective repair, per arm
  5  the live trainer's speed after, peak memory of every phase, total time

  systemd-run --user --wait --collect --pipe --unit=w1-dry -p MemoryMax=8G -p MemorySwapMax=0 -p CPUQuota=300% \
    -p Nice=19 -p Environment=CUDA_VISIBLE_DEVICES= -p Environment=HF_HUB_OFFLINE=1 \
    -p WorkingDirectory=<repo> /home/riju279/.local/bin/uv run python scripts/writer_exp/dryrun.py
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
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
from scripts.writer_exp import g1_ceiling as G1  # noqa: E402
from scripts.writer_exp import release as R  # noqa: E402
from scripts.writer_exp import targets as TG  # noqa: E402
from scripts.writer_exp import train as TR  # noqa: E402
from scripts.writer_exp.body import BODY_NAME, Body, FeatureCache, ensure_features  # noqa: E402

LABEL = "DRY RUN, not a result: "
EVAL_SEED = 12345
PHASES = ("1", "2", "3", "4")
TAKE = {"python": 2, "c": 1, "rust": 1}          # the 4 dry pages: 2 python, 1 c, 1 rust


def say(msg: str) -> None:
    print(LABEL + msg, flush=True)


def rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def trainer_speed(results: Path) -> dict | None:
    """The last train line's tokens_per_s_wall of the live codec v2 run (read-only)."""
    try:
        last = None
        for line in results.read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if "tokens_per_s_wall" in r:
                last = r
        return None if last is None else {k: last.get(k) for k in ("t", "step", "update", "tokens_per_s_wall", "tokens_per_s_train", "gpu_util")}
    except Exception as e:  # noqa: BLE001
        say(f"trainer speed unavailable ({type(e).__name__}: {str(e)[:80]})")
        return None


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--release", default=str(ROOT / "runs" / "exports" / "codebook" / "preview"))
    p.add_argument("--data", default=str(ROOT / "data" / "stack_v2"))
    p.add_argument("--scratch", default=str(Path.home() / ".hermes" / "cache" / "scratch" / "writer_exp"))
    p.add_argument("--dry", default=None, help="the dry_<stamp> folder of this run (the driver sets it)")
    p.add_argument("--phase", default="all", choices=("all", "0", *PHASES, "5"))
    p.add_argument("--check-pages", type=int, default=16, help="held-out pages per language for the A1-against-exam check")
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--threshold", type=float, default=0.3)
    p.add_argument("--threads", type=int, default=3)
    return p.parse_args(argv)


def dry_pages(a):
    """The 4 dry pages from eval_v2.npz: pages, languages, index within the language."""
    ev = DT.load_eval_pages(a.data)
    pool, langs, within = [], [], []
    for lang, n in TAKE.items():
        for i in range(n):
            pool.append(ev[lang][i])
            langs.append(lang)
            within.append(i)
    return ev, np.stack(pool), langs, within


# ---- phase 1 ---------------------------------------------------------------------------------------

def phase1(a, dry: Path) -> None:
    t0 = time.time()
    rel = R.load_release(a.release, verify_sha=True)
    exam = (rel.exam or {}).get("token_acc") or {}
    say(f"phase 1: release {rel.name} sha256 {rel.sha256} step {rel.step} params {rel.params:,} levels {len(rel.levels)} "
        f"units {sum(rel.levels)}; manifest exam tokens right {exam}; loaded and hashed in {time.time() - t0:.0f} s")
    markers = DT.markers_from_tokenizer(rel.tokenizer)
    say(f"FIM markers from the tokenizer: prefix {markers.prefix} suffix {markers.suffix} middle {markers.middle} pad {markers.pad}")
    model = rel.model
    t0 = time.time()
    exam_check = {}
    for lang in DT.LANGS:
        t = torch.from_numpy(rel_eval(lang, a.data)[:a.check_pages].astype(np.int64))
        ro = G0.dictionary_readouts(model, t, torch.device("cpu"), False, 2)
        s = TG.summarize_right(TG.tokens_right(ro, t))
        exam_check[lang] = s["tokens_right"]
        say(f"dictionary's own codes on {s['pages']} held-out {lang} pages: tokens right {s['tokens_right']:.2f} percent, "
            f"pages exact {s['pages_exact']}/{s['pages']}; manifest exam {exam.get(lang)} percent; "
            f"difference {s['tokens_right'] - float(exam.get(lang) or 0):+.2f} points (few pages: noisy)")
    say(f"A1 check took {time.time() - t0:.0f} s")
    _, pool4, langs, within = dry_pages(a)
    truth4 = torch.from_numpy(pool4.astype(np.int64))
    diff = TG.check_path(model, truth4)
    say(f"path check: max |idx_to_z_q(z_to_idx(z)) - vq(z)[0]| on the dry pages = {diff:.3e} (float32 rounding; the exam's z_q is rebuilt from the codes W1 trains on)")
    idx, _ = TG.teacher_codes(model, truth4)
    ro4, p4 = TG.readout_tokens(model, model.vq.idx_to_z_q(idx), return_prob=True)
    s = TG.summarize_right(TG.tokens_right(ro4, truth4))
    right = TG.tokens_right(ro4, truth4)
    say(f"dry pages (python 2, c 1, rust 1): dictionary codes {tuple(idx.shape)}, readout tokens right {s['tokens_right']:.2f} percent, exact {s['pages_exact']}/{s['pages']}; "
        f"the dictionary's own probability of its token: mean {float(p4.mean()):.3f}, where wrong {float(p4[~right].mean()):.3f}, where right {float(p4[right].mean()):.3f}")
    torch.save({"codes": idx, "readout": ro4, "p_dict": p4, "truth": truth4, "langs": langs, "within": within, "markers": vars(markers),
                "exam_check": exam_check}, dry / "phase1.pt")
    say(f"phase 1 done in {time.time() - t0:.0f} s, peak memory of this process {rss_gb():.2f} GB")


def rel_eval(lang, data):
    return DT.load_eval_pages(data)[lang]


# ---- phase 2 ---------------------------------------------------------------------------------------

def phase2(a, dry: Path) -> None:
    t0 = time.time()
    ph1 = torch.load(dry / "phase1.pt", weights_only=False)
    ro4, truth4, langs, p4 = ph1["readout"], ph1["truth"], ph1["langs"], ph1["p_dict"]
    markers = DT.Markers(**ph1["markers"])
    body = Body.load(BODY_NAME, "cpu", dtype=torch.float32, layer=-1)
    cache = FeatureCache(Path(a.scratch) / "cache", body.tag, width=body.width)
    say(f"phase 2: body {body.tag} loaded in {time.time() - t0:.0f} s, peak memory of this process {rss_gb():.2f} GB; cache {cache.dir}")
    _, pool4, _, _ = dry_pages(a)
    ev = DT.load_eval_pages(a.data)
    n_ctx, t0 = 0, time.time()
    for arm in ("span", "head64"):
        for i in range(len(pool4)):                                   # training contexts: pool index = cache page index
            ctx, sp = DT.build_context(pool4[i], arm, markers, rng=DT.seeded_rng(0, i))
            f = ensure_features(body, cache, f"eval-{langs[i]}", arm, i, 0, ctx, sp)
            n_ctx += 1
            if i == 0:
                say(f"  {arm} context of page 0 ({langs[0]}): ids {tuple(ctx.shape)}, features {tuple(f.shape)}, span {sp}")
        for lang in DT.LANGS:                                         # evaluation contexts: page 0 of each language, seed 12345
            ctx, sp = DT.build_context(ev[lang][0], arm, markers, rng=DT.seeded_rng(EVAL_SEED, 0))
            ensure_features(body, cache, f"eval-{lang}", arm, 0, EVAL_SEED, ctx, sp)
            n_ctx += 1
    say(f"  {n_ctx} contexts ensured in {time.time() - t0:.0f} s ({(time.time() - t0) / max(1, n_ctx):.1f} s per context, cached ones are hits); "
        f"{len(list(cache.dir.glob('*.pt')))} files in the cache")
    names = G0.name_mask(R.make_tokenizer("Qwen/Qwen2.5-Coder-1.5B"), truth4)
    say(f"  names by the cheap definition: {100 * float(names.float().mean()):.1f} percent of positions")
    t0 = time.time()
    res = G0.repair(body, ro4[:2], truth4[:2], G0.THRESHOLDS, names[:2], p_dict=p4[:2])
    say(f"G0 on 2 pages (dictionary readout) in {time.time() - t0:.0f} s:")
    for row in G0.g0_table(res, G0.THRESHOLDS):
        say("  " + row)
    for tau in G0.THRESHOLDS:
        g = G0.gate(res, tau)
        say(f"  gate at {tau} (the brief's rule): fix {g['fix_rate']:.4f} false-fix {g['false_fix_rate']:.5f} go_on={g['go_on']}")
    t0 = time.time()
    ceil = G1.ceiling_from_readouts(ro4, truth4, langs, body, a.threshold, R.make_tokenizer("Qwen/Qwen2.5-Coder-1.5B"), torch.device("cpu"), False, 2)
    o = ceil["overall"]
    say(f"G1 ceiling on 4 pages in {time.time() - t0:.0f} s: before exact {o['before']['pages_exact']}/{o['before']['pages']} tokens right "
        f"{o['before']['tokens_right']:.2f}; after repair at {a.threshold} (the brief's rule): exact {o['after']['pages_exact']}/{o['after']['pages']} tokens right {o['after']['tokens_right']:.2f}")
    say(f"phase 2 done, peak memory of this process {rss_gb():.2f} GB")


# ---- phase 3 ---------------------------------------------------------------------------------------

def phase3(a, dry: Path) -> None:
    t0 = time.time()
    rel = R.load_release(a.release, verify_sha=True, device="cpu")
    say(f"phase 3: release loaded again, sha256 {rel.sha256}; training on the 4 dry pages with a tiny writer "
        f"(width 64, 2 layers, 4 heads): these pages are held-out pages, so this is plumbing only")
    _, pool4, langs, _ = dry_pages(a)
    for arm in DT.ARMS:
        out = dry / f"train_{arm}"
        args = TR.parse_args(["--release", a.release, "--data", a.data, "--out", str(out), "--arm", arm, "--steps", str(a.steps), "--batch", str(a.batch),
                              "--lr", "1e-3", "--warmup", "1", "--layers", "2", "--width", "64", "--heads", "4", "--log-every", "1", "--eval-every", str(a.steps),
                              "--eval-pages", "1", "--eval-seed", str(EVAL_SEED), "--cache-dir", str(Path(a.scratch) / "cache"), "--device", "cpu",
                              "--threads", str(a.threads), "--train-source", "eval", "--span-seeds", "1", "--dry-run-label", "--g0-threshold", str(a.threshold)])
        e = TR.run(args, body=None, release=rel, repair_fn=None, pool=(pool4, langs, np.arange(len(pool4))))
        say(f"  arm {arm}: eval on {e['writer']['pages']} pages: A_writer {e['writer']['tokens_right']:.2f} A1 {e['A1']['tokens_right']:.2f} (percent tokens right); "
            f"writer exact pages {e['writer']['pages_exact']}; per level top-1 " + " ".join(f"{x:.2f}" for x in e["per_level_acc"]))
    say(f"phase 3 done in {time.time() - t0:.0f} s, peak memory of this process {rss_gb():.2f} GB")


# ---- phase 4 ---------------------------------------------------------------------------------------

def phase4(a, dry: Path) -> None:
    t0 = time.time()
    body = Body.load(BODY_NAME, "cpu", dtype=torch.float32, layer=-1)
    tok = R.make_tokenizer("Qwen/Qwen2.5-Coder-1.5B")
    say(f"phase 4: body loaded in {time.time() - t0:.0f} s, peak memory of this process {rss_gb():.2f} GB; A2 = the writer's readout after the selective repair at {a.threshold}")
    for arm in DT.ARMS:
        ro = torch.load(dry / f"train_{arm}" / "last_readouts.pt", weights_only=False)
        t = ro["truth"]
        nm = G0.name_mask(tok, t)
        res = G0.repair(body, ro["writer"], t, (a.threshold,), nm)
        rep = res["repaired"][a.threshold]
        s2 = TG.summarize_right(TG.tokens_right(rep, t))
        r = res["all"][a.threshold]
        say(f"  arm {arm}: A2 {s2['tokens_right']:.2f} percent, exact {s2['pages_exact']}/{s2['pages']}; G0 on the writer's readout at {a.threshold}: "
            f"fix {r['fix_rate']:.4f} false-fix {r['false_fix_rate']:.5f} (wrong {r['n_wrong']}, right {r['n_right']}; names fix "
            f"{res['names'][a.threshold]['fix_rate']:.4f} false-fix {res['names'][a.threshold]['false_fix_rate']:.5f})")
        res_d = G0.repair(body, ro["A1"], t, (a.threshold,), nm)
        s1 = TG.summarize_right(TG.tokens_right(res_d["repaired"][a.threshold], t))
        say(f"  arm {arm}: A1 repaired {s1['tokens_right']:.2f} percent, exact {s1['pages_exact']}/{s1['pages']}")
    say(f"phase 4 done in {time.time() - t0:.0f} s, peak memory of this process {rss_gb():.2f} GB")


PHASE_FN = {"1": phase1, "2": phase2, "3": phase3, "4": phase4}


def run_phase(a, name: str, dry: Path) -> int:
    """One phase in a fresh interpreter under the same cgroup; its peak memory is written next to the results."""
    cmd = [sys.executable, __file__, "--phase", name, "--release", a.release, "--data", a.data, "--scratch", a.scratch, "--dry", str(dry),
           "--check-pages", str(a.check_pages), "--steps", str(a.steps), "--batch", str(a.batch), "--threshold", str(a.threshold), "--threads", str(a.threads)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1")
    rc = subprocess.run(cmd, env=env, cwd=str(ROOT)).returncode
    return rc


def main(argv=None) -> int:
    a = parse_args(argv)
    torch.set_num_threads(a.threads)
    if a.phase != "all":
        dry = Path(a.dry)
        PHASE_FN[a.phase](a, dry)
        (dry / f"peak_{a.phase}.txt").write_text(f"{rss_gb():.3f}\n")
        return 0
    t_start = time.time()
    scratch = Path(a.scratch).expanduser()
    dry = scratch / f"dry_{time.strftime('%Y%m%d_%H%M%S')}"
    dry.mkdir(parents=True, exist_ok=True)
    say(f"scratch {dry}; torch {torch.__version__}, {a.threads} threads, device cpu, no graphics card; one process per phase")
    before = trainer_speed(ROOT / "runs" / "codec_v2" / "results.jsonl")
    say(f"phase 0: live trainer speed before: {before}")
    (dry / "speed_before.json").write_text(json.dumps(before))
    for name in PHASES:
        rc = run_phase(a, name, dry)
        if rc != 0:
            say(f"phase {name} failed with exit code {rc}; stopping (nothing above is a result)")
            return rc
    after = trainer_speed(ROOT / "runs" / "codec_v2" / "results.jsonl")
    say(f"phase 5: live trainer speed after: {after}")
    if before and after and before.get("tokens_per_s_wall") and after.get("tokens_per_s_wall"):
        say(f"trainer tokens_per_s_wall before {before['tokens_per_s_wall']:.0f} (step {before['step']}) after {after['tokens_per_s_wall']:.0f} (step {after['step']}): "
            f"{100 * (after['tokens_per_s_wall'] / before['tokens_per_s_wall'] - 1):+.1f} percent")
    peaks = {n: float((dry / f"peak_{n}.txt").read_text()) for n in PHASES}
    say(f"peak memory per phase (GB, the process's own high-water mark, file pages included): " + ", ".join(f"phase {n} {v:.2f}" for n, v in peaks.items()))
    say(f"total {time.time() - t_start:.0f} s; everything above is DRY RUN, not a result")
    return 0


if __name__ == "__main__":
    sys.exit(main())
