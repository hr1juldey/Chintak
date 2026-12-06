"""Grow the codebook by appending full-resolution levels on top of a trained checkpoint (owner's order, 6 December 2026).

What it does, and nothing else:
  1. builds the model of the checkpoint's own config (the old ladder) and loads the checkpoint into it, strictly;
  2. builds the model of the new config (the old ladder plus `extra_full_levels` at full resolution) and copies every
     tensor of the old model into it by name: the dictionaries, their moving averages, the mixers;
  3. gives each new level a dictionary from the codebook's own k-means starter, one level after the other, each fitted
     on what the levels before it left over, on real pool pages (never the exam pages);
  4. carries everything else of the checkpoint over untouched: the optimizer, the feeder, the random states, the step
     counters, the MLflow run; writes the new config hash so the trainer accepts the file as its own;
  5. proves the copy on real pages: every old tensor equal bit for bit; the old ladder of the new model reads the
     same tokens right as the old model; reports what the new levels add.
The trainer is never started here and nothing is written into runs/codec_v2: the file goes where --out says.
Plan: docs/handoff/PLAN_APPEND_48.md. Tests: tests/test_codec_v2_append.py."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import codec_v2_train as T  # noqa: E402

LANGS = ("python", "c", "rust")
PER_LEVEL = re.compile(r"^vq\.(?:embeddings\.|ema_cluster_size_|ema_w_|codebook_hit_)(\d+)")


def _trainable(model) -> list[str]:
    return [n for n, p in model.named_parameters() if p.requires_grad]


@torch.no_grad()
def partial_residual(q, z, n_levels: int):
    """What is left of z after its first n_levels levels, walked exactly as the quantizer's forward walks them
    (nothing is updated). With all the levels it is the residual behind the reconstruction."""
    B, L, C = z.shape
    last = len(q.levels) - 1
    rest = z.float().clone()
    for i in range(n_levels):
        level = q.levels[i]
        flat_blc = q._down_for_quant(rest, i, level) if i != last else rest
        flat = flat_blc.reshape(-1, C)
        idx = torch.argmin(q._distances(flat, q.embeddings[i].weight), dim=1).view(B, level)
        q_blc = q.embeddings[i](idx)
        if i == 0 and q.learned_l1_sampling:
            q_blc = flat_blc + (q_blc - flat_blc).detach()
        quant = q._up_to_full(q_blc, i, L) if i != last else q_blc
        rest = rest - q._apply_quant_resi(quant, i)
    return rest


def extend_model(old, new) -> int:
    """Copy every tensor of the old model into the new one by name. A missing name or another shape is refused, and
    whatever is new must belong to a level the old model did not have. Returns the number of tensors copied."""
    src, dst = old.state_dict(), new.state_dict()
    for k, v in src.items():
        if k not in dst:
            raise SystemExit(f"the new model has no tensor {k}")
        if dst[k].shape != v.shape:
            raise SystemExit(f"{k}: the old shape {tuple(v.shape)} does not fit the new {tuple(dst[k].shape)}")
    n_old = len(old.vq.levels)
    for k in dst:
        if k not in src:
            m = PER_LEVEL.match(k)
            if not (m and int(m.group(1)) >= n_old):
                raise SystemExit(f"{k} is new and belongs to no appended level")
    new.load_state_dict({**dst, **src}, strict=True)
    return len(src)


@torch.no_grad()
def fit_new_levels(new, pages: dict, seed: int, n_old: int, n_fit: int | None = None, chunk: int = 32) -> list[dict]:
    """One appended level after the other on real pages: the codebook's own k-means starter on what the levels before
    it left over. The starter sets counter 1 and average = centre, the state the codebook's formula is stable from."""
    torch.manual_seed(seed)
    q = new.vq
    dev = next(new.parameters()).device
    new.eval()
    xs = [torch.as_tensor(np.ascontiguousarray(a if n_fit is None else a[:n_fit])).to(dev).long() for a in pages.values()]
    n_pages, L, E = sum(x.shape[0] for x in xs), xs[0].shape[1], new.encoder.wte.weight.shape[1]
    rest = torch.empty(n_pages, L, E, device=dev)
    row = 0
    for x in xs:
        for i in range(0, len(x), chunk):
            part = x[i:i + chunk]
            rest[row + i:row + i + part.shape[0]] = partial_residual(q, new._encode_pre_quant(part), n_old)
        row += len(x)
    info = []
    for j in range(n_old, len(q.levels)):
        samples = rest.reshape(-1, E)
        before = float((samples ** 2).sum(1).mean())
        q.kmeans_init_level(j, samples)
        used = torch.zeros(q.vqvae_vocab_sizes[j], dtype=torch.bool, device=dev)
        for i in range(0, n_pages, chunk):
            r = rest[i:i + chunk]
            idx = torch.argmin(q._distances(r.reshape(-1, E), q.embeddings[j].weight), dim=1)
            used[idx] = True
            qc = q.embeddings[j](idx).view(r.shape[0], q.levels[j], E)
            rest[i:i + chunk] = r - q._apply_quant_resi(qc, j)
        info.append({"level": j + 1, "slots": q.levels[j], "energy_before": before,
                     "energy_after": float((rest ** 2).sum(-1).mean()), "codes_in_use": int(used.sum())})
    return info


@torch.no_grad()
def tokens_right(model, arr, amp: bool = False, n_levels: int | None = None, bs: int = 16) -> float:
    """Tokens right through the codes in percent, the trainer's own way (evaluate in codec_v2_train.py). With n_levels
    only the first n_levels of the model are used."""
    model.eval()
    dev = next(model.parameters()).device
    ok = n = 0
    for i in range(0, len(arr), bs):
        x = torch.as_tensor(np.ascontiguousarray(arr[i:i + bs])).to(dev).long()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            z = model._encode_pre_quant(x)
            z_q = z - partial_residual(model.vq, z, n_levels or len(model.vq.levels))
            h = T.hidden_before_head(model, z_q).reshape(-1, z_q.shape[-1])
            xf, ol = x.reshape(-1), model.decoder.output_layer
            eq = torch.cat([ol(h[j:j + 2048]).argmax(-1) == xf[j:j + 2048] for j in range(0, h.shape[0], 2048)])
        ok += int(eq.sum())
        n += x.numel()
    return 100.0 * ok / n


def append_checkpoint(ck: dict, c_old: dict, c_new: dict, pages: dict, seed: int = 0, device: str = "cpu",
                      n_fit: int | None = None) -> tuple[dict, dict]:
    """The checkpoint of the old ladder turned into the checkpoint of the new one. Nothing in `ck` is changed."""
    n_old, n_new = len(T.levels_of(c_old)), len(T.levels_of(c_new))
    if n_new <= n_old or T.levels_of(c_new)[:n_old] != T.levels_of(c_old):
        raise SystemExit("nothing to append: the new ladder must be the old one with levels added at the end")
    want = T.config_hash(c_old, seed)
    if ck.get("cfg_hash") != want:
        raise SystemExit(f"the checkpoint was not made with the old config: it carries {ck.get('cfg_hash')!r}, "
                         f"the old config hashes to {want}")
    old, new = T.build(c_old, seed).to(device), T.build(c_new, seed).to(device)
    old.load_state_dict(ck["model"])                                   # strict: the shapes must be the old ladder's
    if _trainable(old) != _trainable(new):
        raise SystemExit("the new model would not carry the optimizer state over: its trainable parameters differ")
    n_copied = extend_model(old, new)
    info = fit_new_levels(new, pages, seed, n_old, n_fit)
    out = dict(ck)
    out["model"] = {k: v.detach().to("cpu", copy=True) for k, v in new.state_dict().items()}   # trainer checkpoints live on the processor
    out["cfg_hash"] = T.config_hash(c_new, seed)
    out["appended"] = {"levels": n_new - n_old, "from_step": ck.get("step"), "from_cfg_hash": want, "fit": info}
    return out, {"copied_tensors": n_copied, "levels": info}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="a checkpoint file of the old ladder")
    ap.add_argument("--out", required=True, help="where the new checkpoint goes (never inside runs/codec_v2)")
    ap.add_argument("--pool-dir", default=str(ROOT / "runs" / "codec_v2_ab"), help="folder of pool_<language>.npy")
    ap.add_argument("--fit-pages", type=int, default=200, help="pages a language the new dictionaries are fitted on")
    ap.add_argument("--fit-offset", type=int, default=2000, help="first pool row: away from the rows the A/B arms train on")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exam", default=str(ROOT / "data" / "stack_v2" / "eval_v2.npz"))
    ap.add_argument("--skip-exam", action="store_true", help="no reading of the exam pages (tests and smoke runs)")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    live = (ROOT / "runs" / "codec_v2").resolve()
    if out == live or live in out.parents:
        raise SystemExit("refusing to write into runs/codec_v2: that folder is changed by hand, at the stop")
    if a.device.startswith("cuda"):
        busy = subprocess.run(["systemctl", "--user", "is-active", "cb2-codebook-v2"], capture_output=True, text=True,
                              env={**os.environ, "XDG_RUNTIME_DIR": f"/run/user/{os.getuid()}"}, check=False).stdout.strip()
        if busy == "active":
            raise SystemExit("the live trainer is running: the card is not free for a conversion")
    pools = {}
    for lang in LANGS:
        f = Path(a.pool_dir) / f"pool_{lang}.npy"
        if not f.exists():
            raise SystemExit(f"{f} is missing")
        arr = np.load(f, mmap_mode="r")
        if a.fit_offset + a.fit_pages > arr.shape[0]:
            raise SystemExit(f"{f}: {arr.shape[0]} pages, cannot take rows {a.fit_offset} to {a.fit_offset + a.fit_pages}")
        pools[lang] = np.array(arr[a.fit_offset:a.fit_offset + a.fit_pages])
    c_new = dict(T.FULL)
    c_old = {k: v for k, v in c_new.items() if k != "extra_full_levels"}
    n_old = len(T.levels_of(c_old))
    t0 = time.time()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    new, rep = append_checkpoint(ck, c_old, c_new, pools, seed=a.seed, device=a.device)
    amp = a.device.startswith("cuda")
    same = all(torch.equal(ck["model"][k], new["model"][k]) for k in ck["model"])
    exam = {}
    if not a.skip_exam:
        ev = np.load(a.exam)
        old_m = T.build(c_old, a.seed).to(a.device)
        old_m.load_state_dict(ck["model"])
        new_m = T.build(c_new, a.seed).to(a.device)
        new_m.load_state_dict(new["model"])
        for lang in LANGS:
            exam[lang] = {"old_model": tokens_right(old_m, ev[lang], amp),
                          "new_model_old_ladder": tokens_right(new_m, ev[lang], amp, n_levels=n_old),
                          "new_model": tokens_right(new_m, ev[lang], amp)}
    tmp = out.with_name(out.name + ".tmp")
    torch.save(new, tmp)
    os.replace(tmp, out)
    report = {"ckpt": str(Path(a.ckpt).resolve()), "out": str(out), "sha256": sha256(out), "bytes": out.stat().st_size,
              "step": new.get("step"), "update": new.get("update"), "tokens": ck.get("tokens"),
              "old_cfg_hash": ck["cfg_hash"], "new_cfg_hash": new["cfg_hash"], "levels": len(T.levels_of(c_new)),
              "appended": new["appended"]["levels"], "old_tensors_bit_equal": same, **rep,
              "fit_pages_a_language": a.fit_pages, "fit_offset": a.fit_offset,
              "exam": exam, "wall_s": round(time.time() - t0, 1), "time": time.strftime("%Y-%m-%d %H:%M:%S"),
              "git": subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                                    check=False).stdout.strip()}
    out.with_suffix(".report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"appended {report['appended']} levels on checkpoint step {report['step']} ({report['levels']} in all); "
          f"{rep['copied_tensors']} tensors copied, old tensors bit for bit equal: {same}; {report['wall_s']} s", flush=True)
    for d in rep["levels"]:
        print(f"  level {d['level']:2d}: slots {d['slots']:4d} | codes in use {d['codes_in_use']:4d} | "
              f"leftover energy {d['energy_before']:.3f} -> {d['energy_after']:.3f}", flush=True)
    for lang, d in exam.items():
        print(f"  {lang:6s}: old model {d['old_model']:.3f} | new model, old ladder only {d['new_model_old_ladder']:.3f} | "
              f"new model, all levels {d['new_model']:.3f} tokens right", flush=True)
    print(f"written {out} (sha256 {report['sha256'][:16]}...)", flush=True)
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
