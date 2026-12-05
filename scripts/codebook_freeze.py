"""Cut a named release out of a training checkpoint: weights only, bit-identical, with a manifest.

Why: writer experiments must name exactly one codebook. A training checkpoint carries optimizer
state and feeder state, changes every hour, and is 2.26 GB. A release is the model's state dict
alone (about 0.82 GB in 32-bit floats), the run's config, and a manifest that fixes its identity:
sha256 of the weights, step, update, tokens, the last exam at or before that step, config hash, commit.

    uv run python scripts/codebook_freeze.py --name preview --run runs/codec_v2 --out runs/exports/codebook/preview

Rules. Reads the slot that LATEST.json names (that is the complete one). Never writes inside the run
folder. Re-reads what it wrote and compares every tensor with the source before it says "verified".
A name is either "preview" or a version like v2.0. Nothing here touches the training process."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import torch

LANGS = ("python", "c", "rust")
NAME_RULE = re.compile(r"^(preview|v\d+\.\d+)$")


def load_slot(run: Path) -> tuple[dict, str, dict]:
    latest = json.loads((run / "LATEST.json").read_text())
    path = run / f"ckpt_{latest['slot']}.pt"
    state = torch.load(path, map_location="cpu", weights_only=False)
    return state, path.name, latest


def strip(state: dict) -> dict[str, torch.Tensor]:
    """The model's tensors only, cloned off any other storage, on the cpu, in their stored dtype."""
    out: dict[str, torch.Tensor] = {}
    for k, v in state["model"].items():
        t = v.detach().cpu().clone() if isinstance(v, torch.Tensor) else None
        if t is None:
            raise TypeError(f"state dict entry {k} is not a tensor")
        out[k] = t
    return out


def same_weights(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> bool:
    return set(a) == set(b) and all(a[k].dtype == b[k].dtype and a[k].shape == b[k].shape and torch.equal(a[k], b[k]) for k in a)


def exam_at_step(results: Path, step: int) -> dict | None:
    """The last exam logged at or before the checkpoint's step, as the trainer wrote it."""
    best = None
    for line in results.read_text().splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if "eval/token_acc_python" in r and r.get("step", 10 ** 12) <= step:
            best = r
    if best is None:
        return None
    return {"time": best["t"], "step": best.get("step"),
            "token_acc": {l: best.get(f"eval/token_acc_{l}") for l in LANGS},
            "window_exact_percent": {l: best.get(f"eval/window_exact_{l}") for l in LANGS}}


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_manifest(name: str, weights_path: Path, latest: dict, exam: dict | None, config: dict,
                  git_sha: str, weights: dict[str, torch.Tensor], verified: bool) -> dict:
    m = config.get("model", {})
    return {
        "name": name,
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "what": "codebook v2 release: the model's state dict only, bit-identical to the training checkpoint",
        "not_for_results": name == "preview",
        "source": {"slot_file_step": latest["step"], "update": latest["update"], "tokens": latest["tokens"],
                   "checkpoint_time": datetime.fromtimestamp(latest["time"]).astimezone().isoformat(timespec="seconds")},
        "exam_at_or_before_step": exam,
        "config_hash": config.get("cfg_hash"),
        "git_commit": git_sha,
        "weights": {"file": weights_path.name, "bytes": weights_path.stat().st_size, "sha256": sha256_of(weights_path),
                    "key": "model", "tensors": len(weights),
                    "values_in_all_tensors": int(sum(t.numel() for t in weights.values())),
                    "float_values": int(sum(t.numel() for t in weights.values() if t.is_floating_point())),
                    "dtypes": sorted({str(t.dtype) for t in weights.values()})},
        "contract": {"tokenizer": m.get("tokenizer"), "vocab": m.get("vocab"), "ctx": m.get("ctx"), "K": m.get("K"),
                     "E": m.get("E"), "heads": m.get("heads"), "dec": m.get("dec"), "codes": m.get("codes"),
                     "levels": config.get("levels"), "mixture": config.get("mixture")},
        "build": "scripts.codec_v2_train.build(config['model']); load_state_dict(torch.load(weights.pt, map_location='cpu')['model'], strict=True)",
        "exam": "scripts.codec_v2_train.evaluate(model, blocks, device, amp) on data/stack_v2/eval_v2.npz",
        "verified_bit_identical_after_reload": verified,
    }


def write_release(run: Path, out: Path, name: str, git_sha: str = "unknown") -> dict:
    if not NAME_RULE.match(name):
        raise SystemExit(f"name must be 'preview' or a version like v2.0; got {name!r}")
    run, out = run.resolve(), out.resolve()
    if out == run or run in out.parents:
        raise SystemExit(f"refusing to write inside the run folder ({out})")
    state, _slot_file, latest = load_slot(run)
    weights = strip(state)
    exam = exam_at_step(run / "results.jsonl", latest["step"])
    config = json.loads((run / "config.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    wpath = out / "weights.pt"
    torch.save({"model": weights, "name": name}, wpath)
    back = torch.load(wpath, map_location="cpu", weights_only=False)["model"]
    verified = same_weights(weights, back)
    del back, state
    manifest = make_manifest(name, wpath, latest, exam, config, git_sha, weights, verified)
    (out / "config.json").write_text(json.dumps(config, indent=1))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "Cut a named release out of a training checkpoint").split("\n")[0])
    ap.add_argument("--name", required=True)
    ap.add_argument("--run", default="runs/codec_v2")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        sha = "unknown"
    t0 = time.time()
    m = write_release(Path(a.run), Path(a.out), a.name, sha)
    w = m["weights"]
    print(f"release {m['name']}: step {m['source']['slot_file_step']:,}, {w['tensors']} tensors, {w['float_values']:,} float values, "
          f"{w['dtypes']}, {w['bytes'] / 1e9:.2f} GB, sha256 {w['sha256'][:16]}..., "
          f"verified {m['verified_bit_identical_after_reload']}, {time.time() - t0:.0f} s")
    e = m["exam_at_or_before_step"]
    if e:
        print("exam at or before that step:", e["time"], {k: round(v, 2) for k, v in e["token_acc"].items() if v is not None})
    else:
        print("no exam logged at or before that step")
    return 0 if m["verified_bit_identical_after_reload"] else 1


if __name__ == "__main__":
    sys.exit(main())
