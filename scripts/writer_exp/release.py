"""Load a codebook release exactly as its manifest says: build from config, load strict, verify when asked.

A release folder holds weights.pt (the model's state dict under the key `model`, scripts/codebook_freeze.py:117),
config.json (the run's config; its `model` dict is what scripts.codec_v2_train.build takes) and manifest.json
(the sha256 of weights.pt, the contract, the exam at or before the step). The manifest's own build line is
"scripts.codec_v2_train.build(config['model']); load_state_dict(torch.load(weights.pt, map_location='cpu')
['model'], strict=True)" (codebook_freeze.py:99). Nothing here writes.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import codec_v2_train as T  # noqa: E402

WEIGHTS_FILE = "weights.pt"


class ReleaseMismatch(RuntimeError):
    """The files of a release do not agree with each other or with the manifest."""


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class Release:
    model: torch.nn.Module
    tokenizer: object
    config: dict
    manifest: dict | None
    levels: list
    params: int
    name: str
    sha256: str | None
    dir: Path
    weights: Path
    exam: dict | None = None
    step: int | None = None


def make_tokenizer(name: str):
    """The contract tokenizer by name (from the local cache, offline), or the tiny byte tokenizer of the trainer."""
    if name == "bytes":
        return T.ByteTok()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(name)


def load_release(release_dir, verify_sha: bool = False, device: str = "cpu") -> Release:
    """Build the model from config.json, load weights.pt strict, check what can be checked, return eval mode.

    verify_sha=True hashes weights.pt and raises ReleaseMismatch when it differs from the manifest. With
    False the hash is not computed and `sha256` in the result is None, so a result can never name a hash it
    did not check. The model's parameters all have requires_grad False.
    """
    d = Path(release_dir)
    config = json.loads((d / "config.json").read_text())
    mpath = d / "manifest.json"
    manifest = json.loads(mpath.read_text()) if mpath.exists() else None
    c = config["model"]
    model = T.build(c)
    wname = manifest["weights"]["file"] if manifest else WEIGHTS_FILE
    wpath = d / wname
    blob = torch.load(wpath, map_location="cpu", weights_only=False)
    if "model" not in blob:
        raise ReleaseMismatch(f"{wpath} has no key 'model'; keys: {list(blob)[:5]}")
    model.load_state_dict(blob["model"], strict=True)
    del blob
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    levels = [int(x) for x in model.vq.levels]
    if "levels" in config and [int(x) for x in config["levels"]] != levels:
        raise ReleaseMismatch(f"config.json levels {config['levels']} differ from the model's {levels}")
    n = sum(p.numel() for p in model.parameters())
    sha = None
    exam, step = None, None
    if manifest is not None:
        w = manifest.get("weights", {})
        contract = manifest.get("contract", {})
        if contract.get("levels") is not None and [int(x) for x in contract["levels"]] != levels:
            raise ReleaseMismatch(f"manifest contract levels {contract['levels']} differ from the model's {levels}")
        if contract.get("vocab") is not None and int(contract["vocab"]) != model.in_vocab_size:
            raise ReleaseMismatch(f"manifest contract vocab {contract['vocab']} differs from the model's {model.in_vocab_size}")
        if config.get("params") is not None and int(config["params"]) != n:
            raise ReleaseMismatch(f"config.json says {config['params']} parameters, the model has {n}")
        if w.get("bytes") is not None and wpath.stat().st_size != int(w["bytes"]):
            raise ReleaseMismatch(f"{wname} is {wpath.stat().st_size} bytes, the manifest says {w['bytes']}")
        if verify_sha:
            sha = sha256_of(wpath)
            if w.get("sha256") is None:
                raise ReleaseMismatch("verify_sha asked but the manifest has no sha256")
            if sha != w["sha256"]:
                raise ReleaseMismatch(f"{wname} sha256 {sha} differs from the manifest's {w['sha256']}")
        exam = manifest.get("exam_at_or_before_step")
        step = (manifest.get("source") or {}).get("slot_file_step")
    return Release(model=model, tokenizer=make_tokenizer(c["tokenizer"]), config=config, manifest=manifest,
                   levels=levels, params=n, name=(manifest or {}).get("name", d.name), sha256=sha, dir=d,
                   weights=wpath, exam=exam, step=step)
