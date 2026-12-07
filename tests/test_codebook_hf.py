"""Tests for scripts/codebook_hf.py: a release is packed against its manifest, the card carries the release's
own numbers and hashes and keeps the old body as history, and the read-back compares sizes and the Hub's
sha256 for every file. The Hub is never touched: a FakeApi stands in for it."""
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import codebook_hf as H  # noqa: E402

LEVELS = [1, 1, 2, 2, 1024]
OLD_CARD = """---
license: other
tags:
- research
---

Two lines live in this repository.

## Codebook v2 (the current line)

### What it is, in plain words

An encoder turns one page into 5,109 discrete codes in 32 levels.
"""


def _release(tmp: Path, name="v2.0-test", preview=False) -> Path:
    d = tmp / name
    d.mkdir()
    w = d / "weights.pt"
    w.write_bytes(b"the state dict, as bytes" * 3)
    sha = hashlib.sha256(w.read_bytes()).hexdigest()
    config = {"levels": LEVELS, "model": {"ctx": 1024}}
    manifest = {
        "name": name, "not_for_results": preview, "config_hash": "1ac3c1ec3c40", "git_commit": "0054fe9",
        "weights": {"file": "weights.pt", "sha256": sha, "tensors": 40, "float_values": 230393984},
        "contract": {"levels": LEVELS, "codes": 4096, "E": 384, "K": 32, "heads": 6, "dec": 10, "ctx": 1024,
                     "vocab": 151936, "tokenizer": "Qwen/Qwen2.5-Coder-1.5B", "mixture": {"python": 0.5, "c": 0.35, "rust": 0.15}},
        "exam_at_or_before_step": {"time": "2026-12-08T09:30+05:30", "step": 271200,
                                   "token_acc": {"python": 99.28, "c": 98.69, "rust": 99.66},
                                   "window_exact_percent": {"python": 21.48, "c": 37.5, "rust": 43.36}},
        "source": {"slot_file_step": 271200, "update": 8473, "tokens": 2.22e9},
    }
    (d / "config.json").write_text(json.dumps(config))
    (d / "manifest.json").write_text(json.dumps(manifest))
    return d


def _eval(tmp: Path) -> Path:
    p = tmp / "eval_v2.npz"
    p.write_bytes(b"npz pages" * 100)
    return p


def test_pack_records_every_file_with_its_size_and_hash(tmp_path):
    rel = _release(tmp_path)
    ev = _eval(tmp_path)
    st = H.pack(rel, ev, tmp_path / "hf")
    assert set(st["files"]) == {f"codebook-v2/{n}" for n in ("weights.pt", "config.json", "manifest.json", "eval_v2.npz")}
    for path, v in st["files"].items():
        local = tmp_path / "hf" / path.split("/")[-1]
        assert v["bytes"] == local.stat().st_size and v["sha256"] == H.sha256_of(local)
    assert st["name"] == "v2.0-test" and st["levels"] == LEVELS


def test_pack_refuses_weights_that_differ_from_the_manifest(tmp_path):
    rel = _release(tmp_path)
    (rel / "weights.pt").write_bytes(b"another state dict")
    with pytest.raises(ValueError, match="sha256"):
        H.pack(rel, _eval(tmp_path), tmp_path / "hf")


def test_pack_refuses_a_preview_and_a_level_mismatch(tmp_path):
    with pytest.raises(ValueError, match="preview"):
        H.pack(_release(tmp_path, "preview", preview=True), _eval(tmp_path), tmp_path / "hf")
    rel = _release(tmp_path)
    cfg = json.loads((rel / "config.json").read_text())
    cfg["levels"] = LEVELS[:-1]
    (rel / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="levels"):
        H.pack(rel, _eval(tmp_path), tmp_path / "hf")


def test_card_puts_the_release_on_top_and_keeps_the_old_body_as_history(tmp_path):
    rel = _release(tmp_path)
    st = H.pack(rel, _eval(tmp_path), tmp_path / "hf")
    card = H.render_card(st, {"levels": LEVELS}, OLD_CARD, {"text": "Trained 57 hours on one RTX 3060."})
    assert card.startswith("---\nlicense: other\ntags:\n- research\n---"), "the old front matter is kept"
    assert card.index("release v2.0-test") < card.index("## History"), "the release comes before the history"
    assert "## History: the card before release v2.0-test" in card
    assert "An encoder turns one page into 5,109 discrete codes in 32 levels." in card, "the old body is kept whole"
    assert "99.28" in card and "37.50" in card and "43.36" in card, "the numbers come from the manifest"
    assert "5,109" not in card.split("## History")[0] and "1,030" in card, "the new section counts the new units"
    for path, v in st["files"].items():
        assert v["sha256"][:16] in card and f"{v['bytes']:,}" in card, f"{path}'s hash and size are in the card"
    assert "Trained 57 hours on one RTX 3060." in card and "0054fe9" in card


def test_card_without_an_old_card_still_has_a_front_matter(tmp_path):
    rel = _release(tmp_path)
    st = H.pack(rel, _eval(tmp_path), tmp_path / "hf")
    card = H.render_card(st, {}, "", {})
    assert card.startswith("---\nlicense: other\n") and "## History" in card


@dataclass
class _Lfs:
    sha256: str


@dataclass
class _Sib:
    rfilename: str
    size: int
    lfs: _Lfs | None = None


class FakeApi:
    def __init__(self, siblings, stage_dir=None):
        self.siblings = siblings
        self.stage_dir = stage_dir
        self.fetched = []

    def repo_info(self, repo, files_metadata=False):
        return type("Info", (), {"siblings": self.siblings})()

    def fetch(self, name):
        self.fetched.append(name)
        return str(self.stage_dir / name)


def test_verify_reads_every_file_back_and_counts_the_mismatches(tmp_path):
    rel = _release(tmp_path)
    st = H.pack(rel, _eval(tmp_path), tmp_path / "hf")
    f = st["files"]
    big = f["codebook-v2/weights.pt"]
    small = f["codebook-v2/config.json"]
    ok = FakeApi([_Sib("codebook-v2/weights.pt", big["bytes"], _Lfs(big["sha256"])),
                  _Sib("codebook-v2/config.json", small["bytes"]),
                  _Sib("codebook-v2/manifest.json", f["codebook-v2/manifest.json"]["bytes"]),
                  _Sib("codebook-v2/eval_v2.npz", f["codebook-v2/eval_v2.npz"]["bytes"])], tmp_path / "hf")
    assert H.verify(tmp_path / "hf", api=ok) == 0
    assert ok.fetched == ["config.json", "manifest.json", "eval_v2.npz"], "small files are fetched back and hashed"
    wrong = FakeApi([_Sib("codebook-v2/weights.pt", big["bytes"], _Lfs("0" * 64)),
                     _Sib("codebook-v2/config.json", small["bytes"] + 1)], tmp_path / "hf")
    assert H.verify(tmp_path / "hf", api=wrong) == 4, "a wrong hash, a wrong size and two missing files"


def test_upload_sends_the_small_files_then_the_weights_then_the_card_last(tmp_path, monkeypatch):
    rel = _release(tmp_path)
    st = H.pack(rel, _eval(tmp_path), tmp_path / "hf")
    (tmp_path / "hf" / "README.md").write_text(H.render_card(st, {"levels": LEVELS}, OLD_CARD, {}))

    class UpApi(FakeApi):
        def __init__(self):
            super().__init__([], tmp_path / "hf")
            self.calls = []

        def whoami(self):
            return {"name": "someone"}

        def create_repo(self, repo_id, exist_ok=False):
            self.calls.append(("create_repo", repo_id))

        def upload_file(self, path_or_fileobj, path_in_repo, repo_id, commit_message=""):
            self.calls.append(("upload", path_in_repo, Path(path_or_fileobj).name, repo_id))

    fake = UpApi()
    monkeypatch.setattr("huggingface_hub.HfApi", lambda: fake)
    assert H.upload(tmp_path / "hf") == 0
    assert [c[1] for c in fake.calls] == ["riju279/chintak", "codebook-v2/config.json", "codebook-v2/manifest.json",
                                          "codebook-v2/eval_v2.npz", "codebook-v2/weights.pt", "README.md"]
    assert all(c[3] == "riju279/chintak" for c in fake.calls[1:]), "every file lands in the project repository"
    fake_fail = UpApi()

    def boom(**kw):
        raise RuntimeError("network down")

    fake_fail.upload_file = boom
    monkeypatch.setattr("huggingface_hub.HfApi", lambda: fake_fail)
    assert H.upload(tmp_path / "hf") == 1, "a failed upload is a failure, with a FAILED line a file"


def test_verify_reports_a_stale_or_missing_card(tmp_path):
    rel = _release(tmp_path)
    st = H.pack(rel, _eval(tmp_path), tmp_path / "hf")
    (tmp_path / "hf" / "README.md").write_text("the new card\n")
    f = st["files"]
    sibs = [_Sib(p, v["bytes"], _Lfs(v["sha256"]) if p.endswith(".pt") else None) for p, v in f.items()]
    card = (tmp_path / "hf" / "README.md").stat().st_size
    fresh = FakeApi([*sibs, _Sib("README.md", card)], tmp_path / "hf")
    assert H.verify(tmp_path / "hf", api=fresh) == 0
    stale = FakeApi([*sibs, _Sib("README.md", card - 1)], tmp_path / "hf")
    assert H.verify(tmp_path / "hf", api=stale) == 1, "a card not yet replaced on the Hub is one mismatch"
