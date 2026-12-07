"""Ship a codebook release to the Hugging Face Hub: pack, card, upload, verify.

The Hub repository is riju279/chintak (public). A release lives under codebook-v2/ and every new release
replaces the same four paths in place: weights.pt (the state dict under the key `model`, 1.2 GB), config.json,
manifest.json, eval_v2.npz (the held-out pages the card's numbers were measured on; a downloader who cannot
re-run them has no gate). The card's new section goes on top of README.md and the old body is kept whole as
history (skill: huggingface-model-release).

    uv run python scripts/codebook_hf.py pack  runs/exports/codebook/v2.0 --eval data/stack_v2/eval_v2.npz --out runs/exports/codebook/hf
    uv run python scripts/codebook_hf.py card  runs/exports/codebook/hf --old <README.md fetched from the Hub> --mlflow 311b4169...
    uv run python scripts/codebook_hf.py upload runs/exports/codebook/hf          # small files, then weights.pt; a sentinel line a file
    uv run python scripts/codebook_hf.py verify runs/exports/codebook/hf          # read-back by API: sizes and the Hub's LFS sha256

upload and verify talk to the Hub; pack and card never do. The token is read by huggingface_hub from its own
place and is never printed. A file over 100 MB takes minutes: run `upload` as a background process and wait
for its sentinel lines (ALL UPLOADED or FAILED), never for a green call alone.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REPO = "riju279/chintak"
PREFIX = "codebook-v2"
SMALL = ("config.json", "manifest.json", "eval_v2.npz")
BIG = "weights.pt"
LANGS = ("python", "c", "rust")
LFS_THRESHOLD = 100 << 20


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pack(release_dir: Path, eval_npz: Path, out: Path) -> dict:
    """The four files of a release side by side, checked against the manifest, with a stage.json of sizes
    and sha256s. Raises on a weights.pt that does not match the manifest, or a preview (never for results)."""
    manifest = json.loads((release_dir / "manifest.json").read_text())
    config = json.loads((release_dir / "config.json").read_text())
    if manifest.get("not_for_results"):
        raise ValueError(f"{release_dir} is a preview release ({manifest.get('name')}); only a named release ships")
    levels = [int(x) for x in config["levels"]]
    if levels != [int(x) for x in manifest["contract"]["levels"]]:
        raise ValueError("config.json levels differ from the manifest's contract")
    w = release_dir / manifest["weights"]["file"]
    digest = sha256_of(w)
    if digest != manifest["weights"]["sha256"]:
        raise ValueError(f"{w} sha256 {digest} differs from the manifest's {manifest['weights']['sha256']}")
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for src, name in ((w, BIG), (release_dir / "config.json", "config.json"),
                      (release_dir / "manifest.json", "manifest.json"), (eval_npz, "eval_v2.npz")):
        dst = out / name
        shutil.copyfile(src, dst)
        files[f"{PREFIX}/{name}"] = {"bytes": dst.stat().st_size, "sha256": sha256_of(dst)}
    stage = {"repo": REPO, "name": manifest["name"], "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
             "files": files, "manifest": manifest, "levels": levels}
    (out / "stage.json").write_text(json.dumps(stage, indent=1))
    return stage


def _front_matter_and_body(text: str) -> tuple[str, str]:
    lines = text.splitlines()
    if lines and lines[0].strip() == "---":
        end = next(i for i in range(1, len(lines)) if lines[i].strip() == "---")
        return "\n".join(lines[:end + 1]), "\n".join(lines[end + 1:]).lstrip("\n")
    return "", text


def render_card(stage: dict, config: dict, old_readme: str, provenance: dict) -> str:
    """The new card: the old front matter kept, the new release section on top, the old body whole as history.
    Every hash and size comes from stage['files']; the numbers from the manifest."""
    fm, old_body = _front_matter_and_body(old_readme)
    fm = fm or "---\nlicense: other\nlibrary_name: custom\ntags:\n- code-editing\n- research\n- next-concept-modeling\n---"
    m = stage["manifest"]
    c = m["contract"]
    ex = m["exam_at_or_before_step"]
    acc, exact = ex["token_acc"], ex["window_exact_percent"]
    units = sum(stage["levels"])
    rows = "\n".join(f"| {f.split('/')[-1]} | {v['bytes']:,} | `{v['sha256'][:16]}` |" for f, v in stage["files"].items())
    metrics = "\n".join(f"| {l} | {acc[l]:.2f} | {exact[l]:.2f} | {round(exact[l] * 256 / 100)} of 256 |" for l in LANGS)
    name, src = m["name"], m["source"]
    return f"""{fm}

Two lines live in this repository.

1. **Codebook v2**, the current line: the dictionary of a code page. Release **{name}**, described first, below.
2. **The rung-1 edit head with codec v1**, the first line: kept unchanged further down, as history.

---

## Codebook v2 (the current line), release {name}

### What it is, in plain words

A codebook for source code. An **encoder** turns one page of 1,024 tokens (the Qwen2.5-Coder tokenizer) into
{units:,} discrete codes in {len(stage['levels'])} levels, coarse to fine: 1 code at level 1 up to 1,024 at each of the
last 16 levels, each a choice among {c['codes']:,}. A **readout** turns the codes back into the exact tokens.
It is a dictionary, not a chatbot and not the base model: it reconstructs a page it is given, it does not write
new code by itself. The writer that authors codes level by level on a frozen body is a later release.

### Architecture, exactly

| part | value |
|---|---|
| page | {c['ctx']} tokens, tokenizer `{c['tokenizer']}`, vocabulary {c['vocab']:,} |
| levels | {len(stage['levels'])}: {stage['levels']} |
| codes a level | {c['codes']:,}, embedding width {c['E']} |
| encoder | width {c['E']}, {c['heads']} heads; {c['K']} residual quantisers on the geometric ladder, plus 16 full-page levels |
| readout | {c['dec']} layers of width {c['E']}, output layer {c['E']} x {c['vocab']:,} |
| parameters | {m['weights']['float_values']:,} float values in {m['weights']['tensors']} tensors, 32-bit floats |
| languages | Python, C, Rust (The Stack, deduplicated); by tokens {round(100 * c['mixture']['python'])} / {round(100 * c['mixture']['c'])} / {round(100 * c['mixture']['rust'])} |

### Setup, for humans AND AI agents (follow literally)

```bash
git clone https://github.com/hr1juldey/Chintak && cd Chintak && git checkout {m['git_commit']} && uv sync
mkdir -p runs/exports/codebook/{name}
uv run hf download {REPO} {PREFIX}/weights.pt {PREFIX}/config.json {PREFIX}/manifest.json {PREFIX}/eval_v2.npz --local-dir runs/exports/codebook/{name}_dl
mv runs/exports/codebook/{name}_dl/{PREFIX}/* runs/exports/codebook/{name}/ && rmdir runs/exports/codebook/{name}_dl/{PREFIX}
sha256sum runs/exports/codebook/{name}/weights.pt   # must equal the manifest's
```

### Minimal inference recipe (real code)

```python
from scripts.writer_exp import release as R, targets as TG
import numpy as np, torch
rel = R.load_release("runs/exports/codebook/{name}", verify_sha=True)      # builds from config, loads strict, hashes
pages = np.load("runs/exports/codebook/{name}/eval_v2.npz")                 # keys python, c, rust: 256 pages of 1,024 token ids
x = torch.as_tensor(pages["python"][:8], dtype=torch.long)
idx, _ = TG.teacher_codes(rel.model, x)                                       # the dictionary's own codes
z = TG.codes_to_z_q(rel.model.vq, TG.split_codes(idx, rel.levels), rel.levels)
toks = TG.readout_tokens(rel.model, z)                                        # back to tokens
print((toks == x).float().mean())                                             # about {acc['python'] / 100:.4f} on these pages
```

### Verification gates an agent must run before claiming it works

1. sha256 of weights.pt equals manifest.json `weights.sha256` (pack refuses otherwise; re-check after download).
2. The codes rebuild the dictionary's own decisions: `TG.check_path(rel.model, x)` is a max over 6 million
   coordinates of the rebuilt quantised sum against the encoder's; for this release it reads up to about 2 with a
   mean below 1e-4 (a few coordinates differ), and the readout of both paths gives the SAME tokens on 100 percent
   of positions. Gate on the tokens, not on the maximum: `TG.readout_tokens(rel.model, z_codes)` must equal
   `TG.readout_tokens(rel.model, model.vq(model._encode_pre_quant(x))[0])` on 99.9 percent or more of positions.
3. Reproduce the card: on all 256 held-out pages a language, tokens right within 0.1 points of the table below.
4. Falsifier: shuffle each level's codes (`idx[..., torch.randperm(L)]`); tokens right must collapse toward 0.
   A codebook that reconstructs shuffled codes is not reading the codes.

### Measured metrics, with their semantics

Held-out set eval_v2.npz, 256 pages a language, frozen since 5 December, never trained on. Exam of {ex['time']} at step {ex['step']:,}.

| language | tokens right (percent of positions) | pages with no wrong token (percent) | pages |
|---|---|---|---|
{metrics}

Tokens right is a per-position accuracy. Pages with no wrong token is a p^N perfection index over 1,024
positions: it is NOT an accuracy, and at 99.3 percent a position it is expected to be small. With a repair
loop that fixes 9 of 10 wrong tokens and touches nothing else, the pages whole rise to about
{', '.join(f"{round(100 * 2.718281828 ** (-0.1 * (100 - acc[l]) * 10.24))}" for l in LANGS)} in 100 (Python, C, Rust).

### Training provenance

{provenance.get('text', '')}

Source: checkpoint step {src['slot_file_step']:,}, update {src['update']:,}, {src['tokens'] / 1e9:.3f}B tokens seen; commit {m['git_commit']};
config hash {m['config_hash']}. Training data: The Stack (deduplicated, bigquery/public-data: the-stack-dedup, v1.1 split),
Python, C and Rust files, per-file licences apply; no synthetic data. The body model is replaceable from its own
Hub page and is not re-hosted here; the codebook is the work.

### Files (release {name})

| file | bytes | sha256, first 16 |
|---|---|---|
{rows}

---

## History: the card before release {name} (kept whole)

{old_body}
"""


def upload(stage_dir: Path, repo: str = REPO) -> int:
    """Small files first (they prove the path and the access), then weights.pt. A sentinel line a file."""
    from huggingface_hub import HfApi
    api = HfApi()
    print(f"authenticated as {api.whoami()['name']}", flush=True)
    api.create_repo(repo_id=repo, exist_ok=True)
    failed = 0
    order = [(n, f"{PREFIX}/{n}") for n in (*SMALL, BIG)]
    if (stage_dir / "README.md").exists():                      # the card goes LAST: two writes to one path race
        order.append(("README.md", "README.md"))
    for name, path_in_repo in order:
        local = stage_dir / name
        try:
            api.upload_file(path_or_fileobj=str(local), path_in_repo=path_in_repo, repo_id=repo,
                            commit_message=f"{PREFIX}: release {json.loads((stage_dir / 'stage.json').read_text())['name']}, {name}")
            print(f"ALL UPLOADED {path_in_repo}", flush=True)
        except Exception as e:                                 # noqa: BLE001 - the sentinel must carry the reason
            failed += 1
            print(f"FAILED {path_in_repo}: {type(e).__name__}: {str(e)[:200]}", flush=True)
    return 1 if failed else 0


def verify(stage_dir: Path, api=None, repo: str = REPO) -> int:
    """Read-back by API: every file's size, and for LFS files the Hub's own sha256 against the local one.
    Small text files travel as plain git: they are fetched back and hashed. Returns the number of mismatches."""
    if api is None:
        from huggingface_hub import HfApi, hf_hub_download
        api = HfApi()

        def fetch(name: str) -> str:
            return hf_hub_download(repo, f"{PREFIX}/{name}")
    else:
        fetch = api.fetch
    info = api.repo_info(repo, files_metadata=True)
    sib = {s.rfilename: s for s in (info.siblings or [])}
    stage = json.loads((stage_dir / "stage.json").read_text())
    bad = 0
    for path_in_repo, want in stage["files"].items():
        s = sib.get(path_in_repo)
        local = stage_dir / path_in_repo.split("/")[-1]
        if s is None:
            print(f"MISSING {path_in_repo}")
            bad += 1
            continue
        if s.size != want["bytes"]:
            print(f"SIZE MISMATCH {path_in_repo}: hub {s.size}, local {want['bytes']}")
            bad += 1
            continue
        if s.lfs is not None:
            got = s.lfs.sha256
        else:
            got = sha256_of(Path(fetch(path_in_repo.split("/")[-1])))
        if got != want["sha256"]:
            print(f"SHA MISMATCH {path_in_repo}: hub {got[:16]}, local {want['sha256'][:16]}")
            bad += 1
        else:
            print(f"OK {path_in_repo} {s.size:,} bytes {got[:16]}")
    return bad + check_card(stage_dir, sib)


def check_card(stage_dir: Path, sib: dict) -> int:
    """The card is in the stage directory only when it is part of the release; then the Hub's README.md must
    have exactly its size (a card not yet replaced, or overwritten by a stale upload, is one mismatch)."""
    local = stage_dir / "README.md"
    if not local.exists():
        return 0
    s = sib.get("README.md")
    want_bytes = local.stat().st_size
    if s is not None and s.size == want_bytes:
        print(f"OK README.md {s.size:,} bytes (the card, on top)")
        return 0
    print(f"README MISSING OR STALE: hub {getattr(s, 'size', None)}, local {want_bytes}")
    return 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("pack", "card", "upload", "verify"))
    p.add_argument("stage_dir")
    p.add_argument("--eval", default=str(ROOT / "data" / "stack_v2" / "eval_v2.npz"))
    p.add_argument("--out", default=None)
    p.add_argument("--old", default=None, help="card: the README.md fetched from the Hub")
    p.add_argument("--provenance", default=None, help="card: a JSON file with a 'text' field")
    p.add_argument("--repo", default=REPO)
    a = p.parse_args(argv)
    d = Path(a.stage_dir)
    if a.cmd == "pack":
        st = pack(d, Path(a.eval), Path(a.out or d.parent / "hf"))
        print(json.dumps(st["files"], indent=1))
        return 0
    if a.cmd == "card":
        st = json.loads((d / "stage.json").read_text())
        prov = json.loads(Path(a.provenance).read_text()) if a.provenance else {}
        old = Path(a.old).read_text() if a.old else ""
        (d / "README.md").write_text(render_card(st, json.loads((d / "config.json").read_text()), old, prov))
        print(f"card written: {d / 'README.md'} ({len((d / 'README.md').read_text().splitlines())} lines)")
        return 0
    if a.cmd == "upload":
        return upload(d, a.repo)
    return verify(d, repo=a.repo)


if __name__ == "__main__":
    sys.exit(main())
