"""codec_v1 (the frozen Stack-trained codebook) on the teacher's ACTIONS: text -> codes -> text, identical rate per
action level. Decides whether the codebook can carry each level of the nib's output (2026-12-04). CPU, ~5 min for
200 per class.   Usage: uv run python scripts/codec_on_actions.py [N=200]  -> runs/nib_night/receipts/codec_on_actions.json
"""
import json
import random
import sys
from pathlib import Path

import torch

ROOT = Path("~/Documents/code/Chintak").expanduser()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "reference" / "ncm"))
from models.vqvae import VQVAE  # noqa: E402,F401
from scripts.codec_probe import build_model  # noqa: E402
from scripts.codec_retention import codec_roundtrip  # noqa: E402
from transformers import GPT2TokenizerFast  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
torch.set_grad_enabled(False)
model = build_model("60m", 3)
model.load_state_dict(torch.load(ROOT / "models/codec_v1.pt", map_location="cpu"))
model.eval()
tok = GPT2TokenizerFast.from_pretrained("gpt2")

classes = {"bash command": [], "edit path": [], "edit oldText": [], "edit newText": []}
for l in open(ROOT / "runs/nib_night/turns.jsonl"):
    if not l.strip():
        continue
    t = json.loads(l)
    c = t.get("call") or {}
    a = c.get("arguments") or {}
    if c.get("name") == "bash" and a.get("command"):
        classes["bash command"].append(a["command"])
    elif c.get("name") == "edit":
        eds = a.get("edits") or []
        if a.get("path"):
            classes["edit path"].append(a["path"])
        for e in eds:
            if e.get("oldText"):
                classes["edit oldText"].append(e["oldText"])
            if e.get("newText"):
                classes["edit newText"].append(e["newText"])
random.seed(0)


def norm(s):
    return " ".join(s.split())


print(f"codec_v1 on teacher actions, {N} per class (evenly spaced), CPU")
print("class | n_total | mean chars | tokenizer identity | TEXT IDENTICAL | identical modulo whitespace | token-exact | window-exact")
out = {}
for name, items in classes.items():
    items = sorted(items)
    step = max(1, len(items) // N)
    sample = items[::step][:N]
    ident = tokid = wsident = 0
    te = we = 0.0
    for s in sample:
        if tok.decode(tok.encode(s)) == s:
            tokid += 1
        dec, st = codec_roundtrip(model, tok, s, False, device="cpu")
        ident += dec == s
        wsident += norm(dec) == norm(s)
        te += st["token_exact"]
        we += st["window_exact"]
    n = len(sample)
    out[name] = {"n_total": len(items), "n": n, "mean_chars": sum(map(len, sample)) / n, "tok_identity": tokid / n,
                 "identical": ident / n, "identical_ws": wsident / n, "token_exact": te / n, "window_exact": we / n}
    print(f"{name} | {len(items)} | {out[name]['mean_chars']:.0f} | {tokid / n:.3f} | {ident / n:.3f} | {wsident / n:.3f} | {te / n:.4f} | {we / n:.3f}")
Path(ROOT / "runs/nib_night/receipts/codec_on_actions.json").write_text(json.dumps(out, indent=1))
