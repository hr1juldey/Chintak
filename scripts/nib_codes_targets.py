"""Build the codebook targets for every turn: runs/nib_night/code_targets.pt (+ receipt).

For each turn in turns.jsonl (same rows the nib trains on: exam episodes excluded, cached state present) the
action becomes a symbol sequence (src/nib_codes.py): tool + path as trunk tokens, old/new text as codec_v1
codes. All texts are encoded through the codec in BATCHES (CPU, about a minute). Receipt: turns, length stats,
clipped texts, and the codec's own round trip on a sample of the targets.
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.nib_action import END_ID  # noqa: E402
from src.nib_codes import CODEBOOK, END_C, N_PER_WIN, Codec, codes_to_symbols, normalize, windows  # noqa: E402
from src.nib_levels import action_to_levels  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

CTX = 48


def trunk_dir() -> str:
    base = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-1.5B/snapshots"
    return str(next(p for p in base.iterdir() if p.is_dir()))


def main() -> int:
    torch.set_num_threads(8)
    R = ROOT / "runs" / "nib_night"
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(trunk_dir())
    codec = Codec("cpu")
    exam = {(json.loads(l)["repo"], json.loads(l)["pr"]) for l in open(R / "exam_episodes.jsonl") if l.strip()}
    rows = []
    for l in open(R / "turns.jsonl"):
        if not l.strip():
            continue
        t = json.loads(l)
        if (t["repo"], t["pr"]) in exam or not (R / "states" / f"{t['turn_id']}.pt").exists() or not t.get("call"):
            continue
        lv = action_to_levels(t["call"])
        rows.append((t["turn_id"], lv))
    texts = sorted({s for _, lv in rows for s in (lv["old"], lv["new"]) if s})
    tix = {s: i for i, s in enumerate(texts)}
    # ---- every text -> GPT-2 tokens -> 48-token windows; one flat window list, encoded in batches
    spans, flat = [], []
    for s in texts:
        ws, tail = windows(codec.tok.encode(normalize(s)))
        spans.append((len(flat), len(ws), tail))
        flat += ws
    codes_flat = torch.zeros((len(flat), N_PER_WIN), dtype=torch.long)
    B = 1024
    with torch.no_grad():
        for s in range(0, len(flat), B):
            codes_flat[s:s + B] = codec.model.encode(torch.tensor(flat[s:s + B], dtype=torch.long)).cpu().to(torch.long)
    codes = {i: (codes_flat[a:a + n], tail) for i, (a, n, tail) in enumerate(spans)}
    print(f"encoded {len(texts)} texts / {len(flat)} windows in {time.time() - t0:.0f}s", flush=True)

    def reassemble(i: int) -> str:                           # the decoder side, shared with serving (batched here)
        a, n, tail = spans[i]
        pred = torch.argmax(codec.model.decode(codes_flat[a:a + n]), dim=-1).tolist()
        ids = []
        for j, row in enumerate(pred):
            if j < n - 1:
                ids += row
            elif n == 1:
                ids += row[:tail]
            elif tail < CTX:
                ids += row[-tail:]
            else:
                ids += row
        return normalize(codec.tok.decode(ids))

    out, lens, clipped = {}, [], 0
    old_ix = {tix[lv["old"]] for _, lv in rows if lv["old"]}
    ttok = AutoTokenizer.from_pretrained(trunk_dir())
    for tid, lv in rows:
        seq, lvls = [], []
        for k, s in ((1, lv["tool"]), (2, lv["path"])):       # tool + path: trunk tokens, closed by END_ID
            ids = ttok.encode(s, add_special_tokens=False) if s else []
            seq += ids + [END_ID]
            lvls += [k] * (len(ids) + 1)
        for k, s in ((3, lv["old"]), (4, lv["new"])):
            if s:
                c, tail = codes[tix[s]]
                sym = codes_to_symbols(c, tail)
                clipped += int(c.shape[0] == 16 and tail == CTX and len(codec.tok.encode(normalize(s))) > 16 * CTX)
            else:
                sym = [END_C]                                   # empty text level: just the code-space END
            seq += sym
            lvls += [k] * len(sym)
        out[tid] = {"sym": torch.tensor(seq, dtype=torch.long), "lvl": torch.tensor(lvls, dtype=torch.long), "tool": lv["tool"]}
        lens.append(len(seq))
    random.seed(0)
    sample = random.sample(range(len(texts)), min(600, len(texts)))
    rt = {"old": [0, 0], "new": [0, 0]}
    with torch.no_grad():
        for i in sample:
            which = "old" if i in old_ix else "new"
            rt[which][1] += 1
            rt[which][0] += int(reassemble(i) == normalize(texts[i]))
    lens.sort()
    torch.save(out, R / "code_targets.pt")
    rec = {"status": "done", "turns": len(rows), "texts": len(texts), "windows": len(flat),
           "symbols_mean": round(sum(lens) / len(lens), 1), "symbols_median": lens[len(lens) // 2],
           "symbols_p90": lens[int(len(lens) * .9)], "symbols_max": lens[-1], "texts_clipped_at_16_windows": clipped,
           "codec_roundtrip_identical": {k: round(v[0] / max(1, v[1]), 4) for k, v in rt.items()},
           "codec_roundtrip_n": {k: v[1] for k, v in rt.items()}, "secs": round(time.time() - t0, 1)}
    (R / "receipts" / "code_targets.json").write_text(json.dumps(rec, indent=1))
    print(f"CODE_TARGETS_DONE {json.dumps(rec)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
