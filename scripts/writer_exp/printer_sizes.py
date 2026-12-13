"""THE SCALE QUESTION (the owner, 13 Dec: FLUNG writes blocks of 128 tokens, our page is 1,024: is a small
model asked for too much at once?). The judge's own exam, hole by hole size, on a SAVED checkpoint, on the
processor: no training, no card, the live run untouched. It writes only inside the folder it is given.

    CUDA_VISIBLE_DEVICES="" uv run python scripts/writer_exp/printer_sizes.py --checkpoint <a COPY> --out <a folder>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.writer_exp import data as DT
from scripts.writer_exp import printer as PR
from scripts.writer_exp import printer_train as PT

LADDER = (2, 18, 21, 24, 27, 32)       # one code a hole, the last coarse level, the cliff, the fine sketch


def centered(page_len: int, size: int) -> DT.Span:
    """A hole of `size` tokens in the middle of the page: the judge's own rule, at another size."""
    if not 1 <= int(size) <= int(page_len):
        raise ValueError(f"a hole of {size} tokens in a page of {page_len}")
    a = (int(page_len) - int(size)) // 2
    return DT.Span(a, a + int(size))


def sweep(S, model, read: PT.Readings, holes) -> list[dict]:
    """The exam at each hole size in turn: one row of the trainer's own exam, the size beside it.
    The judge's own hole is put back when the sweep ends, however it ends."""
    out, own = [], PT.JUDGE_HOLE
    try:
        for size in holes:
            PT.JUDGE_HOLE = centered(PT.FRAME, int(size))
            out.append(dict(S.exam(model, read), hole=int(size)))
    finally:
        PT.JUDGE_HOLE = own
    return out


def said(v) -> str:
    return "none" if v is None else f"{v:g}"


def table(rows: list[dict]) -> list[str]:
    """One line a hole size: the needle, the hole's tokens, six levels of the ladder."""
    return [f"hole {r['hole']}: needle {said(r.get('sketch_codes_right_percent'))} of 100, tokens "
            f"{said(r.get('hole_tokens_right_percent'))}; "
            + ", ".join(f"level {k} {said(r.get(f'level_{k}_codes_right_percent'))}" for k in LADDER) for r in rows]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="a COPY of a checkpoint of the printer trainer (the live one is rewritten every hour)")
    p.add_argument("--out", required=True)
    p.add_argument("--holes", default="64,128,256,512", help="hole sizes in tokens, comma separated")
    p.add_argument("--threads", type=int, default=8, help="processor threads: the live run needs the rest")
    p.add_argument("--exam-batch", type=int, default=24)
    p.add_argument("--release", default=str(ROOT / "runs" / "exports" / "codebook" / "v2.0"))
    p.add_argument("--data", default=str(ROOT / "data" / "stack_v2"))
    p.add_argument("--cache", default=str(ROOT / "runs" / "predictor" / "cache"))
    p.add_argument("--pool", default=str(ROOT / "runs" / "predictor" / "cache" / "pages_6240.npz"))
    a = p.parse_args(argv)
    torch.set_num_threads(int(a.threads))
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    m = ck["args"]
    base = vars(PT.build_parser().parse_args(["--out", a.out]))
    S = PT.Run(argparse.Namespace(**{**base, "device": "cpu", "exam_batch": int(a.exam_batch), "release": a.release,
                                     "data": a.data, "cache": a.cache, "pool": a.pool}))
    model = PR.Printer(S.levels, S.n_codes, [e.weight for e in S.vq.embeddings], width=int(m["width"]),
                       layers=int(m["layers"]), heads=int(m["heads"]), ffn=m["ffn"], dropout=float(m["dropout"]),
                       log_bias=S.bias)
    model.load_state_dict(ck["model"])
    model.eval()
    sizes = [int(x) for x in a.holes.split(",") if x.strip()]
    print(f"the checkpoint of step {int(ck['step'])}, taught by config {str(ck.get('gym_config_hash'))[:12]}; "
          f"{len(S.judge_pages)} judge pages, {torch.get_num_threads()} threads. The card counts in half precision "
          f"and the processor in single: a few tenths apart is expected", flush=True)
    t0, rows = time.time(), []
    for size in sizes:
        rows += sweep(S, model, S.readings(), [size])
        print(table(rows)[-1] + f" ({round(time.time() - t0)} s since the first hole)", flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "sizes.json").write_text(json.dumps({"step": int(ck["step"]), "rows": rows}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
