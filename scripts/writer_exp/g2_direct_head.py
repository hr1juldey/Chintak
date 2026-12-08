"""Stage 5, the ceiling of a DIRECT head, level by level (8 December 2026).

The writer (body_writer.py) puts the frozen body between the level input and the code logits. The night's run
learned nothing that transferred. This measures what is learnable at all, without the body: for every level k,
a small multilayer perceptron reads the writer's own input at a unit (the sum of the coarser levels' quantised
outputs, targets.level_inputs_from_codes) and predicts the dictionary's code there. Teacher forced, every unit
of the page, no context. Training pages come from the training pool, test pages from the held-out set.

    high test accuracy at a level: the code is a function of the coarser levels, so a direct head writes it
    low at every level: the codes are not learnable from their input, and no writer of this form will write

    HF_HUB_OFFLINE=1 uv run python scripts/writer_exp/g2_direct_head.py --release runs/exports/codebook/v2.0 \
        --train-pages 200 --test-pages 96 --out runs/prep/g2_direct_head.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.writer_exp import data as DT       # noqa: E402
from scripts.writer_exp import release as R     # noqa: E402
from scripts.writer_exp import targets as TG    # noqa: E402
from scripts.writer_exp import train_body as TB  # noqa: E402


class Head(nn.Module):
    def __init__(self, d_in: int, n_codes: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, n_codes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@torch.no_grad()
def extend(rel, X: list, Y: list, pages: np.ndarray) -> None:
    """Appends every unit of these pages to the per-level input and code stores (fp16 and int64, on the CPU)."""
    dev = next(rel.model.parameters()).device
    x = torch.as_tensor(np.asarray(pages, dtype=np.int64), device=dev)
    idx, _ = TG.teacher_codes(rel.model, x)
    teacher = TG.split_codes(idx, rel.levels)
    inputs = TG.level_inputs_from_codes(rel.model.vq, teacher, rel.levels)
    for k in range(len(rel.levels)):
        X[k].append(inputs[k].reshape(-1, inputs[k].shape[-1]).half().cpu())
        Y[k].append(teacher[k].reshape(-1).cpu())


@torch.no_grad()
def collect(rel, pages: np.ndarray, batch: int) -> tuple[list, list]:
    X, Y = [[] for _ in rel.levels], [[] for _ in rel.levels]
    for i in range(0, len(pages), batch):
        extend(rel, X, Y, pages[i:i + batch])
    return [torch.cat(x) for x in X], [torch.cat(y) for y in Y]


def train_one_epoch(head: Head, opt, X: torch.Tensor, Y: torch.Tensor, batch: int, device) -> None:
    perm = torch.randperm(len(X))
    for s in range(0, len(X), batch):
        j = perm[s:s + batch]
        loss = nn.functional.cross_entropy(head(X[j].to(device).float()), Y[j].to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()


@torch.no_grad()
def accuracy(head: Head, X: torch.Tensor, Y: torch.Tensor, device, batch: int = 16384) -> float:
    hit = 0
    for s in range(0, len(X), batch):
        hit += int((head(X[s:s + batch].to(device).float()).argmax(-1).cpu() == Y[s:s + batch]).sum())
    return 100.0 * hit / max(1, len(X))


def fit_head(X: torch.Tensor, Y: torch.Tensor, Xt: torch.Tensor, Yt: torch.Tensor, n_codes: int, hidden: int,
             lr: float, batch: int, epochs: int, device, seed: int = 0) -> tuple[Head, float, float]:
    """One multilayer perceptron on (X, Y); returns it with its accuracy on the training and the test units."""
    torch.manual_seed(seed)
    head = Head(X.shape[1], n_codes, hidden).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr)
    for _ in range(epochs):
        train_one_epoch(head, opt, X, Y, batch, device)
    head.eval()
    return head, accuracy(head, X, Y, device), accuracy(head, Xt, Yt, device)


def run(rel, train_pages: np.ndarray, test_pages: np.ndarray, args) -> dict:
    device = next(rel.model.parameters()).device
    t0 = time.time()
    X, Y = collect(rel, train_pages, args.collect_batch)
    Xt, Yt = collect(rel, test_pages, args.collect_batch)
    n_codes = rel.model.vq.embeddings[0].num_embeddings
    out = {"train_pages": int(len(train_pages)), "test_pages": int(len(test_pages)), "hidden": args.hidden,
           "collect_seconds": round(time.time() - t0, 1), "levels": []}
    for k, L in enumerate(rel.levels):
        epochs = int(np.clip(np.ceil(args.min_steps * args.batch / max(1, len(X[k]))), 1, 400))
        head, tr, te = fit_head(X[k], Y[k], Xt[k], Yt[k], n_codes, args.hidden, args.lr, args.batch, epochs, device)
        prior = 100.0 * float(torch.bincount(Y[k], minlength=n_codes).max()) / max(1, len(Y[k]))
        row = {"level": k, "L": L, "train_units": int(len(X[k])), "test_units": int(len(Xt[k])), "epochs": epochs,
               "prior": round(prior, 2), "train_acc": round(tr, 2), "test_acc": round(te, 2)}
        out["levels"].append(row)
        print(f"level {k:2d} L={L:5d}: units {len(X[k]):8d} train {tr:6.2f} test {te:6.2f} prior {prior:6.2f} ({epochs} epochs)", flush=True)
    out["seconds"] = round(time.time() - t0, 1)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--release", required=True)
    p.add_argument("--data", default=str(ROOT / "data" / "stack_v2"))
    p.add_argument("--train-pages", type=int, default=200)
    p.add_argument("--test-pages", type=int, default=96, help="held-out pages, a third a language, drawn at random")
    p.add_argument("--hidden", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--min-steps", type=int, default=150, help="a level trains for at least this many steps")
    p.add_argument("--collect-batch", type=int, default=16)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    rel = R.load_release(a.release, verify_sha=True, device=torch.device(a.device))
    args = TB.parse_args(["--release", a.release, "--out", "/tmp/x", "--device", a.device, "--data", a.data,
                          "--train-pages", str(a.train_pages)])
    pool, _, tr_idx = TB.load_pool(args, rel)
    by_lang = DT.load_eval_pages(a.data)
    rng = np.random.RandomState(0)
    a_third = a.test_pages // len(by_lang)
    test_pages = np.concatenate([arr[rng.choice(len(arr), a_third, replace=False)] for arr in by_lang.values()])
    out = run(rel, pool[tr_idx], np.asarray(test_pages, dtype=np.int64), a)
    out.update({"release": rel.name, "sha256": rel.sha256})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"wrote {a.out} in {out['seconds']} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
