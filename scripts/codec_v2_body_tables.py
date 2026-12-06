"""The codebook's token table borrowed from the body through one key (owner's choice C, 6 December 2026).

Measured on the live codebook at step 156,448: its input token table starts as random noise (a fresh row is 19.58
long, which is only the default initialisation) and after 1.28 billion tokens the rows of rare names have barely
moved (16.6 to 20.1). So a repository's own names sit among unrelated tokens (next to "logg": a Chinese character
and "California") and come out wrong every time they occur ("logg" 0 of 408 right; "mlx" in C 0 of 1,497). The
body's table (Qwen2.5-Coder-1.5B, 151,936 x 1,536, trained on far more text) has them in order ("logg" next to
"=log", "-log", "logfile").

This module makes the codebook's input table the body's table times a key:  row(token) = body_row(token) @ W.
The body's rows are frozen and never saved in a checkpoint; the key W (body width x codebook width) is an ordinary
trainable matrix, started orthogonal (a turn, not a stretch) and scaled to the control's starting row length. The
output table stays a free layer as before; it only starts from the same rows through a second key.

Nothing here is used unless the trainer is started with --body-tables.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

BODY = "Qwen/Qwen2.5-Coder-1.5B"


def find_body_file(source: str) -> Path:
    """A path, or "default": the body's file in the local Hugging Face cache."""
    p = Path(source)
    if source != "default":
        if not p.is_file():
            raise SystemExit(f"body tables: no file at {p}")
        return p
    cache = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
    found = sorted((cache / f"models--{BODY.replace('/', '--')}" / "snapshots").glob("*/model.safetensors"))
    if not found:
        raise SystemExit(f"body tables: the body's file is not in the Hugging Face cache; download {BODY} once, or pass its file")
    return found[-1]


def load_body(path: Path) -> torch.Tensor:
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as f:
        key = next(k for k in f.keys() if "embed_tokens" in k)
        return f.get_tensor(key).float()


def _key(width_body: int, width: int, generator: torch.Generator) -> torch.Tensor:
    """width orthonormal columns in the body's space."""
    q, _ = torch.linalg.qr(torch.randn(width_body, width, generator=generator))
    return q


def _scaled(rows: torch.Tensor, mean_norm) -> torch.Tensor:
    return rows * (mean_norm / rows.norm(dim=1).mean())


class BodyEmbedding(nn.Module):
    """In place of nn.Embedding(vocab, width). row(token) = body_row(token) @ W. The body's rows are a frozen
    buffer that is never saved; W is the only parameter."""

    def __init__(self, body: torch.Tensor, width: int, seed: int):
        super().__init__()
        norm = body.norm(dim=1)
        rows = body * torch.clamp(3 * norm.mean() / norm, max=1)[:, None]      # no row longer than three times the mean
        key = _key(body.shape[1], width, torch.Generator().manual_seed(seed))
        scale = math.sqrt(width) / (rows @ key).norm(dim=1).mean()            # the control starts at this mean row length
        self.register_buffer("Q", rows, persistent=False)
        self.W = nn.Parameter(key * scale)
        self.num_embeddings, self.embedding_dim = body.shape[0], width

    def body_rows(self) -> torch.Tensor:
        return self.Q

    def table(self) -> torch.Tensor:
        return self.Q @ self.W

    @property
    def weight(self) -> torch.Tensor:
        return self.table()

    def forward(self, idx):
        return F.embedding(idx, self.table())


def fit_body_tables(model, source: str, seed: int) -> dict:
    """Replace the input token table by the body's rows times a key; start the output table from the same rows."""
    path = find_body_file(source)
    body = load_body(path)
    old = model.encoder.wte
    if body.shape[0] != old.num_embeddings:
        raise SystemExit(f"body tables: the body has {body.shape[0]} rows, the codebook has {old.num_embeddings}")
    width = old.embedding_dim
    out = model.decoder.output_layer
    target = out.weight.norm(dim=1).mean().detach()                          # the control's starting size, kept
    model.encoder.wte = BodyEmbedding(body, width, seed)
    with torch.no_grad():
        out.weight.copy_(_scaled(model.encoder.wte.body_rows() @ _key(body.shape[1], width, torch.Generator().manual_seed(seed + 1)), target))
    info = {"file": path.name, "rows": body.shape[0], "body_width": body.shape[1], "key": [body.shape[1], width],
            "input_mean_row_norm": round(model.encoder.wte.weight.norm(dim=1).mean().item(), 4),
            "output_start_mean_row_norm": round(target.item(), 4)}
    print(f"body tables: {info}", flush=True)
    return info
