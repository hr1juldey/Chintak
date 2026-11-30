"""Nib v0 — the concept-space editor (SFT arm).

~64M transformer (within the freeze-table's ~60M class):
d=640, 12 layers, 8 heads, ffn 2560, tied code embedding (4096 x 640) for
input AND output head, per-position bias (2416 x 640), task conditioning =
16 pooled Qwen trunk latents projected 1536 -> 640.

Sequence layout: [task 16][ctx codes 1600][tgt codes 800] = 2416.
Attention law (tested): task+ctx fully visible to every position; the tgt
block is causal — predicting target i must not see target j > i
(keep-mask doctrine: LLaDA masks only response tokens; Blended Latent
Diffusion confines edits to the mask).

Decode at inference: greedy autoregressive over the tgt block (full
re-forward per step — correct, not yet fast; KV-cache at bench time).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

N_CODES = 4096
CTX_LEN = 1600
TGT_LEN = 800
TASK_LATENTS = 16
TASK_DIM = 1536
S = TASK_LATENTS + CTX_LEN + TGT_LEN


def shift_right(tgt: torch.Tensor, pad_code: int = 0) -> torch.Tensor:
    """F17 law: AR input at position j = code j-1 (position 0 = pad).
    Feeding the unshifted target trains a copier (found 2026-11-29)."""
    pad = torch.full_like(tgt[..., :1], pad_code)
    return torch.cat([pad, tgt[..., :-1]], dim=-1)


def block_causal_mask() -> torch.Tensor:
    """(S, S) float mask: 0 = attend, -inf = blocked.
    Rows: [task 16][ctx 1600][tgt 800]. Every position sees task+ctx;
    tgt row i sees tgt cols <= i (its own block, causally)."""
    m = torch.full((S, S), float("-inf"))
    m[:, : TASK_LATENTS + CTX_LEN] = 0.0
    t0 = TASK_LATENTS + CTX_LEN
    for i in range(TGT_LEN):
        m[t0 + i, t0: t0 + i + 1] = 0.0
    return m


class Nib(nn.Module):
    def __init__(self, d=640, n_layers=12, n_heads=8, ffn=2560):
        super().__init__()
        self.code_emb = nn.Embedding(N_CODES, d)
        self.pos = nn.Embedding(S, d)
        self.task_in = nn.Embedding(TASK_LATENTS, d)
        self.task_proj = nn.Linear(TASK_DIM, d)
        layer = lambda: nn.TransformerEncoderLayer(
            d, n_heads, ffn, batch_first=True, norm_first=True,
            activation="gelu")
        self.blocks = nn.ModuleList([layer() for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, N_CODES)
        self.head.weight = self.code_emb.weight          # TIED
        self.register_buffer("mask", block_causal_mask())
        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.code_emb.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)
        nn.init.normal_(self.task_in.weight, std=0.02)

    def forward(self, ctx: torch.Tensor, task: torch.Tensor,
                tgt_in: torch.Tensor | None = None) -> torch.Tensor:
        """ctx (B,1600) codes; task (B,16,1536); tgt_in (B,800) shifted codes.
        Returns logits (B,800,4096) over the target block."""
        B = ctx.shape[0]
        dev = ctx.device
        t = self.task_proj(task) + self.task_in.weight.unsqueeze(0)
        x = torch.cat([t, self.code_emb(ctx)], dim=1)     # (B,1616,640)
        if tgt_in is not None:
            x = torch.cat([x, self.code_emb(tgt_in)], dim=1)
        else:
            x = torch.cat([x, torch.zeros(
                B, TGT_LEN, x.shape[-1], device=dev)], dim=1)
        pos = torch.arange(x.shape[1], device=dev)
        x = x + self.pos.weight[pos].unsqueeze(0)
        L = x.shape[1]
        m = self.mask if L == S else self.mask[:L, :L]
        for b in self.blocks:
            x = b(x, src_mask=m)
        h = self.norm(x)
        t0 = TASK_LATENTS + CTX_LEN
        return self.head(h[:, t0:])                       # (B,800,4096)

    @torch.no_grad()
    def generate(self, ctx: torch.Tensor, task: torch.Tensor,
                 max_len: int = TGT_LEN, pad_code: int = 0) -> torch.Tensor:
        """Greedy autoregressive decode over the tgt block.

        Shift law (F17): the tgt input at position j is code j-1 (position 0
        = pad); the model's output at position j predicts code j. Feeding the
        UNshifted target as input trains pure transcription (copy), found
        2026-11-29 by nib_demo free-decode. Full re-forward per step —
        correctness first; KV-cache when the bench needs speed."""
        B = ctx.shape[0]
        dev = ctx.device
        out = torch.full((B, max_len), pad_code, dtype=torch.long, device=dev)
        for i in range(max_len):
            pad_col = torch.full((B, 1), pad_code, dtype=torch.long,
                                 device=dev)
            t_in = torch.cat([pad_col, out[:, :i]], dim=1)   # length i+1
            logits = self.forward(ctx, task, t_in)           # (B, i+1, 4096)
            out[:, i] = logits[:, i].argmax(dim=-1)
        return out

    def sample(self, ctx: torch.Tensor, task: torch.Tensor, n: int = 1,
               temperature: float = 1.0, max_len: int = TGT_LEN,
               pad_code: int = 0) -> torch.Tensor:
        """Temperature-sampled decode over the tgt block, n candidates per
        input (best-of-K machinery). temperature=0 reproduces greedy
        generate() exactly; temperature>0 diversifies — DiffuCoder's
        point: temperature diversity IS the search space for best-of-K/RL.
        Batch expands to B*n rows. Full re-forward per step, no KV-cache
        (same law as generate: correct first, fast at bench time)."""
        B = ctx.shape[0]
        dev = ctx.device
        ctx = ctx.repeat_interleave(n, dim=0)
        task = task.repeat_interleave(n, dim=0)
        out = torch.full((B * n, max_len), pad_code, dtype=torch.long, device=dev)
        for i in range(max_len):
            pad_col = torch.full((B * n, 1), pad_code, dtype=torch.long,
                                 device=dev)
            t_in = torch.cat([pad_col, out[:, :i]], dim=1)   # length i+1
            logits = self.forward(ctx, task, t_in)           # (B*n, i+1, 4096)
            step = logits[:, i].float()
            if temperature and temperature > 0:
                probs = torch.softmax(step / temperature, dim=-1)
                out[:, i] = torch.multinomial(probs, 1).squeeze(-1)
            else:
                out[:, i] = step.argmax(dim=-1)
        return out
