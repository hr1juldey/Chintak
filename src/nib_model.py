"""Nib: causal transformer over the structured action, cross-attending to frozen trunk states.

Input token embeddings are the trunk's OWN frozen embedding table projected by `in_proj`
(the same projection the trunk states go through), so the nib adds no vocabulary of its
own. Output = tied-distance head over the same frozen table (NCM's _TiedCodebookHead form):
logits = (2 h E_i^T - ||E_i||^2) / scale.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


def tied_distance_logits(h: torch.Tensor, E: torch.Tensor, scale: torch.Tensor | float) -> torch.Tensor:
    return (2 * h @ E.T - (E ** 2).sum(-1)[None]) / scale


@dataclass
class NibConfig:
    d_trunk: int = 1536
    d: int = 768
    n_layers: int = 4
    n_heads: int = 12
    ffn: int = 2048
    n_levels: int = 4
    dropout: float = 0.1
    max_action: int = 1024


class Block(nn.Module):
    def __init__(self, c: NibConfig):
        super().__init__()
        self.n1 = nn.LayerNorm(c.d)
        self.attn = nn.MultiheadAttention(c.d, c.n_heads, batch_first=True)
        self.n2 = nn.LayerNorm(c.d)
        self.cross_kv = nn.Linear(c.d_trunk, 2 * c.d)                      # re-proj. per layer
        self.cross = nn.MultiheadAttention(c.d, c.n_heads, batch_first=True)
        self.n3 = nn.LayerNorm(c.d)
        self.mlp = nn.Sequential(nn.Linear(c.d, c.ffn), nn.GELU(), nn.Linear(c.ffn, c.d))
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x, states, attn_mask, key_padding):
        h = self.n1(x)
        x = x + self.drop(self.attn(h, h, h, attn_mask=attn_mask, need_weights=False)[0])
        k, v = self.cross_kv(states).chunk(2, dim=-1)
        h = self.n2(x)
        x = x + self.drop(self.cross(h, k, v, key_padding_mask=key_padding, need_weights=False)[0])
        return x + self.drop(self.mlp(self.n3(x)))


class Nib(nn.Module):
    """ids [B,T] input action tokens (first position = END as BOS); level_ids [B,T] in 1..n_levels;
    states [B,S,d_trunk] raw last-layer trunk states; state_pad [B,S] True where padding."""

    def __init__(self, c: NibConfig, table: torch.Tensor):
        super().__init__()
        self.c = c
        self.register_buffer("table", table.float().clone())                 # frozen, shared [V, d_trunk]
        self.register_buffer("table_sq", (table.float() ** 2).sum(-1))        # ||E_i||^2 once, not per call
        self.in_proj = nn.Linear(c.d_trunk, c.d)
        self.lvl = nn.Embedding(c.n_levels + 1, c.d)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.n_layers)])
        self.ln_f = nn.LayerNorm(c.d)
        self.head_proj = nn.Linear(c.d, c.d_trunk)
        self.log_scale = nn.Parameter(torch.tensor(0.0))
        nn.init.normal_(self.lvl.weight, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def encode(self, ids: torch.Tensor, level_ids: torch.Tensor, states: torch.Tensor,
               state_pad: torch.Tensor | None = None) -> torch.Tensor:
        """Everything but the head: [B,T,d_trunk] states ready for tied_distance_logits."""
        st = F.normalize(states.float(), dim=-1) * (states.shape[-1] ** 0.5)   # L2 read, raw width
        if state_pad is not None:
            st = st.masked_fill(state_pad[..., None], 0.0)
        h = self.in_proj(self.table[ids]) + self.lvl(level_ids)
        T = h.shape[1]
        mask = torch.triu(torch.full((T, T), float("-inf"), device=h.device), diagonal=1)
        for b in self.blocks:
            h = b(h, st, mask, state_pad)
        return self.head_proj(self.ln_f(h)).float()

    def head(self, hc: torch.Tensor) -> torch.Tensor:
        """Distance head with the precomputed squared table (no [V, d] transient per call)."""
        return (2 * hc @ self.table.T - self.table_sq[None]) / torch.exp(self.log_scale)

    def forward(self, ids: torch.Tensor, level_ids: torch.Tensor, states: torch.Tensor,
                state_pad: torch.Tensor | None = None) -> torch.Tensor:
        """Full logits [B,T,V]. Only for tiny inputs (tests, single-position decoding)."""
        return ((2 * self.encode(ids, level_ids, states, state_pad) @ self.table.T - self.table_sq[None])
                / torch.exp(self.log_scale))
