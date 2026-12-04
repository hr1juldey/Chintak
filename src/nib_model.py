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
    center: bool = True            # subtract the table mean before normalising (removes the embedding hub)
    emb_gain: float = 1.0          # >1 was erratic in the 2026-12-04 overfit A/B; kept as a knob
    scaled_init: bool = False      # GPT-2 scheme; no gain over xavier in the same A/B
    n_pos: int = 16                # position-in-level embedding slots (clamped): the nib had NO positional
                                   # encoding, so level-1 slot 0 (tool) and slot 1 (END) differed only via a
                                   # token signal that is ~0.5% of the residual stream
    # "codes v1" (2026-12-04): the TEXT levels (>= code_level) are codec_v1 symbols, not trunk tokens.
    # n_code = 0 keeps today's token-only model bit for bit (every existing checkpoint loads unchanged).
    n_code: int = 0                # size of the codec symbol space (src/nib_codes.V_CODE), 0 = off
    code_rank: int = 256           # low-rank input embedding and classifier for the code symbols
    code_level: int = 3            # first action level emitted by the code head
    code_period: int = 200         # code positions carry (position in level) mod code_period: one codec window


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
        # Raw embedding table (CPU) only feeds in_proj for the action tokens; the head uses the
        # L2-NORMALISED table: an unnormalised distance head over 151k vectors is won by the nearest
        # random direction once ||h|| grows (measured 2026-12-04: ||h|| 45 -> 127, random CJK tokens
        # beat END by 0.3 nats). Cosine form: logits = 2 cos(h, E_i) / exp(log_scale).
        self.table_cpu = table.detach().float().cpu().clone()
        if c.center:
            self.table_cpu = self.table_cpu - self.table_cpu.mean(0, keepdim=True)
        self.register_buffer("table_n", torch.nn.functional.normalize(self.table_cpu, dim=-1))
        self.in_proj = nn.Linear(c.d_trunk, c.d)
        self.lvl = nn.Embedding(c.n_levels + 1, c.d)
        self.pos = nn.Embedding(c.n_pos, c.d)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.n_layers)])
        self.ln_f = nn.LayerNorm(c.d)
        self.head_proj = nn.Linear(c.d, c.d_trunk)
        self.log_scale = nn.Parameter(torch.tensor(-3.0))          # temperature 0.05: cosine margin ~10 nats
        if c.n_code > 0:                                          # code symbol input embedding + classifier (low rank)
            self.code_in = nn.Embedding(c.n_code, c.code_rank)
            self.code_proj = nn.Linear(c.code_rank, c.d)
            self.code_down = nn.Linear(c.d_trunk, c.code_rank)
            self.code_out = nn.Linear(c.code_rank, c.n_code)
            nn.init.normal_(self.code_in.weight, std=0.02)
            allowed = torch.zeros(3, c.n_code, dtype=torch.bool)   # text-level grammar by slot in level:
            allowed[0, 36864:36928] = True                         #   slot 0: a window count (NW) ...
            allowed[0, 36928] = True                               #   ... or END_C (empty level)
            allowed[1, 36880:36928] = True                         #   slot 1: a tail length (TAIL)
            allowed[2, :36864] = True                              #   later slots: a code ...
            allowed[2, 36928] = True                               #   ... or END_C   (layout: src/nib_codes.py)
            self.register_buffer("code_allowed", allowed, persistent=False)
        nn.init.normal_(self.lvl.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        if c.scaled_init:                                          # keep block outputs small relative to the input
            s = (2.0 * c.n_layers) ** -0.5
            for b in self.blocks:
                b.attn.out_proj.weight.data.mul_(s)
                b.cross.out_proj.weight.data.mul_(s)
                b.mlp[2].weight.data.mul_(s)
        # Input scale: the token + level signal must not be buried under random block outputs.
        with torch.no_grad():
            ref = float(self.in_proj(self.table_cpu[:512]).norm(dim=-1).mean())
            g = c.emb_gain * ref / max(ref, 1e-6)                  # xavier default = 1 x; emb_gain x that
            self.in_proj.weight.data.mul_(g)
            self.lvl.weight.data.mul_(g * ref / float(self.lvl.weight.norm(dim=-1).mean()))
            self.pos.weight.data.mul_(g * ref / float(self.pos.weight.norm(dim=-1).mean()))
            if c.n_code > 0:                                      # the code input embedding gets the same norm
                rc = float(self.code_proj(self.code_in.weight[:512]).norm(dim=-1).mean())
                self.code_in.weight.data.mul_(g * ref / max(rc, 1e-6))

    def pos_raw(self, level_ids: torch.Tensor) -> torch.Tensor:
        """Unclamped slot index within the current level run."""
        out = [torch.zeros(level_ids.shape[0], dtype=torch.long, device=level_ids.device)]
        for t in range(1, level_ids.shape[1]):
            out.append(torch.where(level_ids[:, t] == level_ids[:, t - 1], out[-1] + 1, torch.zeros_like(out[-1])))
        return torch.stack(out, 1)

    def pos_in_level(self, level_ids: torch.Tensor) -> torch.Tensor:
        """Slot index within the current level run, clamped to n_pos-1. Same function trains and serves."""
        return self.pos_raw(level_ids).clamp_(max=self.c.n_pos - 1)

    def position_ids(self, level_ids: torch.Tensor) -> torch.Tensor:
        """Token levels: slot in level (clamped). Code levels: (slot in level) mod code_period, so the model
        knows where it is inside a codec window."""
        raw = self.pos_raw(level_ids)
        if self.c.n_code > 0:
            return torch.where(level_ids >= self.c.code_level, raw % self.c.code_period,
                               raw.clamp(max=self.c.n_pos - 1))
        return raw.clamp(max=self.c.n_pos - 1)

    def encode(self, ids: torch.Tensor, level_ids: torch.Tensor, states: torch.Tensor,
               state_pad: torch.Tensor | None = None) -> torch.Tensor:
        """Everything but the head: [B,T,d_trunk] states ready for the heads (`head` at token levels,
        `code_head` at code levels)."""
        st = F.normalize(states.float(), dim=-1) * (states.shape[-1] ** 0.5)   # L2 read, raw width
        if state_pad is not None:
            st = st.masked_fill(state_pad[..., None], 0.0)
        x = self.input_embeds(ids, level_ids)
        h = x + self.lvl(level_ids) + self.pos(self.position_ids(level_ids))
        T = h.shape[1]
        mask = torch.triu(torch.full((T, T), float("-inf"), device=h.device), diagonal=1)
        for b in self.blocks:
            h = b(h, st, mask, state_pad)
        return self.head_proj(self.ln_f(h)).float()

    def head(self, hc: torch.Tensor) -> torch.Tensor:
        """Cosine-form tied head: 2 cos(h, E_i) / temperature over the frozen, normalised table."""
        return 2 * torch.nn.functional.normalize(hc, dim=-1) @ self.table_n.T / torch.exp(self.log_scale)

    def code_head(self, hc: torch.Tensor, pos_ids: torch.Tensor | None = None) -> torch.Tensor:
        """Classifier over the codec symbols (trunk tokens and codes never compete for one position). With
        pos_ids = RAW slot in the level (not the periodic position embedding): symbols the grammar rules out
        at that slot get -inf, so a window count is never beaten by a frequent code."""
        lg = self.code_out(self.code_down(hc))
        if pos_ids is not None:
            kind = torch.where(pos_ids == 0, 0, torch.where(pos_ids == 1, 1, 2))
            lg = lg.masked_fill(~self.code_allowed[kind], float("-inf"))
        return lg

    def input_embeds(self, ids: torch.Tensor, level_ids: torch.Tensor) -> torch.Tensor:
        """Token levels: the trunk's own table row through in_proj. Code levels: a learned code embedding.
        Both branches are computed for every position and selected by level (ids of the other space are
        clamped into range, so no lookup can go out of bounds)."""
        if self.c.n_code == 0:
            return self.in_proj(self.table_cpu[ids.cpu()].to(ids.device))
        code = (level_ids >= self.c.code_level)[..., None]
        x_tok = self.in_proj(self.table_cpu[ids.clamp(max=self.table_cpu.shape[0] - 1).cpu()].to(ids.device))
        x_code = self.code_proj(self.code_in(ids.clamp(max=self.c.n_code - 1)))
        return torch.where(code, x_code, x_tok)

    def forward(self, ids: torch.Tensor, level_ids: torch.Tensor, states: torch.Tensor,
                state_pad: torch.Tensor | None = None) -> torch.Tensor:
        """Full logits [B,T,V]. Only for tiny inputs (tests, single-position decoding)."""
        return self.head(self.encode(ids, level_ids, states, state_pad))
