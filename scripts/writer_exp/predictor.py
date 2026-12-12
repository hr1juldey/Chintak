"""The predictor of the ladder (docs/design/PREDICTOR_LADDER_PLAN_2026-12-11.md, sections 3 to 6).

A small transformer that reads a page as codes, not as words, and writes the codes of a hole level by level.
It is a measuring instrument, not the next writer: it answers whether our codebook's codes can be written at
all, apart from the writer's training.

What it sees at level k (1-based; j = k-1 below), for every unit of the level:
  1. x_k: the cumulative reconstruction after level k-1, pooled at level k's units. This is what the
     codebook's own generator sees (targets.level_inputs_from_codes).
  2. the frame: the encoder's latent of the page with the hole BLANKED, the hole's rows then set to zero, pooled
     the same way. Blanking comes first because a real encoder is contextual: a neighbour's latent would else
     carry the hole's words. The writer gets the same information, as the frame's words.
  3. two marks: which level, and the share of each unit that lies in the hole.

Architecture, as told to the owner on 11 December and read from the reference's own code
(reference/ncm/models/common.py, next_concept.py): pre-norm blocks; softmax attention over the units of ONE
level, every unit sees every unit, because all the codes of a level are written at once (the reference's
block_diagonal pattern); rotary positions that restart at 0 in every level (the reference's per-level RoPE,
base 100,000); a feed-forward that is SwiGLU (the body's family; Shazeer 2020) or plain GELU (the reference's
default); and the body writer's own distance head (body_writer.BodyWriter.code_logits): one projection read
from both sides, a temperature and a bias a level. No gated DeltaNet, no Mamba: neither is in the reference.

The exam is the writer's exam to the letter (writer_train.judge): the frequency-only floor and the level's
floor come from the writer's own baseline.json, and the band's gain is writer_train.band_gain.

Nothing here writes a file, reads a clock or draws a random number outside torch's seed.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from scripts.writer_exp import data as DT
from scripts.writer_exp import p1_codes as P1
from scripts.writer_exp import targets as TG
from scripts.writer_exp.writer_train import FRAME, HOLE_JUDGE, TAUGHT, band_gain

ROPE_BASE = 100000.0                # reference/ncm/config/eval/*.yaml: use_rope true, rope_base 100000
FFNS = ("swiglu", "gelu")
MARK = 32                           # the level the judge reports against its floor
DRAWS = 1000                        # the bootstrap's draws
JUDGE_SPAN = DT.Span((FRAME - HOLE_JUDGE) // 2, (FRAME + HOLE_JUDGE) // 2)   # the writer's judge hole (Run.judge_span)


# ---- the network ----------------------------------------------------------------------------------------

def ffn_hidden(width: int, kind: str) -> int:
    """The feed-forward's hidden size at one budget, 2 * width * 4 * width: 4w for GELU. SwiGLU has three
    matrices, so 8w / 3, rounded to a multiple of 8."""
    if kind not in FFNS:
        raise ValueError(f"feed-forward {kind!r}: one of {FFNS}")
    return 4 * width if kind == "gelu" else 8 * round(8 * width / 24)


def rope_tables(max_units: int, head_dim: int, base: float = ROPE_BASE) -> tuple[torch.Tensor, torch.Tensor]:
    """cos, sin [max_units, head_dim / 2]."""
    inv = base ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    turn = torch.outer(torch.arange(max_units, dtype=torch.float32), inv)
    return turn.cos(), turn.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x [pages, heads, units, head_dim]; cos, sin [units, head_dim / 2]: the first half turns against the second."""
    half = x.shape[-1] // 2
    c, s = cos[None, None, :x.shape[2]].to(x.dtype), sin[None, None, :x.shape[2]].to(x.dtype)
    a, b = x[..., :half], x[..., half:]
    return torch.cat([a * c - b * s, a * s + b * c], dim=-1)


class FeedForward(nn.Module):
    """SwiGLU: down(silu(gate(x)) * up(x)). GELU: out(gelu(in(x))). No bias."""

    def __init__(self, width: int, kind: str):
        super().__init__()
        hidden = ffn_hidden(width, kind)
        self.kind = kind
        if kind == "swiglu":
            self.gate = nn.Linear(width, hidden, bias=False)
            self.up = nn.Linear(width, hidden, bias=False)
            self.down = nn.Linear(hidden, width, bias=False)
        else:
            self.in_proj = nn.Linear(width, hidden, bias=False)
            self.out = nn.Linear(hidden, width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.kind == "swiglu":
            return self.down(F.silu(self.gate(x)) * self.up(x))
        return self.out(F.gelu(self.in_proj(x)))


class Block(nn.Module):
    """Pre-norm: x + attention(ln(x)), then + feed-forward(ln(.)). Softmax attention over the units of one level,
    every unit sees every unit, rotary positions. No bias anywhere."""

    def __init__(self, width: int, heads: int, ffn: str, rope_base: float = ROPE_BASE, dropout: float = 0.0):
        super().__init__()
        if width % heads:
            raise ValueError(f"width {width} is not divisible by {heads} heads")
        self.attn_heads, self.rope_base, self.head_dim = int(heads), float(rope_base), width // heads
        self.ln1 = nn.RMSNorm(width, eps=1e-6)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.o = nn.Linear(width, width, bias=False)
        self.ln2 = nn.RMSNorm(width, eps=1e-6)
        self.ffn = FeedForward(width, ffn)
        self.attn_drop = nn.Dropout(dropout)                 # the reference's resid_dropout on the attention's output (common.py:136)
        self.drop = nn.Dropout(dropout)                      # and its dropout on the feed-forward's output (common.py:159, 168)
        self.attn_p = float(dropout)                         # and inside the attention itself (common.py:133)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        pages, units, width = x.shape
        q, k, v = self.qkv(self.ln1(x)).chunk(3, dim=-1)
        shape = (pages, units, self.attn_heads, self.head_dim)
        q = apply_rope(q.view(shape).transpose(1, 2), cos, sin)
        k = apply_rope(k.view(shape).transpose(1, 2), cos, sin)
        v = v.view(shape).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_p if self.training else 0.0)
        h = x + self.attn_drop(self.o(a.transpose(1, 2).reshape(pages, units, width)))
        return h + self.drop(self.ffn(self.ln2(h)))


class CodePredictor(nn.Module):
    """recon_proj (E -> H, no bias), read from both sides as the body writer's is; frame_proj (E -> H); a level
    embedding a level; one vector scaled by the unit's hidden share; the blocks; a final norm; a bias and a log
    temperature a level; the codebook's own tables as buffers."""

    def __init__(self, levels: list, n_codes: int, codebooks, width: int = 256, layers: int = 4, heads: int = 4,
                 ffn: str = "swiglu", rope_base: float = ROPE_BASE):
        super().__init__()
        tabs = codebooks.detach().float() if torch.is_tensor(codebooks) else torch.stack([c.detach().float() for c in codebooks])
        if tuple(tabs.shape[:2]) != (len(levels), int(n_codes)):
            raise ValueError(f"the codebook tables are {tuple(tabs.shape)}, the levels ask for {(len(levels), n_codes)}")
        self.K, self.V, self.E, self.H = len(levels), int(n_codes), int(tabs.shape[-1]), int(width)
        self.recon_proj = nn.Linear(self.E, width, bias=False)
        self.frame_proj = nn.Linear(self.E, width, bias=False)
        self.level_emb = nn.Parameter(torch.empty(self.K, width))
        self.hole_vec = nn.Parameter(torch.empty(width))
        nn.init.normal_(self.level_emb, std=0.02)
        nn.init.normal_(self.hole_vec, std=0.02)
        self.blocks = nn.ModuleList([Block(width, heads, ffn, rope_base) for _ in range(layers)])
        self.final = nn.RMSNorm(width, eps=1e-6)
        self.log_temp = nn.Parameter(torch.zeros(self.K))
        self.bias = nn.Parameter(torch.zeros(self.K, self.V))
        self.register_buffer("codebooks", tabs, persistent=False)
        self.register_buffer("code_sq", (tabs ** 2).sum(-1), persistent=False)
        self.register_buffer("d_scale", (tabs ** 2).sum(-1).mean(-1).clamp(min=1e-12), persistent=False)
        cos, sin = rope_tables(max(levels), width // heads, rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def unit_embeds(self, x_k: torch.Tensor, frame_k: torch.Tensor, hole: torch.Tensor, j: int) -> torch.Tensor:
        """[pages, units, E] and [pages, units] -> [pages, units, H]."""
        return self.recon_proj(x_k) + self.frame_proj(frame_k) + self.level_emb[j] + hole[..., None] * self.hole_vec

    def forward(self, x_k: torch.Tensor, frame_k: torch.Tensor, hole: torch.Tensor, j: int) -> torch.Tensor:
        if x_k.shape[1] > self.rope_cos.shape[0]:
            raise ValueError(f"{x_k.shape[1]} units: the positions were built for {self.rope_cos.shape[0]}")
        cos, sin = self.rope_cos[:x_k.shape[1]], self.rope_sin[:x_k.shape[1]]
        h = self.unit_embeds(x_k.float(), frame_k.float(), hole.float(), j)
        for block in self.blocks:
            h = block(h, cos, sin)
        return self.final(h)

    def code_logits(self, h: torch.Tensor, j: int) -> torch.Tensor:
        """[pages, units, H] -> [pages, units, codes of the level]: the distance form of the reference's tied head
        (next_concept.py:9-34), exactly body_writer.BodyWriter.code_logits."""
        z = h @ self.recon_proj.weight
        s = (2.0 * (z @ self.codebooks[j].t()) - self.code_sq[j]) / self.d_scale[j]
        return s * torch.exp(self.log_temp[j]) + self.bias[j]


# ---- what it sees ---------------------------------------------------------------------------------------

def pool(latent: torch.Tensor, size: int) -> torch.Tensor:
    """[pages, ctx, E] -> [pages, size, E]: the area pool, the reference's (quant.py:698-703)."""
    return F.interpolate(latent.transpose(-1, -2), size=(int(size),), mode="area").transpose(-1, -2)


def hole_units(level_len: int, page_len: int, span: DT.Span) -> np.ndarray:
    """The units of a level that touch the span (p1_codes.unit_rows, reused)."""
    return P1.unit_rows(level_len, page_len, span)[0]


def level_masks(span: DT.Span, levels: list, page_len: int) -> list[torch.Tensor]:
    """Per level [L_k] float: the share of a unit's token range that lies in the hole (0 clear, 1 all hidden).
    Unit j of level k covers [j*page_len/L_k, (j+1)*page_len/L_k) (data.unit_overlaps)."""
    out = []
    a, b = torch.tensor(span.a), torch.tensor(span.b)
    for L in levels:
        j = torch.arange(L)
        lo, hi = j * page_len // L, (j + 1) * page_len // L
        hidden = (torch.minimum(hi, b) - torch.maximum(lo, a)).clamp(min=0)
        out.append(hidden.float() / (hi - lo).clamp(min=1))
    return out


def blanked(page: np.ndarray, span: DT.Span, pad_id: int) -> np.ndarray:
    """A copy of the page with the hole's tokens set to pad_id."""
    out = np.array(page, dtype=np.int64, copy=True)
    out[span.a:span.b] = pad_id
    return out


def frame_latent(z: torch.Tensor, span: DT.Span) -> torch.Tensor:
    """A copy of the latent with the hole's rows set to zero. The input is not touched."""
    out = z.clone()
    out[:, span.a:span.b] = 0
    return out


def frame_of(encode, pages: torch.Tensor, span: DT.Span, pad_id: int) -> torch.Tensor:
    """The frame's latent of a batch [pages, ctx], one hole for all: frames_of with the same span a page."""
    return frames_of(encode, pages, [span] * pages.shape[0], pad_id)


def frames_of(encode, pages: torch.Tensor, spans, pad_id: int) -> torch.Tensor:
    """The frame's latent of a batch [pages, ctx], every page with its own hole, float32: `encode` reads each
    page with its hole's tokens BLANKED, then the hole's rows are set to zero. Blanking first is the whole
    point: a contextual encoder would else carry the hole's words into its neighbours' rows. (The release's
    encoder is a lookup, codec_v2_train.build: enc_layers 0, so here the two orders coincide; the guard stays
    for a codebook that grows encoder layers.) The caller owns the autocast; this owns no_grad."""
    rows = torch.arange(pages.shape[1], device=pages.device)[None]
    lo = torch.tensor([s.a for s in spans], device=pages.device)[:, None]
    hi = torch.tensor([s.b for s in spans], device=pages.device)[:, None]
    hole = (rows >= lo) & (rows < hi)
    with torch.no_grad():
        z = encode(pages.masked_fill(hole, pad_id))
    return z.float().masked_fill(hole[..., None], 0.0)


def page_inputs(vq, codes: torch.Tensor, z_frame: torch.Tensor, masks: list, levels: list) -> dict:
    """Everything the predictor sees, every level j: x_j [pages, L_j, E] (targets.level_inputs_from_codes: the
    teacher's codes of the lower levels), frame_j pooled the same way, hole_j [pages, L_j]. A mask of one row
    [L_j] is every page's; of shape [pages, L_j] (level_masks_batch) each page's own."""
    x = TG.level_inputs_from_codes(vq, TG.split_codes(codes, levels), levels)
    frame = [pool(z_frame, L) for L in levels]
    hole = [(m[None].expand(codes.shape[0], -1) if m.ndim == 1 else m).to(z_frame.device) for m in masks]   # a card lesson: masks are built on the processor
    return {"x": x, "frame": frame, "hole": hole}


def level_masks_batch(spans, levels: list, page_len: int) -> list[torch.Tensor]:
    """Per level [pages, L_k]: level_masks for every page's own hole."""
    rows = [level_masks(s, levels, page_len) for s in spans]
    return [torch.stack([r[j] for r in rows]) for j in range(len(levels))]


def _check_which(which, levels) -> None:
    bad = [k for k in which if not 1 <= int(k) <= len(levels)]
    if not which or bad:
        raise ValueError(f"levels {list(which)} against {len(levels)}: empty, or outside (bad: {bad})")


def _unit_ce(model, inputs, teacher, j: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(cross-entropy per unit [pages, L], ZERO where the unit is clear; the predicted code per unit, 0 where
    clear) at level index j, teacher forcing. The head reads the hole's units only: a clear unit's code is
    never asked for, and on the card the head over a whole page was a third of a step."""
    hole = inputs["hole"][j]
    rows = hole > 0
    sel = model(inputs["x"][j], inputs["frame"][j], hole, j)[rows]
    logits = model.code_logits(sel, j)
    ce = F.cross_entropy(logits.float(), teacher[j][rows], reduction="none")
    return torch.zeros_like(hole).masked_scatter(rows, ce), torch.zeros_like(teacher[j]).masked_scatter(rows, logits.argmax(-1))


def band_loss(model, inputs: dict, teacher: list, which, backward_each: bool = False) -> tuple[torch.Tensor, dict]:
    """Cross-entropy on the hole's units at the levels `which` (1-based): the mean per unit, a unit weighted by
    its hidden share (a half-hidden unit counts half: half of what it must summarise is unknown). The exam
    (forced_readings) is the writer's own reading, a touching unit whole; the two are not mixed. Raises when no
    unit lies in any hole, never a silent 0.

    `backward_each` is the card's way: a level's part of the loss is sent backward at once, so one level's
    graph is alive at a time (thirteen kept together asked for ten gigabytes). The gradients are the same,
    because every part is already divided by the units of all the asked levels. The loss that comes back is
    then a plain number: the caller must not call backward on it again."""
    _check_which(which, inputs["x"])
    masks = [inputs["hole"][k - 1] > 0 for k in which]
    units = sum(int(m.sum()) for m in masks)
    if units == 0:
        raise ValueError("no unit lies in the hole at any asked level")
    total = torch.zeros((), device=inputs["x"][0].device)
    right = 0
    for c, k in enumerate(which):
        j = k - 1
        ce, pred = _unit_ce(model, inputs, teacher, j)
        part = (ce * inputs["hole"][j]).sum() / units
        total = total + part.detach() if backward_each else total + part
        if backward_each:
            part.backward()
        right += int(((pred == teacher[j]) & masks[c]).sum())
    return total, {"units": units, "right": right}


@torch.no_grad()
def forced_readings(model, inputs: dict, teacher: list, which, top=None) -> dict:
    """Teacher forcing, the writer's T1 and T3 on one batch: per page and level, the mean cross-entropy on the
    hole's units in nats a unit (NaN where the page has no unit there), the codes right, the units, and with
    `top` (the level's most frequent code, p1_codes.majority_codes) the right codes among the units whose true
    code is not that one (p1_codes.nonmajor_hits: where the frequency floor scores nothing)."""
    _check_which(which, inputs["x"])
    given = top is not None
    ce, hits, n, hard, hard_n = [], [], [], [], []
    for c, k in enumerate(which):
        j = k - 1
        mask = inputs["hole"][j] > 0
        per, pred = _unit_ce(model, inputs, teacher, j)
        cnt = mask.sum(1)
        ce.append(torch.where(cnt > 0, (per * mask).sum(1) / cnt.clamp(min=1), torch.full_like(cnt, float("nan"), dtype=torch.float32)))
        hits.append(((pred == teacher[j]) & mask).sum(1))
        n.append(cnt)
        rare = (mask & (teacher[j] != int(top[j]))) if given else mask
        hard.append(((pred == teacher[j]) & rare).sum(1))
        hard_n.append(rare.sum(1))
    return {"ce": torch.stack(ce, 1), "hits": torch.stack(hits, 1), "units": torch.stack(n, 1),
            "hard": torch.stack(hard, 1) if given else None, "hard_n": torch.stack(hard_n, 1) if given else None, "which": list(which)}


def readings(which, r: dict, baseline: dict, levels: list, taught=TAUGHT, mark: int = MARK) -> dict:
    """The judge row in the writer's own form (writer_train.judge): the taught band's mean gain over the
    frequency-only floor (writer_train.band_gain), the levels above 0, a level's gain and percent, the marked
    level against its floor. `baseline` is the writer's baseline.json."""
    n = len(levels)
    blanks: list = [None] * n
    ce_full, hit_full, unit_full, hard_full, rare_full = (list(blanks) for _ in range(5))
    for c, k in enumerate(which):
        ok = torch.isfinite(r["ce"][:, c])
        ce_full[k - 1] = float(r["ce"][ok, c].mean()) if int(ok.sum()) else None
        hit_full[k - 1] = int(r["hits"][ok, c].sum())
        unit_full[k - 1] = int(r["units"][ok, c].sum())
        hard_full[k - 1] = None if r["hard"] is None else int(r["hard"][ok, c].sum())
        rare_full[k - 1] = 0 if r["hard_n"] is None else int(r["hard_n"][ok, c].sum())
    if any(ce_full[k - 1] is None for k in taught):
        raise ValueError(f"the taught band {taught[0]} to {taught[-1]} must be judged whole")
    ent = [float(e) for e in baseline["level_entropy"]]
    gain, above = band_gain(ce_full, ent, taught[0], taught[-1])
    cols = [c for c, k in enumerate(which) if taught[0] <= k <= taught[-1]]
    per_page = torch.stack([r["ce"][:, c] for c in cols], 1)
    if not torch.isfinite(per_page).all():
        raise ValueError("a judged page has no hole unit at a taught level")
    floor_vec = per_page.new_tensor([ent[k - 1] for k in range(taught[0], taught[-1] + 1)])
    gain_pages = (floor_vec - per_page).mean(1)                        # a page's band gain
    marked = None if (hit_full[mark - 1] is None or unit_full[mark - 1] == 0) else 100.0 * hit_full[mark - 1] / unit_full[mark - 1]
    return {"gain": gain, "above": above,
            "level_gain": [None if c is None else round(e - c, 3) for e, c in zip(ent, ce_full)],
            "level_pct": [None if (h is None or u == 0) else round(100.0 * h / u, 2) for h, u in zip(hit_full, unit_full)],
            "hard_pct": [None if (h is None or r == 0) else round(100.0 * h / r, 3) for h, r in zip(hard_full, rare_full)],
            "hard_units": rare_full,
            "level32_pct": None if marked is None else round(marked, 2),
            "floor32": baseline["floor_pct"][mark - 1], "mark_level": mark, "which": list(which),
            "gain_pages": gain_pages}


@torch.no_grad()
def walk(model, vq, inputs: dict, teacher: list, which) -> dict:
    """Free writing, the writer's T4: over the levels `which` (1-based, rising) the model's own codes on the
    hole's units are fed to the next level through the quantizer's loop; the teacher's codes stand everywhere
    else. Returns the codes a level, the cumulative reconstruction after the last level [pages, ctx, E], and per
    level the codes right and the units in the hole."""
    z_hat = P1.cum_latent(vq, teacher, which[0] - 1)
    x = inputs["x"][which[0] - 1]
    codes, right, units = [], [], []
    for k in which:
        j = k - 1
        rows = inputs["hole"][j] > 0
        own = model.code_logits(model(x, inputs["frame"][j], inputs["hole"][j], j)[rows], j).argmax(-1)
        code = teacher[j].clone()
        code[rows] = own
        codes.append(code)
        right.append(int(((code == teacher[j]) & rows).sum()))
        units.append(int(rows.sum()))
        z_hat, x = vq.get_next_autoregressive_input(j, z_hat, vq.embeddings[j](code))
    return {"codes": codes, "z_hat": z_hat, "right": right, "units": units}


@torch.no_grad()
def free_tokens(model, z_own: torch.Tensor, z_teacher: torch.Tensor, truth: torch.Tensor, span: DT.Span) -> tuple:
    """The hole read out and its tokens counted against the page: per page the share of the hole's tokens right,
    on the model's own codes and on the teacher's."""
    want = truth[:, span.a:span.b].to(z_own.device)
    own = TG.readout_tokens(model, z_own[:, span.a:span.b]).to(z_own.device)
    teach = TG.readout_tokens(model, z_teacher[:, span.a:span.b]).to(z_own.device)
    return TG.tokens_right(own, want).float().mean(1), TG.tokens_right(teach, want).float().mean(1)


def spread(values, draws: int = DRAWS, seed: int = 0) -> dict:
    """The spread of a per-page reading: the mean, the range (min, max), and the low and high of the mean under a
    bootstrap over pages (2.5 and 97.5 of `draws`). One fixed seed: the same values give the same spread."""
    v = torch.as_tensor(values, dtype=torch.float32).reshape(-1)
    if v.numel() < 2:
        raise ValueError("a spread needs two pages or more")
    pick = torch.randint(0, v.numel(), (int(draws), v.numel()), generator=torch.Generator().manual_seed(seed))
    lo, hi = torch.quantile(v[pick].mean(1), torch.tensor([0.025, 0.975], device=v.device))
    return {"n": int(v.numel()), "mean": round(float(v.mean()), 4), "min": round(float(v.min()), 4),
            "max": round(float(v.max()), 4), "low": round(float(lo), 4), "high": round(float(hi), 4)}


def floor_gain_expected(ref: torch.Tensor, judged: torch.Tensor, levels: list, span: DT.Span, page_len: int,
                        which=TAUGHT, n_codes: int | None = None) -> dict:
    """What a frequency-only head MUST score on the yardstick, from the banks alone, no model. A level of
    `which`: the entropy of the reference pages' code frequencies, counted over every unit of a page as the
    writer counts them (p1_codes.level_entropy, with its 1e-9 smoothing); the cross-entropy of that
    distribution on the judged pages' hole units; the share of those units whose code the reference never
    showed, each charged -log(1e-9) = 20.7 nats for being new; and the gain of a fair guesser (add-one
    smoothed) against its own entropy. Measured on 12 Dec: the frequency-only head reads -0.232 in the band,
    0.143 of it the cost of new codes. So a gain on this yardstick is nats over the reference entropy, not
    over guessing, and every model compared shares that line."""
    v = int(n_codes or int(max(int(ref.max()), int(judged.max()))) + 1)
    cr, cj = TG.split_codes(ref, levels), TG.split_codes(judged, levels)
    new_cost = -math.log(1e-9)
    rows = []
    for k in which:
        j = k - 1
        w = level_masks(span, levels, page_len)[j]
        touch = w > 0
        n = int(touch.sum())
        cnt = cr[j].reshape(-1).bincount(minlength=v).float()
        fair = (cnt + 1.0) / (cnt.sum() + v)
        f = cnt / cnt.sum() + 1e-9
        q = cj[j]
        rows.append({"level": k, "entropy": float(-(f * f.log()).sum()),
                     "ce": float(((-f[q].log() * w).sum(1) / max(1, n)).mean()),
                     "unseen": float(((cnt[q] == 0) & touch[None]).sum()) / max(1, q.shape[0] * n),
                     "fair_gain": float(-(fair * fair.log()).sum() + ((fair[q].log() * w).sum(1) / max(1, n)).mean())})
    return {"gain": round(float(np.mean([r["entropy"] - r["ce"] for r in rows])), 4),
            "unseen_cost": round(float(new_cost * np.mean([r["unseen"] for r in rows])), 4),
            "fair_gain": round(float(np.mean([r["fair_gain"] for r in rows])), 4), "levels": rows}


@torch.no_grad()
def to_frequency_head(model: CodePredictor, bank: torch.Tensor, levels: list) -> None:
    """Rung 0: the head that knows only how often each code occurs. Every learned part is zeroed but the bias,
    which is set to the log of the level's code frequencies over the bank (p1_codes.init_head_bias), and the
    temperature is shut, so the distance term vanishes. What it scores is floor_gain_expected's number: about
    -0.23 nats in the band on the writer's yardstick, where codes the reference pages never showed are paid for."""
    for p in model.parameters():
        p.zero_()
    for k, c in enumerate(TG.split_codes(bank, levels)):
        model.bias[k] = torch.log(c.reshape(-1).bincount(minlength=model.V).float() / c.numel() + 1e-9).to(model.bias.device)
    model.log_temp.fill_(-1e9)
