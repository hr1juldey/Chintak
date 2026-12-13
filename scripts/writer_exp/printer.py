"""The printer: the Next Concept Modeling paper's generator on our codebook, and its pure parts.
docs/design/PRINTER_AGAINST_THE_PAPER_2026-12-12.md says what was missing and where each rule comes
from. Nothing here writes a file, reads a clock, or draws outside the generator it is given."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from scripts.writer_exp import p1_codes as P1
from scripts.writer_exp import predictor as PD
from scripts.writer_exp import targets as TG


def corrupt_rates(levels: int, hi: float, lo: float) -> torch.Tensor:
    """The share of codes replaced at each level: a line from `hi` at the first level to `lo` at the
    last (the paper, F.3: "a linearly decreasing corruption rate across levels")."""
    if levels == 1:
        return torch.tensor([hi])
    k = torch.arange(levels, dtype=torch.float32)
    return hi + (lo - hi) * k / (levels - 1)


def corrupt_codes(codes: torch.Tensor, lengths: list[int], hi: float, lo: float, n_codes: int,
                  generator: torch.Generator) -> torch.Tensor:
    """The paper's conditioning corruption (Algorithm 1, step 2): a share of the codes is replaced by
    OTHER codes drawn uniformly from the same level's codebook. The caller keeps `codes` as labels."""
    if not 0.0 <= lo <= hi <= 1.0:
        raise ValueError(f"corruption from {hi} down to {lo}: each 0 to 1, the first not under the last")
    if codes.numel() and (int(codes.min()) < 0 or int(codes.max()) >= int(n_codes)):
        bad = int(codes[(codes < 0) | (codes >= int(n_codes))][0])
        raise ValueError(f"code {bad} is outside the table, which holds {int(n_codes)} codes a level")
    parts, rates = TG.split_codes(codes, lengths), corrupt_rates(len(lengths), hi, lo)
    out = []
    for j, part in enumerate(parts):
        other = torch.randint(0, n_codes - 1, part.shape, generator=generator, device=part.device)
        other = other + (other >= part).long()                    # never the true code
        take = torch.rand(part.shape, generator=generator, device=part.device) < rates[j]
        out.append(torch.where(take, other, part))
    return torch.cat(out, dim=1)


def unit_weights(lengths: list[int], alpha: float) -> list[float]:
    """The weight of ONE code position at each level. The paper, equation 10 (line 611):
    w_k = l_k^-alpha over the sum of l_j^(1-alpha). Line 614: "With alpha = 0, all code positions have
    equal weight, and with alpha = 1, each level has equal weight." A page's weights sum to 1."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha {alpha}: 0 to 1")
    den = sum(float(n) ** (1.0 - alpha) for n in lengths)
    return [float(n) ** (-alpha) / den for n in lengths]


DEAD_AFTER = 50         # a code is called dead only where the reference holds this many units a code
WALL = -1e4             # the bias of a dead code: its probability is exactly zero, whatever is read


def live_counts(bank: torch.Tensor, lengths: list[int], n_codes: int) -> torch.Tensor:
    """[levels, codes] how often the codebook assigned each code of each level over the bank's pages."""
    out, o = [], 0
    for n in lengths:
        out.append(torch.bincount(bank[:, o:o + n].reshape(-1).long(), minlength=int(n_codes)))
        o += n
    return torch.stack(out)


def valid_mask(counts: torch.Tensor, dead_after: int = DEAD_AFTER) -> torch.Tensor:
    """[levels, codes] True where a code may be written. A code the reference never assigned is dead only
    where the reference holds at least `dead_after` units a code. Elsewhere there is not enough evidence
    that it is dead, and it stays valid: a hole may yet need it."""
    enough = counts.sum(-1, keepdim=True) >= dead_after * counts.shape[-1]
    return (~enough) | (counts > 0)


def prior_bias(counts: torch.Tensor, valid: torch.Tensor, wall: float = WALL) -> torch.Tensor:
    """[levels, codes] the log of each live code's share of its level, a half counted for every code so a
    rare code is never impossible, and a wall for a dead one."""
    if bool((~valid).all(-1).any()):
        raise ValueError("a level where every code is dead: the reference or the rule is wrong")
    n = counts.sum(-1, keepdim=True).float()
    share = (counts.float() + 0.5) / (n + 0.5 * counts.shape[-1])
    live = torch.where(valid, share, torch.zeros_like(share)).sum(-1, keepdim=True)
    share = share / live                                      # the valid codes' chances add up to one
    return torch.where(valid, share.log(), torch.full_like(share, wall))


class Printer(nn.Module):
    """The paper's generator on our codebook: built from nothing, its head tied to the frozen tables,
    every level asked. The blocks, the feed-forward and the rotary tables are predictor's own."""

    def __init__(self, levels: list, n_codes: int, codebooks, width: int = 768, layers: int = 12,
                 heads: int = 12, ffn: str = "gelu", dropout: float = 0.1, rope_base: float = PD.ROPE_BASE,
                 log_bias: torch.Tensor | None = None):
        super().__init__()
        tabs = codebooks.detach().float() if torch.is_tensor(codebooks) else torch.stack(
            [c.detach().float() for c in codebooks])
        if tuple(tabs.shape[:2]) != (len(levels), int(n_codes)):
            raise ValueError(f"the codebook tables are {tuple(tabs.shape)}, the levels ask for {(len(levels), n_codes)}")
        if log_bias is not None and tuple(log_bias.shape) != (len(levels), int(n_codes)):
            raise ValueError(f"the bias is {tuple(log_bias.shape)}, the levels ask for {(len(levels), n_codes)}")
        self.K, self.V, self.E, self.H = len(levels), int(n_codes), int(tabs.shape[-1]), int(width)
        self.recon_proj = nn.Linear(self.E, width, bias=False)
        self.frame_proj = nn.Linear(self.E, width, bias=False)
        self.level_emb = nn.Parameter(torch.empty(self.K, width))
        self.hole_vec = nn.Parameter(torch.empty(width))
        nn.init.normal_(self.level_emb, std=0.02)
        nn.init.normal_(self.hole_vec, std=0.02)
        self.blocks = nn.ModuleList([PD.Block(width, heads, ffn, rope_base, dropout) for _ in range(layers)])
        self.final = nn.RMSNorm(width, eps=1e-6)
        self.log_temp = nn.Parameter(torch.zeros(self.K))
        self.register_buffer("log_bias", log_bias, persistent=True)   # a level's valid codes and their shares
        self.register_buffer("codebooks", tabs, persistent=False)
        self.register_buffer("code_sq", (tabs ** 2).sum(-1), persistent=False)
        self.register_buffer("d_scale", (tabs ** 2).sum(-1).mean(-1).clamp(min=1e-12), persistent=False)
        cos, sin = PD.rope_tables(max(levels), width // heads, rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def codebooks_buffers(self) -> list:
        return [self.codebooks]

    def forward(self, x_k: torch.Tensor, frame_k: torch.Tensor, hole: torch.Tensor, j: int) -> torch.Tensor:
        h = self.recon_proj(x_k.float()) + self.frame_proj(frame_k.float()) + self.level_emb[j] \
            + hole.float()[..., None] * self.hole_vec
        if h.shape[1] > self.rope_cos.shape[0]:
            raise ValueError(f"a level of {h.shape[1]} units: this generator was built for at most {self.rope_cos.shape[0]}")
        cos, sin = self.rope_cos[: h.shape[1]], self.rope_sin[: h.shape[1]]
        for block in self.blocks:
            h = block(h, cos, sin)
        return self.final(h)

    def code_logits(self, h: torch.Tensor, j: int) -> torch.Tensor:
        """The reference's tied head (`next_concept.py:9-35`), the inverse of the nearest-entry rule, and the
        level's bias: a code the codebook never assigns gets a wall (the owner, 12 Dec: only valid codes),
        and every live code starts at its own share of the level."""
        z = h @ self.recon_proj.weight
        s = (2.0 * (z @ self.codebooks[j].t()) - self.code_sq[j]) / self.d_scale[j]
        s = s * torch.exp(self.log_temp[j])
        return s if self.log_bias is None else s + self.log_bias[j]


def printer_loss(model, inputs: dict, teacher: list, weights: list[float], which, chunk: int = 16384,
                 backward_each: bool = False, scale: float = 1.0, ask_all: bool = False,
                 info: dict | None = None) -> torch.Tensor:
    """Cross-entropy on the asked units of the asked levels (1-based), a unit weighted by its level's
    weight (the paper, equation 10) times its hole share. The head is read in chunks of at most `chunk`
    units, so a fine level's logits never sit on the card at once, and only on the units that are asked:
    a clear unit adds exactly nothing, so it is not run through the head at all.

    `backward_each` is the card's way (predictor.band_loss): a level's part is sent backward at once, so
    one level's graph is alive at a time. What comes back is then a plain number, and the caller must not
    call backward on it again. `scale` multiplies every part (an update spread over micro-batches).
    `ask_all`: every unit is asked, a weight of one (the setting `asked = "all"`).
    `info`, when given, is filled with `ce` (the cross-entropy summed over the asked units, no level
    weights) and `units` (how many were asked: a unit at half share counts half. A real number, and the
    same whatever the chunk size)."""
    total = torch.zeros((), device=inputs["x"][0].device)
    ce_sum, units = 0.0, 0.0
    for k in which:
        j = k - 1
        if weights[j] <= 0:
            continue
        mask = inputs["hole"][j].reshape(-1).float()
        share_all = torch.ones_like(mask) if ask_all else mask
        keep = share_all > 0
        if not bool(keep.any()):
            continue
        h = model(inputs["x"][j], inputs["frame"][j], inputs["hole"][j], j)
        flat = h.reshape(-1, h.shape[-1])[keep]
        target, share = teacher[j].reshape(-1)[keep], share_all[keep]
        for a in range(0, flat.shape[0], int(chunk)):
            b = min(flat.shape[0], a + int(chunk))
            ce = F.cross_entropy(model.code_logits(flat[a:b], j).float(), target[a:b], reduction="none")
            part = (ce * share[a:b] * weights[j]).sum() * float(scale)
            total = total + (part.detach() if backward_each else part)
            if backward_each:
                part.backward()
            ce_sum += float((ce * share[a:b]).sum().detach())
            units += float(share[a:b].sum())                # whole: never cut at a chunk's edge
    if info is not None:
        info["ce"], info["units"] = ce_sum, units
    return total


def soft_embedding(logits: torch.Tensor, embeddings: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """The reference's soft decision (`next_concept.py:510-518`): the codebook embedding the model
    EXPECTS, probabilities times the table, instead of its best code. Hard codes are still kept for output.
    The probabilities are taken in single precision and the product is struck in the table's own kind, so the
    result is of that kind on any device, under autocast or without it."""
    if not temperature > 0:
        raise ValueError(f"soft temperature {temperature}: greater than zero")
    return (logits.float() / temperature).softmax(dim=-1).to(embeddings.dtype) @ embeddings


@torch.no_grad()
def walk(model, vq, inputs: dict, teacher: list, which, soft: bool = True, temperature: float = 1.0) -> dict:
    """Free writing, level by level, over the levels `which` (1-based, rising). In the hole the generator's
    own codes stand, everywhere else the teacher's. `soft`: inside the hole the next level is conditioned
    on the embedding the generator EXPECTS (the reference's default), else on its best code. The codes
    kept for output are always hard."""
    j0 = which[0] - 1
    z_hat, x, codes, right, units = P1.cum_latent(vq, teacher, j0), inputs["x"][j0], [], [], []
    for k in which:
        j = k - 1
        rows = inputs["hole"][j] > 0
        logits = model.code_logits(model(x, inputs["frame"][j], inputs["hole"][j], j)[rows], j)
        code = teacher[j].clone()
        code[rows] = logits.argmax(-1)
        codes.append(code)
        right.append(int(((code == teacher[j]) & rows).sum()))
        units.append(int(rows.sum()))
        embedded = vq.embeddings[j](code)
        if soft:
            # Under autocast the product comes back in half precision while the lookup stays in single (the
            # card's first smoke died here). The seam speaks the lookup's kind.
            expected = soft_embedding(logits, vq.embeddings[j].weight, temperature).to(embedded.dtype)
            embedded = embedded.masked_scatter(rows[..., None].expand_as(embedded), expected)
        z_hat, x = vq.get_next_autoregressive_input(j, z_hat, embedded)
    return {"codes": codes, "z_hat": z_hat, "x": x, "right": right, "units": units}   # x: what the level after the last would read


def carry_inputs(vq, inputs: dict, shown: list, first: int, z_hat: torch.Tensor, x) -> dict:
    """The inputs of an OWN lesson once `walk` has written the levels below `first` (1-based). The level
    `first` reads the walk's last input; every level after it reads the conditioning codes `shown` over the
    latent the walk left, which holds the generator's own codes in the hole. The loop is `page_inputs`'s own
    (p1_codes.cum_latent without its first levels). A new dictionary comes back: the frame, the holes and the
    lesson's own inputs are not touched."""
    out = {**inputs, "x": list(inputs["x"])}
    out["x"][first - 1] = x
    for k in range(first, len(inputs["x"])):
        j = k - 1
        z_hat, out["x"][k] = vq.get_next_autoregressive_input(j, z_hat, vq.embeddings[j](shown[j]))
    return out
