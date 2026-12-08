"""Stage 5 of the proposal (NEXT_ARCHITECTURE_PROPOSAL.md sections 0-3 and 9): the body itself is the writer.

One state width wherever a transformer lives: the body's. The codebook's width is touched only by recon_proj,
one matrix read from both sides (section 9): Linear E -> H at the input, its transpose H -> E at the code head.
New weights: recon_proj 0.59M, level embedding 48 x H 0.074M, a bias and a log-temperature a level: 0.86M.

Per page and span (section 3, step 4): the context (the page with the span marked by the body's own FIM
markers) is read once, its K/V kept. For k = 1..48 the units of level k that cover the span are AUTHORED:
their input is recon_proj(x_k) + level_k, where x_k is the cumulative reconstruction after level k-1 pooled
at L_k units (exactly what the reference builds for its generator, quant.py get_next_autoregressive_input;
targets.level_inputs_from_codes). RoPE position = context length + the first token the unit covers.
Attention: all context, bidirectional inside the level (a 4D mask; transformers 5 returns a 4D mask as-is).
One body pass a level; the cache is cropped back after every pass. Output a unit: code logits over the
codebook's vectors of that level in the reference's distance form, (2 z E^T - ||E||^2) / d_scale, times a
learned temperature, plus a bias. Given units (outside the span) are never passed through the body.

Training is teacher forced (the inputs come from the dictionary's own codes), the loss is cross-entropy on
the authored units at every level. Free decoding feeds the writer's own codes forward through the
quantizer's loop. The body is frozen; gradients reach the new weights through the body's activations, so
the body runs under its gradient checkpointing.

Mechanics proven on transformers 5.24.1 with a tiny Qwen2 (tests/test_body_writer.py): a unit pass with
the cached context and the 4D mask equals the matching rows of one full pass; the cache length is
unchanged after a pass; the body's parameters receive no gradient.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from scripts.writer_exp import data as DT
from scripts.writer_exp import targets as TG


class BodyWriter(nn.Module):
    """recon_proj (E -> H, no bias) read from both sides, a level embedding a level, a bias and a log
    temperature a level, and the frozen codebook vectors as buffers."""

    def __init__(self, body_width: int, codebooks: list[torch.Tensor], middle_row: torch.Tensor):
        super().__init__()
        self.K = len(codebooks)
        self.E = int(codebooks[0].shape[1])
        self.V = int(codebooks[0].shape[0])
        self.H = int(body_width)
        self.recon_proj = nn.Linear(self.E, self.H, bias=False)
        self.level_emb = nn.Parameter(middle_row.detach().float().clone().repeat(self.K, 1))   # [K, H]
        self.bias = nn.Parameter(torch.zeros(self.K, self.V))
        self.log_temp = nn.Parameter(torch.zeros(self.K))
        tabs = torch.stack([cb.detach().float() for cb in codebooks])                          # [K, V, E]
        self.register_buffer("codebooks", tabs, persistent=False)
        self.register_buffer("code_sq", (tabs ** 2).sum(-1), persistent=False)                  # [K, V]
        self.register_buffer("d_scale", (tabs ** 2).sum(-1).mean(-1).clamp(min=1e-12), persistent=False)  # [K]
        for p in self.parameters():
            p.data = p.data.float()

    @classmethod
    def from_release(cls, release, middle_row: torch.Tensor) -> "BodyWriter":
        """codebooks = the release's own tables, vq.embeddings[i].weight (quant.py:294-296)."""
        vq = release.model.vq
        tabs = [vq.embeddings[i].weight for i in range(len(vq.levels))]
        width = int(middle_row.shape[-1])
        return cls(width, tabs, middle_row)

    def new_parameters(self) -> list[nn.Parameter]:
        return [self.recon_proj.weight, self.level_emb, self.bias, self.log_temp]

    def unit_embeds(self, x_k: torch.Tensor, k: int) -> torch.Tensor:
        """[B, L, E] -> [B, L, H]: the IN projection plus the level's row."""
        return self.recon_proj(x_k) + self.level_emb[k]

    def code_logits(self, h: torch.Tensor, k: int) -> torch.Tensor:
        """[B, L, H] -> [B, L, V]: the OUT projection is recon_proj's transpose; the distance form of the
        reference's tied head (next_concept.py:9-34), a temperature and a bias a level."""
        z = h @ self.recon_proj.weight                                                         # [B, L, E]
        s = (2.0 * (z @ self.codebooks[k].t()) - self.code_sq[k]) / self.d_scale[k]
        return s * torch.exp(self.log_temp[k]) + self.bias[k]


def context_cache(base, ctx_ids: torch.Tensor, pad: torch.Tensor):
    """The context pass, no gradient, K/V for every layer (transformers 5 DynamicCache)."""
    with torch.no_grad():
        out = base(input_ids=ctx_ids, attention_mask=(~pad).long(), use_cache=True)
    return out.past_key_values


def level_pass(base, kv, ctx_len: torch.Tensor, ctx_valid: torch.Tensor, embeds: torch.Tensor,
               first: torch.Tensor) -> torch.Tensor:
    """One body pass over the units of one level.

    base: the body's base model (no output layer). kv: the context's cache, cropped back before return.
    ctx_len [B]: each sample's context length; ctx_valid [B, T]: its valid positions (right padding).
    embeds [B, L, H]: the unit tokens; first [L]: the first page token each unit covers.
    Returns the final hidden state [B, L, H] with gradient. Mask: [B, 1, L, T + L], the context columns
    where valid, every unit column (bidirectional inside the level)."""
    B, L, T = embeds.shape[0], embeds.shape[1], ctx_valid.shape[1]
    mask = torch.ones((B, 1, L, T + L), dtype=torch.bool, device=embeds.device)
    mask[..., :T] = ctx_valid[:, None, None, :].to(embeds.device)
    position_ids = ctx_len.to(embeds.device)[:, None] + first.to(embeds.device)[None, :]   # first comes from the CPU tables
    n0 = kv.get_seq_length()
    h = base(inputs_embeds=embeds, past_key_values=kv, attention_mask=mask, position_ids=position_ids,
             use_cache=False).last_hidden_state
    # transformers 5: crop(-n) removes n tokens (a positive n raises). Under no_grad: the pass appends the new keys
    # (which carry this level's graph) to the cache, and a cache with a graph would pull the previous level's freed
    # nodes into the next pass's backward ("backward through the graph a second time").
    with torch.no_grad():
        kv.crop(-(kv.get_seq_length() - n0))
    if kv.get_seq_length() != n0:
        raise RuntimeError(f"the context cache is {kv.get_seq_length()} long after the pass, the context is {n0}")
    return h


def authored_masks(span: DT.Span, levels: list, page_len: int) -> list[torch.Tensor]:
    """Per level, [L_k] bool: the units whose token range meets the span (data.unit_overlaps)."""
    return [m[0] for m in TG.split_codes(DT.unit_overlaps(span, levels, page_len)[None], levels)]


def first_tokens(levels: list, page_len: int) -> list[torch.Tensor]:
    """Per level, [L_k]: the first page token each unit covers, floor(j * page_len / L_k)."""
    return [(torch.arange(L) * page_len) // L for L in levels]


def page_loss(writer: BodyWriter, base, kv, ctx_len: torch.Tensor, ctx_valid: torch.Tensor,
              level_inputs: list[torch.Tensor], teacher: list[torch.Tensor], authored: list[torch.Tensor],
              firsts: list[torch.Tensor], backward_each: bool = False) -> tuple[torch.Tensor, dict]:
    """Cross-entropy on the authored units at every level, summed; the mean per unit is the caller's.

    level_inputs[k] [B, L_k, E]: the writer's input at level k (targets.level_inputs_from_codes).
    teacher[k] [B, L_k]: the dictionary's own codes. authored[k] [L_k]: which units the writer authors.
    backward_each: backpropagate every level's share of the per-unit loss as soon as it is computed, so only one
    level pass's activations live at a time (the gradient of the sum is the sum of the gradients); the returned
    total is then a detached float tensor and the caller must not call backward on it.
    Returns (loss summed over authored units, {units, right})."""
    B = level_inputs[0].shape[0]
    units = B * sum(int(a.sum()) for a in authored)
    if units == 0:
        raise ValueError("no authored unit in any level")
    total = torch.zeros((), device=level_inputs[0].device)
    right = 0
    level_right, level_units = [], []            # per level, for the training log: where the writer learns first
    for k in range(writer.K):
        a = authored[k]
        level_units.append(int(a.sum()))
        if not bool(a.any()):
            level_right.append(0)
            continue
        embeds = writer.unit_embeds(level_inputs[k][:, a], k)
        h = level_pass(base, kv, ctx_len, ctx_valid, embeds, firsts[k][a])
        logits = writer.code_logits(h, k)
        tgt = teacher[k][:, a]
        ce = F.cross_entropy(logits.reshape(-1, writer.V), tgt.reshape(-1), reduction="sum")
        if backward_each:
            (ce / units).backward()
            total = total + ce.detach()
        else:
            total = total + ce
        hit = int((logits.argmax(-1) == tgt).sum())
        right += hit
        level_right.append(hit)
    return total, {"units": units, "right": right, "level_right": level_right, "level_units": level_units}


@torch.no_grad()
def free_codes(writer: BodyWriter, base, kv, ctx_len: torch.Tensor, ctx_valid: torch.Tensor, vq,
               teacher: list[torch.Tensor], authored: list[torch.Tensor], firsts: list[torch.Tensor],
               levels: list) -> tuple[list[torch.Tensor], torch.Tensor]:
    """The writer's own codes on the authored units, the dictionary's elsewhere, fed forward through the
    quantizer's loop exactly as generation would (get_next_autoregressive_input). Returns the codes a level
    and the cumulative reconstruction after the last level (the readout's input)."""
    writer.eval()
    B, E, dev = teacher[0].shape[0], vq.embed_dim, teacher[0].device
    z_hat = torch.zeros(B, levels[-1], E, device=dev)
    codes = []
    for k in range(writer.K):
        x_k = (torch.zeros(B, levels[0], E, device=dev) if k == 0
               else F.interpolate(z_hat.transpose(-1, -2), size=(levels[k],), mode="area").transpose(-1, -2))
        a = authored[k]
        own = teacher[k].clone()
        if bool(a.any()):
            h = level_pass(base, kv, ctx_len, ctx_valid, writer.unit_embeds(x_k[:, a], k), firsts[k][a])
            own[:, a] = writer.code_logits(h, k).argmax(-1)
        codes.append(own)
        z_hat, _ = vq.get_next_autoregressive_input(k, z_hat, vq.embeddings[k](own))
    return codes, z_hat


def z_q_of(vq, codes: list[torch.Tensor], levels: list) -> torch.Tensor:
    return TG.codes_to_z_q(vq, codes, levels)
