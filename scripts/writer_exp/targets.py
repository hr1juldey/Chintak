"""Teacher codes and per-level reconstructions through the frozen codebook, on the trainer's exam path.

The exam path (scripts/codec_v2_train.py:232-259): z = model._encode_pre_quant(x); z_q = model.vq(z)[0];
h = hidden_before_head(model, z_q); argmax(output_layer(h)). The codes of that z_q are model.vq.z_to_idx(z)
(quant.py:573-632, the same loop as the forward without EMA or dropout), and model.vq.idx_to_z_q rebuilds the
sum (quant.py:712-727). check_path proves the equality numerically.

The writer's input at level i (0-indexed) is the cumulative reconstruction after level i-1 pooled at L_i
units: exactly what the reference builds for its generator (quant.py:672-710; next_concept.py:729-741). It is
built incrementally with get_next_autoregressive_input so that only one full-resolution sum is alive at a
time, and the same function serves training (true codes) and generation (the writer's own codes).
"""
from __future__ import annotations

import torch

from scripts.codec_v2_train import hidden_before_head

READOUT_CHUNK = 1024      # 1024 x 151,936 x 4 bytes = 0.62 GB per chunk


@torch.no_grad()
def teacher_codes(model, pages: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(idx [B, sum(L)] int64, z [B, ctx, E]) through _encode_pre_quant and z_to_idx. Eval mode, no grad."""
    was = model.training
    model.eval()
    z = model._encode_pre_quant(pages)
    idx = model.vq.z_to_idx(z)
    model.train(was)
    return idx, z


def split_codes(idx: torch.Tensor, levels: list) -> list[torch.Tensor]:
    out, o = [], 0
    for L in levels:
        out.append(idx[:, o:o + L])
        o += L
    return out


@torch.no_grad()
def level_inputs_from_codes(vq, codes: list[torch.Tensor], levels: list) -> list[torch.Tensor]:
    """For every level i: [B, L_i, E], the sum of the codes of levels 0..i-1 pooled at L_i (zeros for i = 0).
    The reference's generator loop: z_hat, x = vq.get_next_autoregressive_input(i, z_hat, embeddings[i](codes[i]))
    (quant.py:698-710)."""
    B, E, dev = codes[0].shape[0], vq.embed_dim, codes[0].device
    z_hat = torch.zeros(B, levels[-1], E, device=dev)
    out = [torch.zeros(B, levels[0], E, device=dev)]
    for i in range(len(levels) - 1):
        z_hat, x = vq.get_next_autoregressive_input(i, z_hat, vq.embeddings[i](codes[i]))
        out.append(x)
    return out


@torch.no_grad()
def codes_to_z_q(vq, codes: list[torch.Tensor], levels: list) -> torch.Tensor:
    """[B, ctx, E]: the full sum of all levels of a code sequence (idx_to_z_q, quant.py:712-727, in pieces)."""
    B, E, dev = codes[0].shape[0], vq.embed_dim, codes[0].device
    z_hat = torch.zeros(B, levels[-1], E, device=dev)
    for i in range(len(levels)):
        z_hat, _ = vq.get_next_autoregressive_input(i, z_hat, vq.embeddings[i](codes[i]))
    return z_hat


@torch.no_grad()
def readout_tokens(model, z_q: torch.Tensor, chunk: int = READOUT_CHUNK, return_prob: bool = False):
    """[B, ctx] the dictionary's readout: hidden_before_head then output_layer, argmax, in chunks
    (codec_v2_train.py:92-103, 243-245). With return_prob also [B, ctx]: the dictionary's probability of its own
    token (softmax over the vocabulary), its confidence, for the repair loop's second rule."""
    h = hidden_before_head(model, z_q).reshape(-1, z_q.shape[-1])
    ol = model.decoder.output_layer
    toks, probs = [], []
    for j in range(0, h.shape[0], chunk):
        lg = ol(h[j:j + chunk]).float()
        t = lg.argmax(-1)
        toks.append(t)
        if return_prob:
            probs.append(torch.softmax(lg, -1).gather(1, t[:, None]).squeeze(1))
    out = torch.cat(toks).view(z_q.shape[0], -1)
    return (out, torch.cat(probs).view(z_q.shape[0], -1)) if return_prob else out


@torch.no_grad()
def tokens_right(pred: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    """[B, ctx] bool, token by token."""
    return pred[:, :truth.shape[1]] == truth[:, :pred.shape[1]]


def summarize_right(eq: torch.Tensor) -> dict:
    """Percent tokens right and percent pages exact from a [B, ctx] bool."""
    return {"tokens_right": 100.0 * float(eq.float().mean()) if eq.numel() else 0.0,
            "pages_exact": int(eq.all(1).sum()), "pages": int(eq.shape[0])}


@torch.no_grad()
def check_path(model, pages: torch.Tensor) -> float:
    """max |idx_to_z_q(z_to_idx(z)) - vq(z)[0]| over the batch, in eval mode: 0 up to float rounding proves the
    codes W1 trains on are the codes the exam's z_q was built from."""
    was = model.training
    model.eval()
    z = model._encode_pre_quant(pages)
    a = model.vq(z)[0]
    b = model.vq.idx_to_z_q(model.vq.z_to_idx(z))
    model.train(was)
    return float((a - b).abs().max())
