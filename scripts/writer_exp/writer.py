"""The writer: a head on the frozen body's features that authors codes level by level (design section 4).

Per level i (L = L_i units): x_i = pool(ctx_proj(L2(feats)), L) + recon_proj(recon_i) + pos[0..L-1] + lvl[i]
-> a shared trunk of pre-norm blocks with full attention inside the level -> ln_f -> a head tied to the
codebook vectors of that level, the reference's distance form (next_concept.py:9-34): proj to the codebook
width, (2 z.E - ||E||^2) / d_scale, times a learned scale, plus a per-level bias.

Also here: the loss (cross-entropy at every level, mean over units, with the span-restricted figures), the
generation loop (argmax codes, feeding the writer's own codes back through the codebook), and the optimizers:
AdamW, or Muon (G5 hook) for the trunk and projection matrices with AdamW for everything else.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint


def pool_context(x: torch.Tensor, pad: torch.Tensor, L: int) -> torch.Tensor:
    """[B, T, d] -> [B, L, d]: each sample's valid prefix (right padding) pooled by area interpolation, the
    codebook's own pooling (quant.py:399). Unit j covers the same token range as code unit j."""
    out = []
    for b in range(x.shape[0]):
        n = int((~pad[b]).sum())
        if n == 0:
            out.append(x.new_zeros(1, L, x.shape[-1]))
        elif n == L:
            out.append(x[b:b + 1, :n])
        else:
            out.append(F.interpolate(x[b:b + 1, :n].transpose(1, 2), size=(L,), mode="area").transpose(1, 2))
    return torch.cat(out, 0)


class Block(nn.Module):
    """Pre-norm: LayerNorm, attention over every unit of the level (no mask), residual; LayerNorm, 4x GELU MLP,
    residual (next_concept.py:207-211; the reference's mask makes a level see only itself, :279)."""

    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.ln_1, self.ln_2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.fc, self.fc2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
        self.drop = nn.Dropout(dropout)
        self.n_head = heads

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, d = x.shape
        q, k, v = self.qkv(self.ln_1(x)).chunk(3, -1)
        h = self.n_head
        q, k, v = (t.view(B, T, h, d // h).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v)
        x = x + self.drop(self.proj(y.transpose(1, 2).reshape(B, T, d)))
        x = x + self.drop(self.fc2(F.gelu(self.fc(self.ln_2(x)))))
        return x


class TiedHead(nn.Module):
    """The reference's _TiedCodebookHead (next_concept.py:9-34) with a per-level bias. E is a frozen copy of
    the codebook's vectors for this level (quant.py:294-296)."""

    def __init__(self, d: int, codebook: torch.Tensor):
        super().__init__()
        V, Ec = codebook.shape
        self.proj = nn.Linear(d, Ec, bias=False)
        self.register_buffer("E", codebook.detach().float().clone(), persistent=False)
        self.register_buffer("E_sq", (codebook.detach().float() ** 2).sum(-1), persistent=False)
        self.register_buffer("d_scale", (codebook.detach().float() ** 2).sum(-1).mean().clamp(min=1e-12), persistent=False)
        self.log_inv_T = nn.Parameter(torch.zeros(()))
        self.bias = nn.Parameter(torch.zeros(V))
        self.out_features = V

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.proj(x)
        s = (2.0 * (z @ self.E.t()) - self.E_sq) / self.d_scale
        return s * torch.exp(self.log_inv_T) + self.bias


class Writer(nn.Module):
    def __init__(self, ctx_dim: int, codebooks: list[torch.Tensor], levels: list, d: int = 768, layers: int = 12,
                 heads: int = 12, dropout: float = 0.1, ckpt_from: int = 256):
        super().__init__()
        self.levels = [int(L) for L in levels]
        self.K, self.E_c, self.d = len(self.levels), codebooks[0].shape[1], d
        self.ctx_proj = nn.Linear(ctx_dim, d, bias=False)
        self.recon_proj = nn.Linear(self.E_c, d, bias=False)
        self.pos = nn.Embedding(max(self.levels), d)
        self.lvl = nn.Embedding(self.K, d)
        self.blocks = nn.ModuleList([Block(d, heads, dropout) for _ in range(layers)])
        self.ln_f = nn.LayerNorm(d)
        self.heads = nn.ModuleList([TiedHead(d, cb) for cb in codebooks])
        self.ckpt_from = int(ckpt_from)
        self.apply(self._init)
        for n, p in self.named_parameters():                      # the reference's scaled output projections
            if n.endswith("proj.weight") and n.startswith("blocks."):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * layers))

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def trunk(self, x: torch.Tensor) -> torch.Tensor:
        for b in self.blocks:
            x = b(x)
        return self.ln_f(x)

    def level_input(self, feats: torch.Tensor | None, pad: torch.Tensor | None, recon: torch.Tensor, i: int) -> torch.Tensor:
        L = self.levels[i]
        x = self.recon_proj(recon) + self.pos(torch.arange(L, device=recon.device)) + self.lvl.weight[i]
        if feats is not None:
            x = x + pool_context(self.ctx_proj(F.normalize(feats, dim=-1)), pad, L)
        return x

    def logits(self, feats, pad, recon: torch.Tensor, i: int) -> torch.Tensor:
        """[B, L_i, V]: the level's code logits. The trunk is checkpointed for big levels in training."""
        x = self.level_input(feats, pad, recon, i)
        if self.training and self.ckpt_from and self.levels[i] >= self.ckpt_from:
            h = checkpoint(self.trunk, x, use_reentrant=False)
        else:
            h = self.trunk(x)
        return self.heads[i](h)

    def forward(self, feats, pad, inputs: list[torch.Tensor]) -> list[torch.Tensor]:
        """Teacher-forced pass over all levels: inputs[i] [B, L_i, E_c] -> logits [B, L_i, V] for every level."""
        return [self.logits(feats, pad, inputs[i], i) for i in range(self.K)]

    @torch.no_grad()
    def generate(self, feats, pad, vq, batch_size: int | None = None) -> list[torch.Tensor]:
        """Argmax codes level by level, the writer's own codes fed back through the codebook
        (get_next_autoregressive_input, quant.py:698-710; next_concept.py:729-741). batch_size is needed
        when there are no context features (the none arm)."""
        B = int(batch_size) if batch_size else feats.shape[0]
        dev = next(self.parameters()).device
        z_hat = torch.zeros(B, self.levels[-1], self.E_c, device=dev)
        x = torch.zeros(B, self.levels[0], self.E_c, device=dev)
        codes = []
        for i in range(self.K):
            c = self.logits(feats, pad, x, i).argmax(-1)
            codes.append(c)
            if i < self.K - 1:
                z_hat, x = vq.get_next_autoregressive_input(i, z_hat, vq.embeddings[i](c))
        return codes

    def trainable(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]


# ---- loss --------------------------------------------------------------------------------------

def writer_loss(logits: list[torch.Tensor], codes: list[torch.Tensor], mask: torch.Tensor | None = None) -> dict:
    """Cross-entropy at every level. loss_all: sum over all units / their count (equal weight per code).
    With a [B, sum(L)] bool mask (the span arm): loss_span, acc_span over the True units only, and
    acc_all over everything. Per level: ce and top-1 (over all units of the level)."""
    B = codes[0].shape[0]
    V = logits[0].shape[-1]
    tot, cnt, s_tot, s_cnt, c_all, c_cnt, c_sp, s_cnt2 = 0.0, 0, 0.0, 0, 0, 0, 0, 0
    per_ce, per_acc, o = [], [], 0
    for lg, tg in zip(logits, codes):
        L = tg.shape[1]
        ce = F.cross_entropy(lg.float().reshape(-1, V), tg.reshape(-1), reduction="none").view(B, L)
        ok = (lg.argmax(-1) == tg)
        tot, cnt = tot + ce.sum(), cnt + ce.numel()
        c_all, c_cnt = c_all + ok.sum(), c_cnt + ok.numel()
        per_ce.append(float(ce.detach().mean()))
        per_acc.append(float(ok.float().mean()))
        if mask is not None:
            m = mask[:, o:o + L]
            s_tot, s_cnt = s_tot + (ce * m).sum(), s_cnt + int(m.sum())
            c_sp, s_cnt2 = c_sp + (ok & m).sum(), s_cnt2 + int(m.sum())
        o += L
    out = {"loss_all": tot / max(cnt, 1), "acc_all": float(c_all) / max(c_cnt, 1),
           "per_level_ce": per_ce, "per_level_acc": per_acc, "units": cnt}
    if mask is not None:
        out["loss_span"] = (s_tot / max(s_cnt, 1)).detach() if s_cnt else None   # reporting only: the trained loss is loss_all
        out["acc_span"] = float(c_sp) / s_cnt2 if s_cnt2 else None
        out["span_units"] = s_cnt
    else:
        out["loss_span"] = out["acc_span"] = None
        out["span_units"] = 0
    return out


# ---- optimizers --------------------------------------------------------------------------------

class Muon(torch.optim.Optimizer):
    """Muon for 2-D parameters only (G5 hook, about 40 lines, no new dependency): momentum 0.95 with Nesterov,
    the momentum orthogonalised by Newton-Schulz (5 steps, the standard constants 3.4445, -4.7750, 2.0315),
    the update scaled by sqrt(max(1, rows / cols)) so a tall matrix keeps its RMS, weight decay as AdamW's.
    A parameter with another number of dimensions raises: those go to AdamW."""

    def __init__(self, params, lr: float = 0.02, momentum: float = 0.95, nesterov: bool = True, ns_steps: int = 5,
                 weight_decay: float = 0.0):
        super().__init__(list(params), dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps,
                                            weight_decay=weight_decay))

    @staticmethod
    def orthogonalize(g: torch.Tensor, steps: int) -> torch.Tensor:
        a, b, c = 3.4445, -4.7750, 2.0315
        u = g.float()
        u = u / (u.norm() + 1e-7)
        transposed = u.size(0) > u.size(1)
        if transposed:
            u = u.T
        for _ in range(steps):
            A = u @ u.T
            B = b * A + c * (A @ A)
            u = a * u + B @ u
        return u.T if transposed else u

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.ndim != 2:
                    raise TypeError(f"Muon takes 2-D parameters only, got shape {tuple(p.shape)}")
                st = self.state[p]
                if "mom" not in st:
                    st["mom"] = torch.zeros_like(p)
                st["mom"].mul_(group["momentum"]).add_(p.grad)
                u = p.grad + group["momentum"] * st["mom"] if group["nesterov"] else st["mom"]
                u = self.orthogonalize(u.view(u.size(0), -1), group["ns_steps"])
                u = u * max(1.0, p.size(0) / p.size(1)) ** 0.5
                if group["weight_decay"]:
                    p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(u.to(p.dtype), alpha=-group["lr"])
        return loss


MUON_PREFIXES = ("blocks.", "ctx_proj.", "recon_proj.")     # hidden matrices: Muon; embeddings, heads, norms: AdamW


class Optimizers:
    """AdamW for everything, or (G5) Muon for the trunk and the two context projections and AdamW for the rest.
    Weight decay 0.1 on parameters of 2 or more dimensions, 0 on the rest (codec_v2_train.py:331-337)."""

    def __init__(self, writer: nn.Module, kind: str, lr: float, wd: float, betas=(0.9, 0.95), muon_lr: float | None = None,
                 momentum: float = 0.95):
        if kind not in ("adamw", "muon"):
            raise ValueError(f"optimizer must be adamw or muon, got {kind!r}")
        self.kind, self.lr, self.muon_lr = kind, float(lr), float(muon_lr if muon_lr is not None else lr)
        muon_p, adam_p = [], []
        for n, p in writer.named_parameters():
            if not p.requires_grad:
                continue
            if kind == "muon" and p.ndim == 2 and n.startswith(MUON_PREFIXES):
                muon_p.append(p)
            else:
                adam_p.append(p)
        two = [p for p in adam_p if p.ndim >= 2]
        rest = [p for p in adam_p if p.ndim < 2]
        self.adam = torch.optim.AdamW([{"params": two, "weight_decay": wd}, {"params": rest, "weight_decay": 0.0}],
                                      lr=lr, betas=betas)
        self.muon = Muon(muon_p, lr=self.muon_lr, weight_decay=wd, momentum=momentum) if muon_p else None
        self.n_muon, self.n_adam = len(muon_p), len(adam_p)

    def params(self) -> list[nn.Parameter]:
        ps = [p for g in self.adam.param_groups for p in g["params"]]
        return ps + [p for g in self.muon.param_groups for p in g["params"]] if self.muon else ps

    def zero_grad(self) -> None:
        self.adam.zero_grad(set_to_none=True)
        if self.muon:
            self.muon.zero_grad(set_to_none=True)

    def step(self) -> None:
        if self.muon:
            self.muon.step()
        self.adam.step()

    def set_lr(self, lr: float, muon_lr: float | None = None) -> None:
        for g in self.adam.param_groups:
            g["lr"] = lr
        if self.muon:
            for g in self.muon.param_groups:
                g["lr"] = muon_lr if muon_lr is not None else lr

    def state_dict(self) -> dict:
        return {"adam": self.adam.state_dict(), "muon": self.muon.state_dict() if self.muon else None}

    def load_state_dict(self, s: dict) -> None:
        self.adam.load_state_dict(s["adam"])
        if self.muon and s.get("muon"):
            self.muon.load_state_dict(s["muon"])


def lr_at(step: int, warmup: int, peak: float, floor: float, total: int) -> float:
    """Linear warm-up to peak, then cosine to floor over the run (END_PRODUCT_PATH.md section 6.5)."""
    if step < warmup:
        return peak * (step + 1) / max(warmup, 1)
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return floor + 0.5 * (peak - floor) * (1 + math.cos(math.pi * p))
