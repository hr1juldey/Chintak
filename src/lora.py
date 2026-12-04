"""Minimal LoRA, no `peft` dependency: rank-r adapters on the trunk's attention and MLP projections.

    W' = W + (B @ A) * alpha / r        A ~ kaiming, B = 0

B starts at zero, so an injected model is bit-identical to its base before the first step. Used by the fair
normal baseline (scripts/ar_sft.py) and served MERGED by `scripts/nib_server.py --mode trunk-sft`.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r, self.alpha = int(r), float(alpha)
        self.scale = self.alpha / self.r
        self.A = nn.Parameter(torch.empty(self.r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, self.r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        out = self.base(x)
        d = F.linear(F.linear(self.drop(x.float()), self.A), self.B) * self.scale
        return out + d.to(out.dtype)

    def delta(self) -> torch.Tensor:
        return (self.B @ self.A) * self.scale


def inject_lora(model: nn.Module, r: int = 16, alpha: float = 32, dropout: float = 0.0,
                within: str = ".layers.") -> list[LoRALinear]:
    """Wrap every targeted nn.Linear that sits under `within` (default: the transformer body only)."""
    names = [n for n, m in model.named_modules()
             if isinstance(m, nn.Linear) and within in f".{n}." and n.rsplit(".", 1)[-1] in TARGETS]
    for name in names:
        parent_name, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_name)
        setattr(parent, attr, LoRALinear(getattr(parent, attr), r, alpha, dropout))
    return [m for m in model.modules() if isinstance(m, LoRALinear)]


def lora_state_dict(model: nn.Module) -> dict:
    return {n: {"A": m.A.detach().cpu().clone(), "B": m.B.detach().cpu().clone(), "alpha": m.alpha}
            for n, m in model.named_modules() if isinstance(m, LoRALinear)}


def load_adapter(model: nn.Module, sd: dict) -> int:
    """Copy A/B into already injected adapters (training resume)."""
    n = 0
    for name, m in model.named_modules():
        if isinstance(m, LoRALinear):
            if float(sd[name]["alpha"]) != m.alpha:
                raise ValueError(f"alpha mismatch at {name}: ckpt {sd[name]['alpha']} vs model {m.alpha}")
            with torch.no_grad():
                m.A.copy_(sd[name]["A"].to(m.A))
                m.B.copy_(sd[name]["B"].to(m.B))
            n += 1
    return n


def merge_adapter(model: nn.Module, sd: dict) -> int:
    """Load A/B and fold them into the frozen base weights; the model goes back to plain nn.Linear layers.
    The base dtype is kept (bf16 in, bf16 out)."""
    n = 0
    for name, m in list(model.named_modules()):
        if not isinstance(m, LoRALinear):
            continue
        if float(sd[name]["alpha"]) != m.alpha:
            raise ValueError(f"alpha mismatch at {name}: ckpt {sd[name]['alpha']} vs model {m.alpha}")
        with torch.no_grad():
            m.A.copy_(sd[name]["A"].to(m.A))
            m.B.copy_(sd[name]["B"].to(m.B))
            w = m.base.weight
            w.copy_((w.float() + m.delta()).to(w.dtype))
        parent_name, _, attr = name.rpartition(".")
        setattr(model.get_submodule(parent_name), attr, m.base)
        n += 1
    return n
