"""The printer: the Next Concept Modeling paper's generator on our codebook, and its pure parts.
docs/design/PRINTER_AGAINST_THE_PAPER_2026-12-12.md says what was missing and where each rule comes
from. Nothing here writes a file, reads a clock, or draws outside the generator it is given."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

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
