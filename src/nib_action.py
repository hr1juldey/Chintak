"""Action tokenisation for the nib: structured four-level target sequence and shifted inputs.

targets = [L1 tokens END][L2 tokens END][L3 tokens END][L4 tokens END]
inputs  = [END] + targets[:-1]                       (F17: no target token at its own input position)
Corruption (NCM conditioning) applies to the INPUT tokens of levels >= 2 only, see nib_levels.corrupt_plan.
"""
from __future__ import annotations

import torch

from src.nib_levels import action_to_levels, corrupt_plan

END_ID = 151660            # <|fim_middle|>: the nib's own end-of-level marker. NOT <|im_end|> (151645): in the
                           # BASE trunk's table <|im_end|> has cosine 1.000 with thousands of untrained tokens
                           # (chat specials, Thai), so a tied head can never rank it first uniquely. Measured
                           # 2026-12-04: max cosine of <|fim_middle|> to any other token = 0.434.
CHAT_END_ID = 151645       # <|im_end|>: the trunk's chat terminator (context rendering, control arm only)
MAX_ACTION = 1024


def encode_action(lv: dict, tok, max_action: int = MAX_ACTION) -> tuple[torch.Tensor, torch.Tensor]:
    seq: list[int] = []
    lvls: list[int] = []
    for k, s in enumerate([lv["tool"], lv["path"], lv["old"], lv["new"]], start=1):
        ids = tok.encode(s, add_special_tokens=False) if s else []
        seq += ids + [END_ID]
        lvls += [k] * (len(ids) + 1)
    if len(seq) > max_action:                     # trim the longest levels, keep the four ENDs intact
        over = len(seq) - max_action
        keep = [True] * len(seq)
        for k in (4, 3, 2):
            body = [i for i, l in enumerate(lvls) if l == k and seq[i] != END_ID]
            for i in body[:over]:
                keep[i] = False
                over -= 1
                if over == 0:
                    break
            if over == 0:
                break
        seq = [s for s, kp in zip(seq, keep) if kp]
        lvls = [l for l, kp in zip(lvls, keep) if kp]
    return torch.tensor(seq, dtype=torch.long), torch.tensor(lvls, dtype=torch.long)


def make_inputs(targets: torch.Tensor, level_ids: torch.Tensor, end_id: int = END_ID,
                rate: float | None = None) -> torch.Tensor:
    """Shift right with END as BOS, then corrupt the plan tokens (levels >= 2). Padding (-100) becomes END."""
    inp = torch.full_like(targets, end_id)
    prev = torch.where(targets[:, :-1] == -100, torch.full_like(targets[:, :-1], end_id), targets[:, :-1])
    inp[:, 1:] = prev
    return corrupt_plan(inp, level_ids, rate=rate)
