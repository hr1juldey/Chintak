"""Action <-> four levels, conversation rendering, plan corruption.

Train and serve use render_context IDENTICALLY (consistency law): the nib never sees a
context at serving time that was rendered differently from training.

Levels: 1 tool (read/write/edit/bash/stop), 2 path, 3 oldText (edit anchor), 4 text
(newText / write content / bash command). Each level ends with END in the action sequence.
"""
from __future__ import annotations

import json
import random

import torch

TOOLS = ["read", "write", "edit", "bash", "stop"]   # level-1 classes; stop = no tool call
END = "<|im_end|>"                                    # end-of-level marker


def action_to_levels(call: dict | None) -> dict:
    if not call:
        return {"tool": "stop", "path": "", "old": "", "new": ""}
    name, a = call.get("name"), call.get("arguments") or {}
    if name == "edit":
        edits = a.get("edits") or []
        e = edits[0] if edits else {}
        return {"tool": "edit", "path": str(a.get("path", "")),
                "old": str(e.get("oldText", "")), "new": str(e.get("newText", ""))}
    if name == "write":
        return {"tool": "write", "path": str(a.get("path", "")), "old": "", "new": str(a.get("content", ""))}
    if name == "bash":
        return {"tool": "bash", "path": "", "old": "", "new": str(a.get("command", ""))}
    if name == "read":
        return {"tool": "read", "path": str(a.get("path", "")), "old": "", "new": ""}
    return {"tool": "stop", "path": "", "old": "", "new": ""}


def levels_to_tool_call(lv: dict) -> dict | None:
    if lv["tool"] == "stop":
        return None
    if lv["tool"] == "edit":
        return {"name": "edit", "arguments": {"path": lv["path"],
                "edits": [{"oldText": lv["old"], "newText": lv["new"]}]}}
    if lv["tool"] == "write":
        return {"name": "write", "arguments": {"path": lv["path"], "content": lv["new"]}}
    if lv["tool"] == "bash":
        return {"name": "bash", "arguments": {"command": lv["new"]}}
    return {"name": "read", "arguments": {"path": lv["path"]}}


def _call_text(call: dict) -> str:
    return "<tool_call>\n" + json.dumps({"name": call["name"], "arguments": call["arguments"]},
                                         ensure_ascii=False) + "\n</tool_call>"


def render_context(system: str, task: str, turns: list[dict], max_chars: int = 60_000,
                   max_out_chars: int = 4000) -> str:
    """Qwen2.5-Coder chat conventions. Oldest turns are dropped first; system + task always kept.

    turns = [{"call": {...} | None, "id": str, "out": str}, ...] in order.
    """
    head = f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{task}<|im_end|>\n"
    blocks = []
    for t in turns:
        c = t.get("call")
        a = f"<|im_start|>assistant\n{_call_text(c)}<|im_end|>\n" if c else ""
        o = (t.get("out") or "")[:max_out_chars]
        blocks.append(a + f"<|im_start|>user\n<tool_response>\n{o}\n</tool_response><|im_end|>\n")
    body = "".join(blocks)
    while len(head) + len(body) > max_chars and blocks:   # drop OLDEST turns
        blocks.pop(0)
        body = "".join(blocks)
    return head + body + "<|im_start|>assistant\n"


def corrupt_plan(ids: torch.Tensor, level_ids: torch.Tensor, rate: float | None = None,
                 vocab: int = 151936) -> torch.Tensor:
    """NCM conditioning corruption on the INPUT tokens: positions of levels >= 2 are replaced by
    uniform vocab ids with probability r (r ~ U(0,1) per call when rate is None). Level 1 is never
    touched; targets live in a separate tensor and are never touched."""
    out = ids.clone()
    r = random.random() if rate is None else rate
    if r <= 0:
        return out
    mask = (level_ids >= 2) & (torch.rand_like(ids.float()) < r)
    if mask.any():
        out[mask] = torch.randint(0, vocab, (int(mask.sum()),), dtype=ids.dtype)
    return out
