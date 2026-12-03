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
SEP = "\n<<<<<<< NIB >>>>>>>\n"                        # joins multiple edits inside one level string


def action_to_levels(call: dict | None) -> dict:
    if not call:
        return {"tool": "stop", "path": "", "old": "", "new": ""}
    name, a = call.get("name"), call.get("arguments") or {}
    if name == "edit":
        edits = a.get("edits") or []
        path = str(a.get("path") or (edits[0].get("path", "") if edits else ""))
        return {"tool": "edit", "path": path,
                "old": SEP.join(str(e.get("oldText", "")) for e in edits),
                "new": SEP.join(str(e.get("newText", "")) for e in edits)}
    if name == "write":
        return {"tool": "write", "path": str(a.get("path", "")), "old": "", "new": str(a.get("content", ""))}
    if name == "bash":
        t = a.get("timeout")
        return {"tool": "bash", "path": "", "old": str(t) if t is not None else "", "new": str(a.get("command", ""))}
    if name == "read":
        opts = ";".join(f"{k}={a[k]}" for k in ("offset", "limit") if k in a)
        return {"tool": "read", "path": str(a.get("path", "")), "old": "", "new": opts}
    return {"tool": "stop", "path": "", "old": "", "new": ""}


def levels_to_tool_call(lv: dict) -> dict | None:
    if lv["tool"] == "stop":
        return None
    if lv["tool"] == "edit":
        olds, news = lv["old"].split(SEP), lv["new"].split(SEP)
        edits = [{"oldText": o, "newText": n} for o, n in zip(olds, news)] or [{"oldText": "", "newText": ""}]
        return {"name": "edit", "arguments": {"path": lv["path"], "edits": edits}}
    if lv["tool"] == "write":
        return {"name": "write", "arguments": {"path": lv["path"], "content": lv["new"]}}
    if lv["tool"] == "bash":
        args = {"command": lv["new"]}
        if lv["old"]:
            args["timeout"] = int(float(lv["old"]))
        return {"name": "bash", "arguments": args}
    args = {"path": lv["path"]}
    for kv in filter(None, lv["new"].split(";")):
        k, v = kv.split("=", 1)
        args[k] = int(float(v))
    return {"name": "read", "arguments": args}


def calls_equivalent(orig: dict | None, back: dict | None) -> bool:
    """Semantic equality for the parse gate. The grammar canonicalises on purpose (per-edit paths
    move to the top level; a null top-level path is dropped), so literal dict equality would
    reject actions the four levels carry without loss."""
    if orig == back:
        return True
    if not isinstance(orig, dict) or not isinstance(back, dict) or orig.get("name") != back.get("name"):
        return False
    oa, ba = orig.get("arguments") or {}, back.get("arguments") or {}
    if orig.get("name") != "edit":
        return oa == ba
    oe, be = oa.get("edits") or [], ba.get("edits") or []
    if len(oe) != len(be):
        return False
    paths = {e.get("path") for e in oe if e.get("path")}
    top = oa.get("path") or (paths.pop() if len(paths) == 1 else None)
    if not top or top != ba.get("path") or (oa.get("path") and paths and paths != {oa["path"]}):
        return False
    return all(e.get("oldText") == b.get("oldText") and e.get("newText") == b.get("newText") for e, b in zip(oe, be))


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
