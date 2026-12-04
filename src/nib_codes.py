"""Codebook action format ("codes v1", 2026-12-04): the TEXT levels of an action as codec_v1 symbols.

    level 1 tool     trunk tokens  (token head, unchanged)
    level 2 path     trunk tokens  (token head, unchanged)
    level 3 old text [NW][TAIL][code x 200*NW][END_C]   or [END_C]      (code head)
    level 4 new text [NW][TAIL][code x 200*NW][END_C]   or [END_C]      (code head; for bash this is the command)

codec_v1 turns 48 GPT-2 tokens into 200 codes (9 levels, 4,096 codes each) and back. NW (windows) and TAIL
(real tokens in the last window) come FIRST so a causal decoder knows when to stop and how much of the last
window is real. Texts are path-normalised before encoding (`PYTHON`, `.`); the server expands them again.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
CTX = 48                                             # codec window, in GPT-2 tokens
LEVEL_POS = [4, 6, 10, 14, 20, 26, 32, 40, 48]        # codes per NCM level in one window
N_PER_WIN = sum(LEVEL_POS)                           # 200
CODEBOOK = 4096
N_CODE = len(LEVEL_POS) * CODEBOOK                   # 36,864: row = k * 4096 + code  (k = 0..8)
MAX_WIN = 16
NW0 = N_CODE                                         # number of windows, 1..16  -> NW0 + (W - 1)
TAIL0 = NW0 + MAX_WIN                                # real tokens in the last window, 1..48 -> TAIL0 + (r - 1)
END_C = TAIL0 + CTX                                  # end of a text level (code head)
V_CODE = END_C + 1                                   # 36,929
CODE_LEVELS = (3, 4)                                 # action levels emitted by the code head
EOS_GPT2 = 50256
_CUM = [sum(LEVEL_POS[:k + 1]) for k in range(len(LEVEL_POS))]
ABS_PY = re.compile(r"/home/riju279/Documents/code/Chintak/runs/overnight/venvs/[^/\s\"']+/bin/python")
ABS_WD = re.compile(r"/home/riju279/Documents/code/Chintak/runs/func/work/[^/\s\"']+")
ABS_CD = re.compile(r"cd /home/riju279/Documents/code/Chintak/runs/overnight && ?")


def normalize(text: str) -> str:
    """This machine's absolute paths have no place in a learned target: `PYTHON` and `.` instead."""
    text = ABS_PY.sub("PYTHON", text)
    text = ABS_WD.sub(".", text)
    return ABS_CD.sub("", text)


def expand(text: str, python: str = "python") -> str:
    return text.replace("PYTHON", python)


def level_of_pos(j: int) -> int:
    """NCM level (0..8) of code position j inside a window."""
    for k, c in enumerate(_CUM):
        if j < c:
            return k
    return len(LEVEL_POS) - 1


def windows(ids: list[int]) -> tuple[list[list[int]], int]:
    """The codec's windowing law (scripts/codec_retention.py::_windows), clipped to MAX_WIN windows.
    Returns (windows, tail) where tail = real tokens in the LAST window."""
    L = len(ids)
    if L == 0:
        return [], 0
    if L < CTX:
        return [ids + [EOS_GPT2] * (CTX - L)], L
    ws = [ids[i:i + CTX] for i in range(0, L - CTX + 1, CTX)]
    r = L - CTX * len(ws)
    if r > 0:
        ws.append(ids[L - CTX:L])
    if len(ws) > MAX_WIN:
        ws = ws[:MAX_WIN]
        return ws, CTX
    return ws, (r if r > 0 else CTX)


def codes_to_symbols(codes: torch.Tensor, tail: int) -> list[int]:
    """codes [W, 200] (0..4095 per level) -> the level's symbol sequence, header first, END_C last."""
    sym = [NW0 + codes.shape[0] - 1, TAIL0 + int(tail) - 1]
    for row in codes.tolist():
        sym += [k * CODEBOOK + int(c) for k, c in zip((level_of_pos(j) for j in range(N_PER_WIN)), row)]
    return sym + [END_C]


def symbols_to_codes(sym: list[int]) -> tuple[torch.Tensor, int]:
    """The inverse: [NW][TAIL][codes...][END_C] -> (codes [W, 200], tail)."""
    nw = sym[0] - NW0 + 1
    tail = sym[1] - TAIL0 + 1
    body = sym[2:]
    if body and body[-1] == END_C:
        body = body[:-1]
    rows = [[s % CODEBOOK for s in body[i * N_PER_WIN:(i + 1) * N_PER_WIN]] for i in range(nw)]
    return torch.tensor(rows, dtype=torch.long), tail


class Codec:
    """codec_v1 on a given device. encode_text -> (codes [W,200], tail); decode_codes -> text."""

    def __init__(self, device: str = "cpu", path: Path = ROOT / "models" / "codec_v1.pt"):
        sys.path.insert(0, str(ROOT / "scripts"))
        sys.path.insert(0, str(ROOT / "reference" / "ncm"))
        from scripts.codec_probe import build_model
        from transformers import GPT2TokenizerFast
        self.tok = GPT2TokenizerFast.from_pretrained("gpt2")
        self.model = build_model("60m", 3)
        self.model.load_state_dict(torch.load(path, map_location="cpu"))
        self.model.eval().to(device)
        self.device = torch.device(device)

    @torch.no_grad()
    def encode_text(self, text: str) -> tuple[torch.Tensor, int]:
        ws, tail = windows(self.tok.encode(normalize(text)))
        if not ws:
            return torch.zeros(0, N_PER_WIN, dtype=torch.long), 0
        idx = self.model.encode(torch.tensor(ws, dtype=torch.long, device=self.device))
        return idx.cpu().to(torch.long), tail

    @torch.no_grad()
    def decode_codes(self, codes: torch.Tensor, tail: int) -> str:
        if codes.shape[0] == 0:
            return ""
        pred = torch.argmax(self.model.decode(codes.to(self.device)), dim=-1).cpu().tolist()
        W = len(pred)
        ids: list[int] = []
        for j, row in enumerate(pred):
            if j < W - 1:
                ids += row
            elif W == 1:
                ids += row[:tail]
            elif tail < CTX:
                ids += row[-tail:]
            else:
                ids += row
        return normalize(self.tok.decode(ids))


def encode_action_codes(lv: dict, tok, codec: Codec) -> tuple[list[int], list[int]]:
    """An action (levels dict from src.nib_levels.action_to_levels) -> (symbols, level ids).
    Symbols < 151,936 at levels 1-2 are trunk tokens; symbols at levels 3-4 are codec symbols (0..V_CODE-1);
    END_ID closes levels 1-2, END_C closes levels 3-4."""
    from src.nib_action import END_ID
    seq: list[int] = []
    lvls: list[int] = []
    for k, s in ((1, lv["tool"]), (2, lv["path"])):
        ids = tok.encode(s, add_special_tokens=False) if s else []
        seq += ids + [END_ID]
        lvls += [k] * (len(ids) + 1)
    for k, s in ((3, lv["old"]), (4, lv["new"])):
        if s:
            codes, tail = codec.encode_text(s)
            sym = codes_to_symbols(codes, tail) if codes.shape[0] else [END_C]
        else:
            sym = [END_C]
        seq += sym
        lvls += [k] * len(sym)
    return seq, lvls


def make_inputs(seq: torch.Tensor, lvls: torch.Tensor, end_id: int) -> torch.Tensor:
    """Teacher-forced inputs: BOS is END_ID; every input at a code position (level >= 3) is a codec symbol, so
    a token END_ID coming from the level before is mapped to END_C. Returns [T] long."""
    inp = torch.full_like(seq, end_id)
    inp[1:] = seq[:-1]
    code = lvls >= CODE_LEVELS[0]
    inp[code & (inp == end_id)] = END_C
    return inp
