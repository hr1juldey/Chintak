"""Stage 4 of the proposal (NEXT_ARCHITECTURE_PROPOSAL.md section 1, rows 'plan: tool' and 'plan: file,
span start, span end'; section 3 step 2): the plan head over the body's own states.

Tool: Linear H -> 4 over the body's final state at the last context position (6,148 with the live body:
1,536 x 4 and a bias a class). File, span start, span end: ONE bilinear pointer matrix [H, H] (2,359,296)
shared by the three; score(i, j) = h_i^T W h_j with i the last context position and j a candidate: the
context's file-start positions for the file, the target page's positions for the span. Keys and values
are the body's own states; nothing else is added (the proposal's section 9 total 2,365,440 leaves out
the 4 tool biases; the count here is 2,365,444). Every loss is cross-entropy over its candidate set.

Design, corrected (the proposal's section 10, 7 December 2026): as first written, the two span pointers
shared one matrix, one query (the last context state) and one candidate set, so their logits were the same
function and the two ends could not be told apart. Now the END pointer's query is the body's state at the
START position (keys and values are the body's own states, as the row says): the teacher's start during
training, the predicted start at inference. No weight is added: the count stays tool H x 4 + 4 + H x H.

Teacher turns. The nib-night code has no pointer turns to import: its builder (scripts/
nib_extract_sessions.py:86-88 -> runs/nib_night/turns.jsonl, read by scripts/nib_night.py:96-97) renders
the five TEXT levels of a teacher session turn (src/nib_levels.py:21-39 action_to_levels: tool, path,
oldText, newText) from sessions, not from data/episodes. This module is therefore an ADAPTER over
data/episodes/*.jsonl (the schema of src/episodes.py) that reproduces the v1 definitions where they
exist and names the rest:
  tool   the four tool classes of src/nib_levels.py:16 in that order, read 0, write 1, edit 2, bash 3;
         'stop' (no tool call) is not a plan and never a label. A hunk with old lines is an edit.
  file   the call's path (src/nib_levels.py:27, :32): the index of the hunk's path among the episode's
         context files, unique paths in first-occurrence order (69 of 111 click episodes repeat a path
         across snippets). A hunk whose file is not in the context has nothing to point at: skipped.
  span   the hunk's old lines (oldText in v1, src/nib_levels.py:29; Hunk.old_text, src/episodes.py:24-25)
         as two pointers instead of text: start = old_start - 1, end = start + len(old_lines), 0-based,
         end-exclusive, in the target file's lines (split on \\n). Verified on disk: 214 of 214 click turns
         whose base file is under data/base_files/click/<sha_base>/ match exactly (418 turns from 111
         episodes). page_span maps them onto the page's positions with the body's tokenizer.
Mined PR episodes record edits only: read, write (a hunk with no old lines is a new file: no page to
point at, skipped) and bash labels exist for the session turns and are never produced here.

Mechanics proven on transformers 5.24.1 with a tiny Qwen2 (tests/test_plan_head.py): shapes; the tool
head reads only the last context state; one matrix behind the three pointers; pointer logits invariant
to states outside the candidate set; the loss reaches the new weights only.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[2]

TOOLS = ("read", "write", "edit", "bash")            # src/nib_levels.py:16 TOOLS without stop; label = index
TOOL_OF = {name: i for i, name in enumerate(TOOLS)}
PER_POINTER_SCALARS: dict[str, int] = {}             # per-pointer scalars, named: none (the proposal's row)
EPISODES = ROOT / "data" / "episodes"
BASE_FILES = ROOT / "data" / "base_files"


class PlanHead(nn.Module):
    """tool: Linear H -> 4 with a bias a class. pointer: the one [H, H] bilinear matrix behind the file,
    span-start and span-end pointers (score(i, j) = h_i^T W h_j)."""

    def __init__(self, width: int, n_tools: int = len(TOOLS)):
        super().__init__()
        self.H, self.n_tools = int(width), int(n_tools)
        self.tool = nn.Linear(self.H, self.n_tools)
        self.pointer = nn.Parameter(torch.randn(self.H, self.H) / self.H)

    def new_parameters(self) -> list[nn.Parameter]:
        return [self.tool.weight, self.tool.bias, self.pointer]

    def pointer_logits(self, states: torch.Tensor, last_idx: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """score(i, j) = h_i^T W h_j: i the last context position of each sample, j a candidate.
        states [B, T, H]; last_idx [B]; positions [B, P] int64 into T, -1 = no candidate (logit -inf).
        Returns [B, P]. Only the states at last_idx and at the candidates are read."""
        valid = positions >= 0
        keys = states.gather(1, positions.clamp(min=0)[..., None].expand(-1, -1, self.H))    # [B, P, H]
        rows = torch.arange(states.shape[0], device=states.device)
        q = states[rows, last_idx] @ self.pointer                                          # [B, H]
        return (keys @ q[:, :, None]).squeeze(-1).masked_fill(~valid, float("-inf"))        # [B, P]

    def forward(self, states: torch.Tensor, last_idx: torch.Tensor, file_candidates: list,
                page_positions: torch.Tensor, start_idx: torch.Tensor) -> dict:
        """The plan's logits: tool [B, 4]; file: a list a sample, [F_b] over the context's file-start
        positions file_candidates[b]; start and end [B, P] over the target page's positions. File and start
        are queried with the last context state; end with the state at start_idx [B] (the teacher's start in
        training, the predicted start at inference; a value read from the page, so -1 is refused)."""
        if start_idx is None or bool((start_idx < 0).any()):
            raise ValueError("the end pointer's query is the state at the span's start: start_idx [B] >= 0")
        rows = torch.arange(states.shape[0], device=states.device)
        tool = self.tool(states[rows, last_idx])
        file = [self.pointer_logits(states[b:b + 1], last_idx[b:b + 1], c[None])[0]
                for b, c in enumerate(file_candidates)]
        start = self.pointer_logits(states, last_idx, page_positions)
        end = self.pointer_logits(states, start_idx, page_positions)
        return {"tool": tool, "file": file, "start": start, "end": end}


def count_parameters(head: PlanHead) -> dict[str, int]:
    """The new weights by name and their total; asserts the proposal's count: tool H x 4 + a bias a class,
    pointer H x H, and per pointer only PER_POINTER_SCALARS (none)."""
    named = {"tool.weight": head.tool.weight.numel(), "tool.bias": head.tool.bias.numel(),
             "pointer": head.pointer.numel(), **PER_POINTER_SCALARS}
    assert named["tool.weight"] == head.H * head.n_tools and named["pointer"] == head.H * head.H, named
    total = sum(p.numel() for p in head.parameters())
    expected = head.H * head.n_tools + head.n_tools + head.H * head.H + sum(PER_POINTER_SCALARS.values())
    assert total == expected, (named, total, expected)
    return {**named, "total": total}


def plan_loss(logits: dict, targets: dict) -> tuple[torch.Tensor, dict]:
    """Cross-entropy each: tool over the 4 classes, file over each sample's file candidates (the mean a
    sample), start and end over the page positions. targets: tool [B], file [B], start [B], end [B] int64
    (turns_to_tensors, collated). Returns (their sum, the four)."""
    parts = {"tool": F.cross_entropy(logits["tool"], targets["tool"]),
             "file": torch.stack([F.cross_entropy(f[None], t[None])
                                  for f, t in zip(logits["file"], targets["file"])]).mean(),
             "start": F.cross_entropy(logits["start"], targets["start"]),
             "end": F.cross_entropy(logits["end"], targets["end"])}
    return sum(parts.values()), parts


@dataclass(frozen=True)
class PlanTurn:
    """One teacher turn: the tool, the file among the episode's context files (n_files of them), and the
    span on the target page, 0-based end-exclusive. By default start and end are the target file's LINES
    (old_start - 1 and that plus the old lines); page_span replaces them by the page's positions."""
    repo: str
    pr: int
    sha_base: str
    path: str
    tool: int
    file: int
    n_files: int
    start: int
    end: int
    old_text: str
    new_text: str


def episode_files(episode: dict) -> list[str]:
    """The episode's context files, unique, in first-occurrence order: what the file pointer ranges over."""
    return list(dict.fromkeys(c["path"] for c in episode.get("context") or []))


def _hunk_turn(episode: dict, files: list[str], hunk: dict) -> PlanTurn | None:
    old = [str(l) for l in hunk.get("old_lines") or []]
    path = str(hunk["path"])
    if not old or path not in files:        # a new file has no page; a file outside the context no pointer target
        return None
    start = int(hunk["old_start"]) - 1
    return PlanTurn(repo=str(episode["repo"]), pr=int(episode["pr_number"]), sha_base=str(episode["sha_base"]),
                    path=path, tool=TOOL_OF["edit"], file=files.index(path), n_files=len(files),
                    start=start, end=start + len(old), old_text="\n".join(old),
                    new_text="\n".join(str(l) for l in hunk.get("new_lines") or []))


def episode_turns(episode: dict) -> list[PlanTurn]:
    """Every hunk of the episode that is an edit of a context file: one turn each."""
    files = episode_files(episode)
    turns = [_hunk_turn(episode, files, h) for h in episode.get("hunks") or []]
    return [t for t in turns if t is not None]


def turns_from_episodes(path) -> list[PlanTurn]:
    """All turns of a data/episodes/*.jsonl file, episodes in file order, hunks in episode order."""
    eps = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    out: list[PlanTurn] = []
    for e in eps:
        out.extend(episode_turns(e))
    return out


def turns_to_tensors(turns: list[PlanTurn], page_len: int | None = None) -> dict[str, torch.Tensor]:
    """tool [N], file [N], start [N], end [N] int64: the targets plan_loss takes after collation. A page_len
    drops the turns whose span runs off the page (the caller windows the page around the span instead);
    file stays the index among the episode's files, so file_candidates must be those files."""
    kept = [t for t in turns if page_len is None or t.end <= page_len]
    return {"tool": torch.tensor([t.tool for t in kept], dtype=torch.long),
            "file": torch.tensor([t.file for t in kept], dtype=torch.long),
            "start": torch.tensor([t.start for t in kept], dtype=torch.long),
            "end": torch.tensor([t.end for t in kept], dtype=torch.long)}


def span_matches_file(turn: PlanTurn, lines: list[str]) -> bool:
    """True when lines is the target file split on \\n and its lines [start, end) are the hunk's old lines."""
    return 0 <= turn.start < turn.end <= len(lines) and "\n".join(lines[turn.start:turn.end]) == turn.old_text


def base_file_lines(turn: PlanTurn, base_dir=BASE_FILES) -> list[str] | None:
    """The target file at the episode's base commit as the miner left it, data/base_files/<repo name>/
    <sha_base>/<path>, split on \\n; None when it is not on disk."""
    p = Path(base_dir) / turn.repo.split("/")[-1] / turn.sha_base / turn.path
    return p.read_text().split("\n") if p.exists() else None


def page_span(turn: PlanTurn, lines: list[str], tokenize) -> PlanTurn:
    """The same turn with start and end in the page's positions: lines is the target page as the file's
    lines (a window of the file is fine as long as it holds the span), tokenize maps text to its token
    ids. Raises when the page's lines are not the hunk's old lines (span_matches_file) or when the
    tokenizer merges across the span's start (the prefix's ids are not a prefix of the joint ids)."""
    if not span_matches_file(turn, lines):
        raise ValueError(f"the page's lines {turn.start + 1}-{turn.end} are not the hunk's old lines of {turn.path}")
    prefix = "\n".join(lines[:turn.start] + [""])
    a, b = tokenize(prefix), tokenize(prefix + turn.old_text)
    if a != b[:len(a)]:
        raise ValueError(f"the tokenizer merges across the span's start in {turn.path}; split on a harder seam")
    return replace(turn, start=len(a), end=len(b))
