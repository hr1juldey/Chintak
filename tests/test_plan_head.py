"""Tests for the proposal's stage 4, the plan head (scripts/writer_exp/plan_head.py), on a tiny Qwen2
(H = 32), fake turns, and the real data/episodes/click.jsonl with its base files.

Every test must be able to fail: each one names the mistake it catches in its docstring."""
from __future__ import annotations

import json
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen2Config, Qwen2ForCausalLM

from scripts.writer_exp import plan_head as PH

H, VOCAB, PAD = 32, 257, 256
EPISODES = PH.EPISODES / "click.jsonl"
BASE_FILES = PH.BASE_FILES


def tiny_body(seed=0):
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=VOCAB, hidden_size=H, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, intermediate_size=64, max_position_embeddings=512, rope_theta=10000.0)
    m = Qwen2ForCausalLM(cfg).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m.model


def fake_context(n_files=2, file_len=5, n_page=6, head_len=3, seed=1):
    """One sample's token context [head][file 0][file 1][page]: ids [T], the file-start positions [F],
    the page positions [P], the last position."""
    g = torch.Generator().manual_seed(seed)
    T = head_len + n_files * file_len + n_page
    ids = torch.randint(0, PAD, (T,), generator=g)
    files = torch.arange(n_files) * file_len + head_len
    page = torch.arange(n_page) + head_len + n_files * file_len
    return ids, files, page, torch.tensor([T - 1])


def batch_of_two():
    """Two right-padded contexts of different lengths: states [2, T, H] from the tiny body, last_idx,
    file_candidates (2 and 3 files), page_positions [2, P] with -1 where the shorter sample has no page token."""
    base = tiny_body()
    s0, f0, p0, l0 = fake_context(seed=1)
    s1, f1, p1, l1 = fake_context(n_files=3, file_len=4, n_page=4, seed=2)
    T = max(len(s0), len(s1))
    ids = torch.full((2, T), PAD, dtype=torch.long)
    ids[0, :len(s0)] = s0
    ids[1, :len(s1)] = s1
    with torch.no_grad():
        states = base(input_ids=ids, attention_mask=(ids != PAD).long()).last_hidden_state
    P = max(len(p0), len(p1))
    page = torch.full((2, P), -1, dtype=torch.long)
    page[0, :len(p0)] = p0
    page[1, :len(p1)] = p1
    return states, torch.tensor([int(l0[0]), int(l1[0])]), [f0, f1], page


def one_sample():
    """One unpadded sample: states [1, T, H] with the body's gradient path open, last_idx, file_candidates,
    page_positions [1, P]."""
    ids, files, page, last = fake_context()
    states = tiny_body()(input_ids=ids[None]).last_hidden_state
    return states, last, [files], page[None]


def fake_turn(path: str, file: int, start: int, end: int, old: str, new: str) -> PH.PlanTurn:
    return PH.PlanTurn(repo="a/b", pr=1, sha_base="s", path=path, tool=PH.TOOL_OF["edit"], file=file, n_files=2,
                       start=start, end=end, old_text=old, new_text=new)


def fake_turns():
    """Two fake teacher turns on one episode's two files: an edit on file 1 over page positions 2..5 and an
    edit on file 0 over 0..3 (both inside the shorter sample's 4 page positions)."""
    return [fake_turn("b/x.py", 1, 2, 5, "a\nb\nc", "d"), fake_turn("b/y.py", 0, 0, 3, "e\nf\ng", "h")]


def start_at(page: torch.Tensor, offsets) -> torch.Tensor:
    """The absolute state position of a page offset in each sample: the end pointer's query position."""
    rows = torch.arange(page.shape[0])
    return page[rows, torch.as_tensor(offsets, dtype=torch.long)]


def test_shapes_on_the_tiny_body():
    """Catches: the tool head over the wrong axis, file logits not a list a sample of [F_b], start and end
    not [B, P], padded page positions (the -1 convention) not masked to -inf."""
    states, last, files, page = batch_of_two()
    out = PH.PlanHead(H)(states, last, files, page, start_at(page, [2, 0]))
    assert out["tool"].shape == (2, 4)
    assert [f.shape for f in out["file"]] == [torch.Size([2]), torch.Size([3])]
    assert out["start"].shape == out["end"].shape == (2, page.shape[1])
    assert torch.isfinite(out["tool"]).all() and torch.isfinite(torch.cat(out["file"])).all()
    assert torch.isfinite(out["start"][page >= 0]).all() and torch.isfinite(out["end"][page >= 0]).all()
    assert torch.isneginf(out["start"][page < 0]).all() and torch.isneginf(out["end"][page < 0]).all()
    assert not torch.allclose(out["start"][page >= 0], out["end"][page >= 0], atol=1e-3), "the two span pointers must differ"
    with pytest.raises(ValueError):
        PH.PlanHead(H)(states, last, files, page, start_idx=torch.tensor([-1, 0]))


def test_tool_head_reads_only_the_last_state():
    """Catches: the tool head over a mean of the states or any state but the last context position."""
    states, last, files, page = batch_of_two()
    start = start_at(page, [2, 0])
    head = PH.PlanHead(H)
    want = head(states, last, files, page, start)["tool"]
    rows = torch.arange(states.shape[0])
    assert torch.allclose(want, head.tool(states[rows, last]), atol=1e-6)
    moved = states.clone()
    keep = torch.ones(states.shape[1], dtype=torch.bool)
    keep[last.tolist()] = False
    g = torch.Generator().manual_seed(7)
    moved[:, keep] += torch.randn(moved[:, keep].shape, generator=g) * 5.0
    assert torch.allclose(want, head(moved, last, files, page, start)["tool"], atol=1e-5), "states before the last one moved the tool logits"
    moved = states.clone()
    moved[rows, last] += 1.0
    assert not torch.allclose(want, head(moved, last, files, page, start)["tool"], atol=1e-3)


def test_new_parameter_count():
    """Catches: a second pointer matrix (a matrix a pointer), a bias or scalar on a pointer that is not in
    PER_POINTER_SCALARS, a tool head of another width, a weight the count does not name."""
    head = PH.PlanHead(H)
    n = PH.count_parameters(head)
    assert n == {"tool.weight": H * 4, "tool.bias": 4, "pointer": H * H, "total": H * 4 + 4 + H * H}
    assert sum(p.numel() for p in head.parameters()) == n["total"] == sum(p.numel() for p in head.new_parameters())
    matrices = [p for p in head.parameters() if p.dim() == 2 and p.shape[0] == p.shape[1]]
    assert len(matrices) == 1 and matrices[0] is head.pointer and head.pointer.shape == (H, H)
    assert head.tool.weight.shape == (4, H) and head.tool.bias.shape == (4,)


def test_pointers_share_one_matrix_and_the_end_reads_the_start():
    """Catches: a pointer not computed as h_query^T W h_key with the one shared matrix (a second matrix,
    the transposed orientation, a scale a pointer); the END pointer queried with the last context state
    (the flaw of the proposal as first written: both ends the same function); the end not moving with the
    start position's state; the end moving with the last state."""
    states, last, files, page = batch_of_two()
    start = start_at(page, [2, 0])
    head = PH.PlanHead(H)
    with torch.no_grad():
        head.pointer.copy_(torch.randn(H, H, generator=torch.Generator().manual_seed(3)) / H)
    out = head(states, last, files, page, start)
    W = head.pointer
    rows = torch.arange(states.shape[0])
    for b in range(states.shape[0]):
        assert torch.allclose(out["file"][b], states[b, files[b]] @ (states[b, last[b]] @ W), atol=1e-5)
    keys = states.gather(1, page.clamp(min=0)[..., None].expand(-1, -1, H))
    want_start = (keys @ (states[rows, last] @ W)[:, :, None]).squeeze(-1).masked_fill(page < 0, float("-inf"))
    want_end = (keys @ (states[rows, start] @ W)[:, :, None]).squeeze(-1).masked_fill(page < 0, float("-inf"))
    assert torch.allclose(out["start"], want_start, atol=1e-5), "file and start are queried with the last state"
    assert torch.allclose(out["end"], want_end, atol=1e-5), "end is queried with the state at the start position"
    transposed = (keys @ (states[rows, last] @ W.t())[:, :, None]).squeeze(-1)
    assert not torch.allclose(out["start"][page >= 0], transposed[page >= 0], atol=1e-3), "the orientation of W must matter"
    moved = states.clone()
    moved[rows, start] += 1.0
    got = head(moved, last, files, page, start)
    assert not torch.allclose(out["end"][page >= 0], got["end"][page >= 0], atol=1e-3), "the end must read the start position's state"
    assert all(torch.allclose(a, b, atol=1e-5) for a, b in zip(out["file"], got["file"])), "the file pointer does not read the page"
    keep_cols = [torch.tensor([0, 1, 3, 4, 5]), torch.tensor([1, 2, 3])]              # columns whose state did not move
    for b in range(states.shape[0]):
        assert torch.allclose(out["start"][b, keep_cols[b]], got["start"][b, keep_cols[b]], atol=1e-5), "the start reads the last state and the keys"
    moved = states.clone()
    moved[rows, last] += 1.0
    got = head(moved, last, files, page, start)
    keys_moved = moved.gather(1, page.clamp(min=0)[..., None].expand(-1, -1, H))
    want_end2 = (keys_moved @ (states[rows, start] @ W)[:, :, None]).squeeze(-1).masked_fill(page < 0, float("-inf"))
    assert torch.allclose(got["end"], want_end2, atol=1e-5), "the end's query is the start state, not the last state (the last state is only a key here)"
    other = start_at(page, [1, 3])
    got = head(states, last, files, page, other)
    assert not torch.allclose(out["end"][page >= 0], got["end"][page >= 0], atol=1e-3), "another start must move the end"


def test_pointers_ignore_positions_outside_the_candidates():
    """Catches: a pointer query or key read from states outside the candidate set (a mean over T, keys over
    the whole context), and a page position that is not a file start moving the file pointer."""
    states, last, files, page = one_sample()
    start = start_at(page, [2])
    head = PH.PlanHead(H)
    ref = head(states, last, files, page, start)
    inside = torch.zeros(states.shape[1], dtype=torch.bool)
    inside[files[0]] = True
    inside[page[0]] = True
    moved = states.clone()
    g = torch.Generator().manual_seed(11)
    moved[:, ~inside] = torch.randn(moved[:, ~inside].shape, generator=g) * 3.0
    got = head(moved, last, files, page, start)
    assert torch.allclose(ref["file"][0], got["file"][0], atol=1e-6)
    assert torch.allclose(ref["start"], got["start"], atol=1e-6) and torch.allclose(ref["end"], got["end"], atol=1e-6)
    moved = states.clone()
    moved[0, page[0, 1]] += 1.0                       # a page position that is not a file start and not the start
    got = head(moved, last, files, page, start)
    assert torch.allclose(ref["file"][0], got["file"][0], atol=1e-6)
    assert not torch.allclose(ref["start"], got["start"], atol=1e-3)
    moved = states.clone()
    moved[0, files[0][1]] += 1.0                      # a file start that is not on the page
    got = head(moved, last, files, page, start)
    assert not torch.allclose(ref["file"][0], got["file"][0], atol=1e-3) and torch.allclose(ref["start"], got["start"], atol=1e-6)
    assert torch.allclose(ref["end"], got["end"], atol=1e-6), "the end reads the page and the start only"


def test_loss_is_four_cross_entropies_on_the_new_weights_only():
    """Catches: a pointer detached from the graph (no gradient to the matrix), a loss that is not
    cross-entropy over each candidate set, a file loss that is not the mean a sample, turns_to_tensors
    giving another dtype or shape."""
    states, last, files, page = batch_of_two()
    head = PH.PlanHead(H)
    tgt = PH.turns_to_tensors(fake_turns())
    assert set(tgt) == {"tool", "file", "start", "end"}
    assert all(t.dtype == torch.long and t.shape == (2,) for t in tgt.values())
    out = head(states, last, files, page, start_at(page, [2, 0]))
    total, parts = PH.plan_loss(out, tgt)
    assert set(parts) == {"tool", "file", "start", "end"} and torch.allclose(total, sum(parts.values()))
    assert torch.allclose(parts["tool"], F.cross_entropy(out["tool"], tgt["tool"]))
    per_sample = [F.cross_entropy(out["file"][b][None], tgt["file"][b:b + 1]) for b in range(2)]
    assert torch.allclose(parts["file"], torch.stack(per_sample).mean())
    assert torch.allclose(parts["start"], F.cross_entropy(out["start"], tgt["start"]))
    assert torch.allclose(parts["end"], F.cross_entropy(out["end"], tgt["end"]))
    assert torch.isfinite(total)
    total.backward()
    for p in head.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().sum()) > 0.0
    assert all(p.grad is None for p in tiny_body().parameters())


def test_padded_page_positions_cost_nothing():
    """Catches: a -1 page position taking probability mass (a finite logit) or making the loss nan."""
    states, last, files, page = batch_of_two()
    head = PH.PlanHead(H)
    out = head(states, last, files, page, start_at(page, [2, 0]))
    probs = torch.softmax(out["start"][1], -1).detach()
    assert torch.isfinite(probs).all() and float(probs[page[1] < 0].sum()) == 0.0
    assert abs(float(probs[page[1] >= 0].sum()) - 1.0) < 1e-6
    probs_end = torch.softmax(out["end"][1], -1).detach()
    assert torch.isfinite(probs_end).all() and float(probs_end[page[1] < 0].sum()) == 0.0
    tgt = {"tool": torch.tensor([2, 2]), "file": torch.tensor([1, 0]), "start": torch.tensor([2, 0]), "end": torch.tensor([5, 3])}
    assert tgt["end"][1] <= int((page[1] >= 0).sum()) - 1
    total, _ = PH.plan_loss(out, tgt)
    assert torch.isfinite(total)


def fake_episode():
    """Context files a.py, b.py and a.py again (a second snippet of the first file); hunks: an edit of
    a.py at old_start 10 with 3 old lines, an edit of c.py (not in the context), a new file under b.py."""
    return {"repo": "pallets/fake", "pr_number": 7, "sha_base": "abc", "task_text": "t",
            "context": [{"path": "a.py", "snippet": "..."}, {"path": "b.py", "snippet": "..."}, {"path": "a.py", "snippet": "..."}],
            "hunks": [{"path": "a.py", "old_start": 10, "old_lines": ["x = 1", "y = 2", "z = 3"], "new_lines": ["x = 2"]},
                      {"path": "c.py", "old_start": 1, "old_lines": ["q"], "new_lines": ["r"]},
                      {"path": "b.py", "old_start": 0, "old_lines": [], "new_lines": ["new"]}]}


def test_turn_builder_definitions_on_a_fake_episode():
    """Catches: the file index taken from the last occurrence of a repeated path, the span off by one
    (old_start is 1-based, end exclusive), a hunk outside the context or a new file turned into a turn,
    a tool label outside the nib order, turns_to_tensors keeping a span off the page."""
    turns = PH.episode_turns(fake_episode())
    assert len(turns) == 1
    t = turns[0]
    assert (t.tool, t.file, t.n_files, t.start, t.end) == (PH.TOOL_OF["edit"], 0, 2, 9, 12)
    assert PH.TOOL_OF == {"read": 0, "write": 1, "edit": 2, "bash": 3} and t.tool == 2
    assert (t.old_text, t.new_text, t.path, t.repo, t.pr) == ("x = 1\ny = 2\nz = 3", "x = 2", "a.py", "pallets/fake", 7)
    tg = PH.turns_to_tensors(turns)
    assert (tg["tool"].tolist(), tg["file"].tolist(), tg["start"].tolist(), tg["end"].tolist()) == ([2], [0], [9], [12])
    assert PH.turns_to_tensors(turns, page_len=11)["end"].numel() == 0
    assert PH.turns_to_tensors(turns, page_len=12)["end"].tolist() == [12]
    assert PH.episode_files(fake_episode()) == ["a.py", "b.py"]


def test_page_span_maps_lines_to_positions():
    """Catches: page_span not checking the hunk's lines against the page, a tokenizer merging across the
    seam accepted, positions counted from the span's start instead of the page's, a span at line 0."""
    lines = ["import os", "def f():", "    return 1", "", "x = 1"]
    t = fake_turn("b/x.py", 0, 1, 3, "def f():\n    return 1", "d")
    assert PH.span_matches_file(t, lines)
    s = PH.page_span(t, lines, str.split)
    assert (s.start, s.end, s.path, s.tool) == (2, 6, "b/x.py", 2)
    top = PH.page_span(fake_turn("b/x.py", 0, 0, 2, "import os\ndef f():", "d"), lines, str.split)
    assert (top.start, top.end) == (0, 4)
    with pytest.raises(ValueError):
        PH.page_span(replace(t, end=4), lines, str.split)          # the page's lines 1..3 are not the old lines

    def merging(text: str) -> list[str]:
        """a tokenizer with a merge across the seam (BPE-like: 's\\nd' is one token)"""
        return text.replace("s\nd", "S").split(" ")

    with pytest.raises(ValueError):
        PH.page_span(t, lines, merging)                           # the prefix's ids are not a prefix of the joint ids
    assert merging("import os\n") == ["import", "os\n"] and merging("import os\ndef")[1] == "oSef"


def _raw_episode(e: dict) -> list[tuple]:
    """The episode's turns recomputed here from the raw jsonl, independent of the module."""
    paths = list(dict.fromkeys(c["path"] for c in e["context"]))
    return [(e["repo"], e["pr_number"], h["path"], int(h["old_start"]) - 1, int(h["old_start"]) - 1 + len(h["old_lines"]),
             tuple(h["old_lines"]), paths.index(h["path"]), len(paths))
            for h in e["hunks"] if h["old_lines"] and h["path"] in paths]


def test_turn_builder_reads_the_real_episodes():
    """Catches: the adapter drifting from the episode schema (a span that is not the hunk's old lines at
    old_start on the real base files, a file index off the context's order, a tool label outside 0..3,
    a pointer outside its range), and turns_to_tensors keeping a span that runs off the page."""
    if not EPISODES.exists():
        pytest.skip(f"{EPISODES} is absent")
    turns = PH.turns_from_episodes(EPISODES)
    assert len(turns) >= 100, "click.jsonl holds 111 episodes, 420 hunks on context files"
    assert {t.tool for t in turns} <= set(range(4))
    assert all(0 <= t.file < t.n_files for t in turns)
    assert all(0 <= t.start < t.end for t in turns)
    mine = [(t.repo, t.pr, t.path, t.start, t.end, tuple(t.old_text.split("\n")), t.file, t.n_files) for t in turns]
    eps = [json.loads(l) for l in EPISODES.read_text().splitlines() if l.strip()]
    raw: list[tuple] = []
    for e in eps:
        raw.extend(_raw_episode(e))
    assert sorted(raw) == sorted(mine) and len(set(mine)) == len(mine)
    pairs = [(t, PH.base_file_lines(t)) for t in turns]
    with_file = [(t, lines) for t, lines in pairs if lines is not None]
    verified = [t for t, lines in with_file if PH.span_matches_file(t, lines)]
    if not BASE_FILES.exists():
        return
    assert len(verified) >= 100 and len(verified) == len(with_file), f"{len(with_file) - len(verified)} spans are not the file's lines"
    t, lines = with_file[0]
    s = PH.page_span(t, lines, str.split)
    assert 0 <= s.start < s.end <= len("\n".join(lines).split())
    page_len = sorted(t.end for t in turns)[len(turns) // 2]
    kept = PH.turns_to_tensors(turns, page_len)
    assert kept["end"].numel() == sum(t.end <= page_len for t in turns) and bool((kept["end"] <= page_len).all())
    assert kept["end"].numel() > 0 and kept["file"].numel() == kept["end"].numel()
