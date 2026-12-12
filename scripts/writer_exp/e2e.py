"""The end-to-end system: what a coding agent eats in, its fill out, nothing handed on the way.
(docs/design/E2E_NO_HELP_PLAN_2026-12-12.md)

Two calls. CALL 1, the body, the writer of record's TEXT way (writer_train.teach_one): the context is read once and
kept (body_writer.context_cache); then a short pass a level over the hole's tokens (hole_pass), and the codes of the
hole's units at that level. CALL 2, the codebook's readout (targets.readout_tokens): the codes so far become the text
the body reads at the next level; the last level's text is the answer.

Inside the hole nothing is ever the codebook's. At every written level the codes are the model's own, each level read
over what its own codes below decode to. Outside the hole the codes are the codebook's own encoding of the visible
code: the system's front end (the release's encoder is a lookup), not a gift.

The model writes levels 1 and 25 to 40. Levels 2 to 24 are dropped: switched off together they cost 0.88 points of
tokens right (6 Dec), so they are neither written nor handed. Level 1 was never measured alone, so it is written. The
card script measures the whole cost of the dropped levels before the first lesson.

A batch holds lessons whose holes differ in place and length: every hole is right-padded to the longest, and a table
a level says which units of which sample are real.

One function, `walk`, is the lesson's road and the exam's road. Nothing here writes a file, reads a clock or draws a
random number.
"""
from __future__ import annotations

import contextlib

import numpy as np
import torch
import torch.nn.functional as F

from scripts.writer_exp import body_writer as BW
from scripts.writer_exp import data as DT
from scripts.writer_exp import p1_codes as P1
from scripts.writer_exp.body import autocast_ctx

WRITTEN = (1,) + tuple(range(25, 41))


def parse_written(text) -> tuple:
    """'1,25-40' -> (1, 25, ..., 40)."""
    out = []
    for part in str(text).split(","):
        a, _, b = part.strip().partition("-")
        out.extend(range(int(a), int(b or a) + 1))
    return tuple(out)


def check_written(written, n_levels: int) -> tuple:
    """The written levels: rising, unique, inside the codebook. Anything else is refused."""
    w = tuple(int(k) for k in written)
    if not w or w != tuple(sorted(set(w))) or w[0] < 1 or w[-1] > n_levels:
        raise ValueError(f"written levels {list(w)}: empty, not rising, or outside 1..{n_levels}")
    return w


def context(base, ctx_ids: torch.Tensor, pad: torch.Tensor, amp: bool = False):
    """CALL 1's first part, once a batch: the context read in eval mode, without gradient, and kept.
    Returns (the cache, each sample's context length, its valid positions)."""
    was = base.training
    base.eval()
    try:
        with autocast_ctx(ctx_ids.device, amp):
            kv = BW.context_cache(base, ctx_ids, pad)
    finally:
        base.train(was)
    return kv, (~pad).sum(1), (~pad).to(ctx_ids.device)


def hole_pass(base, kv, ctx_len: torch.Tensor, ctx_valid: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """[B, L] hole tokens -> [B, L, width]: the body's hidden states over the hole, read after the context in its
    cache. A hole token sees the context and the hole tokens before it: the body's own order, as in one full pass
    over [context, hole]. The cache is cropped back after the pass (body_writer.level_pass)."""
    L, T = ids.shape[1], ctx_valid.shape[1]
    mask = torch.ones((ids.shape[0], 1, L, T + L), dtype=torch.bool, device=ids.device)
    mask[..., :T] = ctx_valid[:, None, None, :].to(ids.device)
    mask[..., T:] = torch.tril(torch.ones(L, L, dtype=torch.bool, device=ids.device))
    pos = ctx_len.to(ids.device)[:, None] + torch.arange(L, device=ids.device)[None, :]
    n0 = kv.get_seq_length()
    h = base(inputs_embeds=base.embed_tokens(ids), past_key_values=kv, attention_mask=mask, position_ids=pos,
             use_cache=False).last_hidden_state
    with torch.no_grad():
        kv.crop(-(kv.get_seq_length() - n0))
    if kv.get_seq_length() != n0:
        raise RuntimeError(f"the context cache is {kv.get_seq_length()} long after the pass, the context is {n0}")
    return h


def _hole_pos(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """[B, L]: each sample's hole rows in its frame, right-padded by repeating its last row (L = the longest hole)."""
    L = int((b - a).max())
    return torch.minimum(a[:, None] + torch.arange(L, device=a.device)[None, :], (b - 1)[:, None])


def in_hole(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """[B, L]: True at a real hole token of each sample (False at its padding)."""
    return torch.arange(int((b - a).max()), device=a.device)[None, :] < (b - a)[:, None]


def hole_rows(z: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """[B, n, E] a frame's latent -> [B, L, E]: each sample's hole rows, right-padded by repeating its last row."""
    return z.gather(1, _hole_pos(a, b).unsqueeze(-1).expand(-1, -1, z.shape[-1]))


def _pad_units(got: list, device=None) -> tuple:
    """The unit table of one level over a batch: (units [B, U], valid [B, U], rows [B, U]), on `device` (where the
    walk gathers with them: a table built on another device stops the walk on the card). A sample with fewer
    units than U repeats its last unit (valid False there); `rows` is each unit's last hole token as a place in the
    hole text (0 at a padding)."""
    n, U = len(got), max(len(u) for u, _ in got)
    units = torch.zeros(n, U, dtype=torch.long, device=device)
    valid = torch.zeros(n, U, dtype=torch.bool, device=device)
    rows = torch.zeros(n, U, dtype=torch.long, device=device)
    for i, (u, p) in enumerate(got):
        m = len(u)
        units[i, :m] = torch.as_tensor(np.asarray(u, dtype=np.int64), device=device)
        valid[i, :m] = True
        rows[i, :m] = torch.as_tensor(np.asarray(p, dtype=np.int64), device=device)
    return units, valid, rows


def unit_tables(levels, a: torch.Tensor, b: torch.Tensor) -> dict:
    """Per level k: (units, valid, rows) of every sample's hole (p1_codes.unit_rows a sample), padded to the widest,
    on the device the holes' bounds sit on."""
    left, right = [int(x) for x in a], [int(x) for x in b]
    page_len = int(levels[-1])
    return {k: _pad_units([P1.unit_rows(L, page_len, DT.Span(x, y)) for x, y in zip(left, right, strict=True)], a.device)
            for k, L in enumerate(levels, 1)}


def walk(base, head, readout, vq, kv, ctx_len, ctx_valid, a, b, teacher, levels, written=WRITTEN, upto=None,
         teach_at=None, truth=None, amp: bool = False) -> dict:
    """The two calls over the written levels under `upto` (None = through the last written level).
    `a`, `b`: each sample's hole [a, b) in its frame. `teacher`: the codebook's codes of every frame, a list a level.
    They fill the units outside the hole, and they are what the model's codes are counted against.
    `teach_at` = k: that one pass keeps its gradient and its scores come back (the loss); every other pass runs
    without one, the body in eval mode.
    Returns: codes {k: the model's codes [B, U]}, targets {k: the codebook's at the same units}, valid {k: which of
    them are real}, units {k: how many}, text {k: the hole's text after k [B, L]}, read {k: a sample's share of its
    hole's tokens right after k} (with `truth`), in_hole [B, L], tokens [B, L] (the answer), scores or None."""
    dev = ctx_valid.device
    a, b = torch.as_tensor(a, device=dev), torch.as_tensor(b, device=dev)
    B, n, e = teacher[0].shape[0], int(vq.levels[-1]), int(vq.embed_dim)
    tab = unit_tables(levels, a, b)
    real = in_hole(a, b)
    out = {"codes": {}, "targets": {}, "valid": {}, "units": {}, "text": {}, "read": {}, "in_hole": real, "tokens": None,
           "scores": None}
    codes = [t.clone() for t in teacher]
    z = torch.zeros(B, n, e, device=dev)
    was = base.training
    base.eval()                # the body stays in eval mode: its dropout is off, so the context's cache and every pass are
    try:                       # the same body on the training road and on the exam road (and a cached pass cannot run under
        with torch.no_grad(), autocast_ctx(dev, amp):      # gradient checkpointing: the layer would drop the cache)
            text = readout(hole_rows(z, a, b))         # nothing is written yet: the readout's text for a blank hole
        for k in written:
            if upto is not None and k >= upto:
                break
            j, grad = k - 1, teach_at == k
            units, valid, rows = tab[k]
            with contextlib.nullcontext() if grad else torch.no_grad(), autocast_ctx(dev, amp):
                h = hole_pass(base, kv, ctx_len, ctx_valid, text)
                scores = head(h.gather(1, rows.unsqueeze(-1).expand(-1, -1, h.shape[-1])), j)
            own = scores.argmax(-1)
            target = teacher[j].gather(1, units)
            out["codes"][k], out["targets"][k], out["valid"][k], out["units"][k] = own, target, valid, int(valid.sum())
            if grad:
                out["scores"] = scores
            with torch.no_grad(), autocast_ctx(dev, amp):
                codes[j].scatter_(1, units, torch.where(valid, own.detach(), target))
                z, _ = vq.get_next_autoregressive_input(j, z, vq.embeddings[j](codes[j]))
                text = readout(hole_rows(z, a, b))
            out["text"][k], out["tokens"] = text, text
            if truth is not None:
                out["read"][k] = answer_marks(text, truth, real)["tokens_right"]
    finally:
        base.train(was)
    return out


def lesson(base, head, readout, vq, kv, ctx_len, ctx_valid, a, b, teacher, levels, k, written=WRITTEN,
           amp: bool = False) -> tuple:
    """One lesson, no help: the written levels under k are the model's own (the walk without gradient); at k ONE pass
    keeps its gradient and its real units' codes are scored against the codebook's. Returns (the mean cross-entropy
    a real hole unit at k, the walk)."""
    if k not in written:
        raise ValueError(f"level {k} is not written: {list(written)}")
    out = walk(base, head, readout, vq, kv, ctx_len, ctx_valid, a, b, teacher, levels, written, upto=k + 1, teach_at=k, amp=amp)
    valid, scores, target = out["valid"][k], out["scores"], out["targets"][k]
    return F.cross_entropy(scores.float()[valid], target[valid]), out


def hits(out: dict, k: int) -> tuple:
    """(the model's codes at level k that equal the codebook's, the real units they were named for)."""
    valid = out["valid"][k]
    return int(((out["codes"][k] == out["targets"][k]) & valid).sum()), int(valid.sum())


@torch.no_grad()
def blind_head(head, bank: torch.Tensor, levels) -> None:
    """The head that knows only how often each code occurs: its weight is zeroed and its bias a level set to the log
    of the level's code frequencies over the bank (p1_codes.init_head_bias). Through the two calls it writes the most
    frequent code at every level, whatever it reads: the blind guess on an exam."""
    head.w.weight.zero_()
    P1.init_head_bias(head, bank, levels)


@torch.no_grad()
def latent_of(codes: list, vq, written=WRITTEN) -> torch.Tensor:
    """[B, units, E]: the sum of the WRITTEN levels of a code list. Dropped levels add nothing."""
    z = torch.zeros(codes[0].shape[0], int(vq.levels[-1]), int(vq.embed_dim), device=codes[0].device)
    for k in written:
        z, _ = vq.get_next_autoregressive_input(k - 1, z, vq.embeddings[k - 1](codes[k - 1]))
    return z


def answer_marks(tokens: torch.Tensor, truth: torch.Tensor, in_hole=None) -> dict:
    """The answer against the truth, a lesson: its share of its hole's tokens right, whether the hole is exact, and
    its longest right start (tokens right from the hole's first token up to the first wrong one).
    `in_hole` [B, L]: True at a real hole token (None: every token)."""
    ok = torch.ones_like(tokens, dtype=torch.bool) if in_hole is None else in_hole
    eq = (tokens[:, :truth.shape[1]] == truth[:, :tokens.shape[1]]) & ok
    n = ok.sum(1).clamp(min=1)
    return {"tokens_right": eq.sum(1) / n, "exact": eq.sum(1) == n, "right_start": (eq.long().cummin(1).values * ok).sum(1)}


@torch.no_grad()
def floors(tab: dict, teacher: list, top: torch.Tensor, levels) -> list:
    """A frequency floor a level for holes of any size: the percent of the holes' real units whose codebook's code is
    the level's most frequent code over the reference pages. On equal holes it is the ladder's own
    (p1_codes.floor_level)."""
    out = []
    for k in range(1, len(levels) + 1):
        units, valid, _ = tab[k]
        out.append(round(100.0 * float(((teacher[k - 1].gather(1, units) == int(top[k - 1])) & valid).sum() / valid.sum()), 2))
    return out


def watched_add(acc: dict, out: dict) -> None:
    """Add one walk to the watched counts: {level: [codes right, real units, the readings after it]}."""
    for k, own in out["codes"].items():
        a = acc.setdefault(k, [0, 0, []])
        valid = out["valid"][k]
        a[0] += int(((own == out["targets"][k]) & valid).sum())
        a[1] += int(valid.sum())
        if k in out["read"]:
            a[2] += out["read"][k].tolist()


def watched_table(acc: dict, floor: list, judged: int) -> dict:
    """The watched levels in the judge's form: a level's own codes right in percent, the frequency floor under it,
    its real units, and the hole's reading after it (tokens right, the mean over lessons; None where none was kept)."""
    ks = sorted(acc)
    return {"levels": ks, "codes_right_pct": [round(100.0 * acc[k][0] / max(1, acc[k][1]), 2) for k in ks],
            "floor_pct": [floor[k - 1] for k in ks], "units": [acc[k][1] for k in ks], "judged": judged,
            "read_after_pct": [round(100.0 * float(np.mean(acc[k][2])), 2) if acc[k][2] else None for k in ks]}
