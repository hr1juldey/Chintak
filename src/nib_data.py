"""Nib dataset: episodes -> frozen-codec tensors for SFT.

Single source of truth: hunk_split (scripts/bench_base.py) provides the
canvas (prefix/suffix) and gold middle — the SAME split the retention and
bench harnesses use. Windowing law: non-overlapping 48-token windows with
EOS-padded short tails and backed-up final window, imported from
codec_retention (F16-fixed). Codes: 200 positions per window over the
4096-slot codebook (9 levels concatenated).

Task conditioning: raw (16, 1536) Qwen trunk hidden states pooled over the
episode's task_text — injected via task_pool (built once by
build_task_cache, which loads the frozen writer); zeros when absent
(ablation/test). The 1536->640 projection lives in the nib model, not here.

Leak law: assert_disjoint(train_keys, eval_keys) — the locked 160 eval
episodes must NEVER appear in a train corpus.
"""
from __future__ import annotations

from pathlib import Path
from typing import Protocol

import torch

ROOT = Path(__file__).resolve().parents[1]
CTX = 48
N_CODES_PER_WINDOW = 200


def assert_disjoint(train_keys, eval_keys):
    overlap = set(train_keys) & set(eval_keys)
    assert not overlap, f"train/eval leak: {sorted(overlap)[:5]}"


def canvas_fraction(splits, legit=None) -> float:
    """Share of episodes whose canvas is usable: non-empty, OR legitimately
    empty because the PR added a new file (hunk old_lines empty; there is
    no base file by nature). `legit` is a parallel bool list.
    Ruling 0 (2026-12-02): only 6 of 583 repos were on disk, hunk_split's
    `git show` failed silently, and 95.7% of the corpus trained with an
    EMPTY canvas. Nobody measured the input side; this is the counter."""
    if not splits:
        return 0.0
    n = 0
    for i, (p, _, s) in enumerate(splits):
        if (p or "").strip() or (s or "").strip():
            n += 1
        elif legit is not None and i < len(legit) and legit[i]:
            n += 1
    return n / len(splits)


def check_canvas(splits, min_frac: float, allow_empty: bool = False,
                 legit=None) -> None:
    total = max(1, len(splits))
    usable = canvas_fraction(splits, legit) * total
    legit_n = sum(1 for i, (p, _, s) in enumerate(splits)
                  if not ((p or "").strip() or (s or "").strip())
                  and legit is not None and i < len(legit) and legit[i])
    missing = total - usable
    present = sum(1 for p, _, s in splits
                  if (p or "").strip() or (s or "").strip())
    print(f"canvas usable {usable / total:.1%} of {len(splits)} episodes "
          f"(present {present / total:.1%} + legit-empty/new-file "
          f"{legit_n / total:.1%}) | missing base file {missing / total:.1%}",
          flush=True)
    if usable / total < min_frac and not allow_empty:
        raise ValueError(
            f"canvas present in only {usable / total:.1%} of episodes "
            f"(< {min_frac:.0%}); {missing:.0f} base files MISSING. Populate "
            f"data/repos or data/base_files (scripts/fetch_base_files.py) or "
            f"pass allow_empty_canvas=True deliberately (Ruling 0 / F19 law)")


def _encode(model, tok, text: str, n_windows: int, _windows=None) -> torch.Tensor:
    """text -> first n_windows windows' code ids, flattened (n_windows*200,)."""
    if _windows is None:
        from scripts.codec_retention import _windows as _w
        _windows = _w
    ws, _tails, _backup = _windows(tok.encode(text))
    ws = ws[:n_windows] + [[]] * max(0, n_windows - len(ws))
    x = torch.tensor([w or [50256] * CTX for w in ws], dtype=torch.long)
    dev = next(model.parameters()).device
    x = x.to(dev)
    with torch.no_grad():
        idx = model.encode(x)          # (n_windows, 200)
    return idx.reshape(-1).cpu()


class NibDataset(torch.utils.data.Dataset):
    def __init__(self, episodes_glob, codec_ckpt, n_ctx_windows=8,
                 n_tgt_windows=4, task_latents=16, device="cpu",
                 max_episodes=None, task_pool: torch.Tensor | None = None,
                 extra_mined=None, min_canvas_frac=0.9,
                 allow_empty_canvas=False):
        from src.episodes import load_episodes, load_mined
        from scripts.bench_base import hunk_split
        from scripts.codec_probe import build_model

        eps = {}
        for f in sorted(Path(episodes_glob).parent.glob(Path(episodes_glob).name)):
            for e in load_episodes(f):
                eps[(e.repo, e.pr_number)] = e
        if extra_mined:
            for e in load_mined(extra_mined):
                eps[(e.repo, e.pr_number)] = e
        self.eps = eps
        self.keys, self.splits, self.legit_empty = [], [], []
        for k, e in eps.items():
            s = hunk_split(e)
            if s is None:
                continue
            path, prefix, gold, suffix = s
            if not gold.strip():
                continue                      # pure deletion: no target codes
            self.keys.append(k)
            self.splits.append((prefix, gold, suffix))
            # Ruling 0: an empty canvas is a DEFECT unless the PR added a
            # new file (no base file exists by nature: every hunk of that
            # file has empty old_lines).
            self.legit_empty.append(
                not (prefix.strip() or suffix.strip()) and
                all(not any(l.strip() for l in h.old_lines)
                    for h in e.hunks if h.path == path))
            if max_episodes and len(self.keys) >= max_episodes:
                break
        check_canvas(self.splits, min_canvas_frac, allow_empty_canvas,
                     legit=self.legit_empty)
        self.n_ctx, self.n_tgt = n_ctx_windows, n_tgt_windows
        self.task_latents = task_latents
        self.task_pool = task_pool

        self.model = build_model("60m", 3)
        self.model.load_state_dict(
            torch.load(codec_ckpt, map_location=device))
        self.model.eval()
        self.model.to(device)
        from transformers import GPT2TokenizerFast
        self.tok = GPT2TokenizerFast.from_pretrained("gpt2")

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, i):
        from src.train_augment import content_len
        prefix, gold, suffix = self.splits[i]
        ctx = torch.cat([
            _encode(self.model, self.tok, prefix[-384:], self.n_ctx // 2),
            _encode(self.model, self.tok, suffix[:96],
                    self.n_ctx - self.n_ctx // 2)])
        ctx = torch.cat([ctx, torch.zeros(
            self.n_ctx * N_CODES_PER_WINDOW - len(ctx), dtype=torch.long)])
        tgt = _encode(self.model, self.tok, gold, self.n_tgt)
        # honest mask (2026-12-01): only real-content codes count.
        # Whole EOS-window filler trained to 99.1% as constant freebies
        # and inflated every score/loss by ~49% on short-gold episodes.
        # Caveat: golds shorter than 48 tokens still carry intra-window
        # EOS-pad junk inside their single content window (codec F22).
        n_content = content_len(len(self.tok.encode(gold)), self.n_tgt)
        mask = torch.zeros(self.n_tgt * N_CODES_PER_WINDOW, dtype=torch.bool)
        mask[:n_content] = True
        tgt = torch.cat([tgt, torch.zeros(len(mask) - len(tgt),
                                          dtype=torch.long)])
        if self.task_pool is not None:
            task = self.task_pool[i]
        else:
            task = torch.zeros(self.task_latents, 1536)
        repo, pr = self.keys[i]
        meta = {"repo": repo, "pr": pr, "gold_text": gold,
                "n_real_tgt_codes": int(mask.sum())}
        return ctx, tgt, task, mask, meta


class _TaskPoolHost(Protocol):
    """Structural type: anything holding task_pool with a length (the real
    NibDataset and test fakes both satisfy this)."""
    task_pool: torch.Tensor | None
    def __len__(self) -> int: ...


def attach_task_pool(ds: _TaskPoolHost, pool: torch.Tensor | None) -> None:
    """F19 fix (2026-11-29): the trainer loaded the task cache and DROPPED it
    — ds.task_pool stayed None, every batch trained with zeroed instructions
    for 2 legs. Central attachment with hard length guard: a cache built for
    a different episode count must CRASH, not silently misindex."""
    if pool is None:
        return
    if pool.shape[0] != len(ds):
        raise ValueError(
            f"task pool has {pool.shape[0]} entries but dataset has "
            f"{len(ds)} episodes — rebuild the cache (build_task_cache) "
            f"before training; refusing to silently misindex (F19 law)")
    if pool.abs().sum() == 0:
        raise ValueError("task pool is all zeros — instructions missing "
                         "(F19 law)")
    ds.task_pool = pool


def build_task_cache(ds: NibDataset, out_path, writer_device="cuda"):
    """One pass of the frozen writer over every episode's task_text ->
    (N, 16, 1536) pooled trunk hidden states, saved to out_path."""
    from src.writer import load_writer, trunk_hidden
    w, wtok = load_writer()
    w = w.to(writer_device)
    out = []
    for i, (repo, pr) in enumerate(ds.keys):
        ep = ds.eps[(repo, pr)]
        with torch.no_grad():
            h = trunk_hidden(w, wtok, (ep.task_text or "")[:1000]).cpu()
        h = h[0] if h.dim() == 3 else h          # (B,T,H) -> (T,H)
        if h.shape[0] == 0:
            out.append(torch.zeros(ds.task_latents, 1536))
        else:
            idx = torch.linspace(0, h.shape[0] - 1,
                                 ds.task_latents).long()
            out.append(h[idx].float())
        if (i + 1) % 20 == 0:
            print(f"task cache {i + 1}/{len(ds)}", flush=True)
    pool = torch.stack(out)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(pool, out_path)
    return pool
