"""The frozen body: context features, token proposals for the repair loop, and a disk cache of context features.

Interface (both no-grad):
  features(ids [B, T], pad [B, T]) -> [B, T, H] float32       the final hidden state (after the final norm), or
                                                              hidden_states[layer] when layer is not -1
  propose(ids [B, T], targets [B, T]) -> (proposal [B, T], p_target [B, T])
                                                              the argmax at position t-1 proposes position t; the
                                                              softmax there gives the probability of targets[t];
                                                              position 0 has no causal context: proposal -1, p 1.0

On the card the body is float32 weights under bf16 autocast. On this processor (no native bf16 matmul)
the dry run loads float32 and runs without autocast. FakeBody is the tiny stand-in for the tests.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import torch

BODY_NAME = "Qwen/Qwen2.5-Coder-1.5B"


def autocast_ctx(device: torch.device, amp: bool):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda")


class Body:
    def __init__(self, model, layer: int = -1, tag: str = ""):
        self.m = model.eval()
        for p in self.m.parameters():
            p.requires_grad_(False)
        self.layer = int(layer)
        cfg = model.config
        self.width = int(cfg.hidden_size)
        self.tag = tag or f"{getattr(cfg, '_name_or_path', 'body')}-h{cfg.hidden_size}-L{cfg.num_hidden_layers}-v{cfg.vocab_size}-layer{self.layer}"

    @classmethod
    def load(cls, path: str = BODY_NAME, device="cpu", dtype=torch.float32, layer: int = -1, flash: bool = False) -> "Body":
        """float32 weights (bf16 autocast is the caller's, autocast_ctx). flash=False disables PyTorch's flash-attention
        SDPA kernel for the process (the contract: no flash-attention); the memory-efficient and math kernels stay."""
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        if torch.cuda.is_available() and not flash:
            torch.backends.cuda.enable_flash_sdp(False)
        from transformers import AutoModelForCausalLM
        m = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, attn_implementation="sdpa").to(device)
        return cls(m, layer, tag=f"{path}-h{m.config.hidden_size}-L{m.config.num_hidden_layers}-v{m.config.vocab_size}-layer{layer}-{str(dtype).replace('torch.', '')}")

    @property
    def device(self) -> torch.device:
        return next(self.m.parameters()).device

    @torch.no_grad()
    def features(self, ids: torch.Tensor, pad: torch.Tensor | None = None) -> torch.Tensor:
        """Through the base model (no output layer): the full-vocabulary logits are never built."""
        if pad is None:
            pad = torch.zeros_like(ids, dtype=torch.bool)
        kwargs = dict(input_ids=ids, attention_mask=(~pad).long())
        if self.layer != -1:
            kwargs["output_hidden_states"] = True
        out = self.m.base_model(**kwargs)
        h = out.last_hidden_state if self.layer == -1 else out.hidden_states[self.layer]
        return h.float()

    @torch.no_grad()
    def propose(self, ids: torch.Tensor, targets: torch.Tensor, chunk: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
        """The hidden states are taken from the base model and the output layer is applied in row chunks, so the
        full [B, T, vocab] logits never exist (128 rows: 78 MB a chunk in float32)."""
        B, T = ids.shape
        h = self.m.base_model(input_ids=ids).last_hidden_state          # [B, T, H]
        hg = h[:, :-1].reshape(-1, h.shape[-1])                         # rows t-1 for t = 1..T-1
        tg = targets[:, 1:].reshape(-1)
        prop = torch.empty(hg.shape[0], dtype=torch.long)
        pt = torch.empty(hg.shape[0], dtype=torch.float32)
        for s in range(0, hg.shape[0], chunk):
            lg = self.m.lm_head(hg[s:s + chunk]).float()
            prop[s:s + chunk] = lg.argmax(-1)
            pt[s:s + chunk] = torch.softmax(lg, -1).gather(1, tg[s:s + chunk, None]).squeeze(1)
        proposal = torch.full((B, T), -1, dtype=torch.long, device=h.device)
        p = torch.ones((B, T), dtype=torch.float32, device=h.device)
        proposal[:, 1:] = prop.view(B, T - 1).to(h.device)
        p[:, 1:] = pt.view(B, T - 1).to(h.device)
        return proposal, p


class FakeBody:
    """Two random causal layers (for the tests only). Same interface as Body: features(ids, pad) and
    propose(ids, targets). A position's feature depends on ids[:t+1] only, so a test can tell a wrongly built
    context apart from the right one."""

    def __init__(self, vocab: int = 257, width: int = 32, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        self.emb = torch.randn(vocab, width, generator=g)
        self.w1 = torch.randn(width, width, generator=g) / math.sqrt(width)
        self.w2 = torch.randn(width, width, generator=g) / math.sqrt(width)
        self.out = torch.randn(width, vocab, generator=g) / math.sqrt(width)
        self.k = torch.tensor([0.2, 0.3, 0.5])            # causal kernel of 3: [t-2, t-1, t]
        self.width, self.vocab, self.tag = width, vocab, f"fake-h{width}-L2-v{vocab}"

    def _causal_conv(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)                               # [B, H, T]
        x = torch.nn.functional.pad(x, (2, 0)).unfold(-1, 3, 1)   # [B, H, T, 3] windows ending at t
        return (x * self.k).sum(-1).transpose(1, 2)         # [B, T, H]

    def _hidden(self, ids: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        x = self.emb[ids] * (~pad)[..., None]                 # padding contributes nothing
        x = torch.tanh(self._causal_conv(x) @ self.w1)
        x = torch.tanh(self._causal_conv(x) @ self.w2)
        return x

    @torch.no_grad()
    def features(self, ids: torch.Tensor, pad: torch.Tensor | None = None) -> torch.Tensor:
        if pad is None:
            pad = torch.zeros_like(ids, dtype=torch.bool)
        return self._hidden(ids, pad)

    @torch.no_grad()
    def propose(self, ids: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self._hidden(ids, torch.zeros_like(ids, dtype=torch.bool))
        lg = (h[:, :-1] @ self.out).float()                       # [B, T-1, V]: position t-1's distribution
        B, T = ids.shape
        proposal = torch.full((B, T), -1, dtype=torch.long)
        p = torch.ones((B, T), dtype=torch.float32)
        proposal[:, 1:] = lg.argmax(-1)
        p[:, 1:] = torch.softmax(lg, -1).gather(2, targets[:, 1:, None]).squeeze(-1)
        return proposal, p


def collate_features(feats: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad a list of [T_b, H] features: (feats [B, T, H] float32, pad [B, T] bool)."""
    B = len(feats)
    T = max((f.shape[0] for f in feats), default=0)
    H = feats[0].shape[-1] if feats else 0
    out = torch.zeros((B, T, H), dtype=torch.float32)
    pad = torch.ones((B, T), dtype=torch.bool)
    for b, f in enumerate(feats):
        if f.shape[0]:
            out[b, :f.shape[0]] = f
            pad[b, :f.shape[0]] = False
    return out, pad


class FeatureCache:
    """One file per context under a directory: ids, features, span, arm, page, seed. meta.json names the body;
    a cache written by another body (or layer, or dtype) is refused."""

    def __init__(self, directory, tag: str | None = None, width: int | None = None):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.meta = self.dir / "meta.json"
        if tag is not None:
            if self.meta.exists():
                old = json.loads(self.meta.read_text())
                if old.get("body") != tag:
                    raise ValueError(f"cache {self.dir} was written by body {old.get('body')!r}, this is {tag!r}")
                if width is not None and old.get("width") not in (None, int(width)):
                    raise ValueError(f"cache {self.dir} was written with width {old.get('width')}, this body has {width}")
            else:
                if width is None:
                    raise ValueError("a new cache needs the body's width")
                self.meta.write_text(json.dumps({"body": tag, "width": int(width), "what": "context features of the frozen body, W1"}))
        elif not self.meta.exists():
            raise ValueError(f"cache {self.dir} has no meta.json and no body tag was given")
        meta = json.loads(self.meta.read_text())
        self.tag = meta["body"]
        self.width = int(meta["width"])

    def path(self, namespace: str, arm: str, page: int, seed: int) -> Path:
        return self.dir / f"{namespace}_{arm}_p{int(page):06d}_s{int(seed)}.pt"

    def get(self, namespace: str, arm: str, page: int, seed: int, ctx_ids) -> torch.Tensor | None:
        p = self.path(namespace, arm, page, seed)
        if not p.exists():
            return None
        try:
            d = torch.load(p, map_location="cpu", weights_only=False)
        except Exception:  # noqa: BLE001 - an unreadable entry is a miss
            return None
        if d.get("ids") is None or d["ids"].shape != tuple(ctx_ids.shape) or not torch.equal(d["ids"], torch.as_tensor(ctx_ids, dtype=torch.long)):
            return None
        return d["feat"].float()

    def put(self, namespace: str, arm: str, page: int, seed: int, ctx_ids, feat: torch.Tensor, span=None) -> None:
        p = self.path(namespace, arm, page, seed)
        store = feat.to(torch.float16) if feat.dtype in (torch.bfloat16, torch.float16) else feat.float()
        d = {"ids": torch.as_tensor(ctx_ids, dtype=torch.long), "feat": store,
             "span": [int(span.a), int(span.b)] if span is not None else None,
             "arm": arm, "page": int(page), "seed": int(seed), "body": self.tag}
        tmp = p.with_suffix(".tmp")
        torch.save(d, tmp)
        os.replace(tmp, p)


def ensure_features(body, cache: FeatureCache | None, namespace: str, arm: str, page: int, seed: int,
                    ctx_ids, span=None) -> torch.Tensor:
    """[T, H] float32 features of one context: from the cache when it holds exactly these ids, else from the body
    (and then cached). body=None with a miss is an error: nothing may silently train on a missing context."""
    if cache is not None:
        hit = cache.get(namespace, arm, page, seed, ctx_ids)
        if hit is not None:
            return hit
    if body is None:
        raise RuntimeError(f"no body loaded and the cache has no features for {namespace}/{arm}/page {page}/seed {seed}")
    ids = torch.as_tensor(ctx_ids, dtype=torch.long)[None]
    feat = body.features(ids, torch.zeros_like(ids, dtype=torch.bool))[0]
    if cache is not None:
        cache.put(namespace, arm, page, seed, ctx_ids, feat, span)
    return feat
