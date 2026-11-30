"""Graft warm-start transfer: strict-shape copy, explicit skip, loud abort (F19-class guard)."""
import torch

from src.weight_transfer import transfer_weights


def _sd(d=640, task_dim=1536):
    return {"tok_embed.weight": torch.zeros(4096, d),
            "task_proj.weight": torch.zeros(d, task_dim),
            "blocks.0.attn.q.weight": torch.ones(d, d)}


def test_transfer_copies_matching_skips_task_proj():
    src = _sd()
    dst = {"tok_embed.weight": torch.full((4096, 640), 9.0),
           "task_proj.weight": torch.full((640, 2048), 7.0),   # new body dim
           "blocks.0.attn.q.weight": torch.full((640, 640), 9.0)}
    rep = transfer_weights(src, dst, skip=["task_proj"])
    assert torch.equal(dst["tok_embed.weight"], torch.zeros(4096, 640))
    assert torch.equal(dst["task_proj.weight"], torch.full((640, 2048), 7.0))  # untouched
    assert rep.copied == ["tok_embed.weight", "blocks.0.attn.q.weight"]
    assert rep.skipped == ["task_proj.weight"]


def test_transfer_aborts_on_shape_mismatch():
    src = _sd()
    src["tok_embed.weight"] = torch.zeros(2048, 640)   # different codebook size
    dst = _sd()
    try:
        transfer_weights(src, dst, skip=["task_proj"])
        raise AssertionError("must raise on shape mismatch")
    except ValueError as e:
        assert "tok_embed.weight" in str(e) and "shape" in str(e).lower()
