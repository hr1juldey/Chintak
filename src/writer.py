"""Frozen writer: Qwen2.5-Coder-1.5B-Base, bf16, never quantized (precision law)."""
from __future__ import annotations
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

WRITER_ID = "Qwen/Qwen2.5-Coder-1.5B"   # verified via HF API; the -Base repo does not exist
FIM_PREFIX, FIM_SUFFIX, FIM_MIDDLE = "<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"


def load_writer(dtype: str = "bfloat16"):
    tok = AutoTokenizer.from_pretrained(WRITER_ID)
    model = AutoModelForCausalLM.from_pretrained(
        WRITER_ID, torch_dtype=getattr(torch, dtype))
    model.eval().requires_grad_(False).cuda()
    return model, tok


def fim_prompt(prefix: str, suffix: str) -> str:
    return f"{FIM_PREFIX}{prefix}{FIM_SUFFIX}{suffix}{FIM_MIDDLE}"


def trunk_hidden(model, tok, text: str) -> torch.Tensor:
    """The 'cut' in cut-the-head: read trunk hidden states, NOT lm_head logits.
    The AR head stays on the module — it is the control arm."""
    ids = tok(text, return_tensors="pt").input_ids.to(model.device)
    out = model.model(ids)
    return out.last_hidden_state


def generate_middle(model, tok, prefix: str, suffix: str,
                    max_new_tokens: int = 256) -> str:
    """Control-arm decode: greedy FIM middle generation."""
    ids = tok(fim_prompt(prefix, suffix), return_tensors="pt").input_ids.cuda()
    out = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False,
                         pad_token_id=tok.eos_token_id,
                         eos_token_id=tok.eos_token_id)
    return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
