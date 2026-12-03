"""Probes for the NCM-head placement design. Each prints PASS/FAIL/VALUE; nothing is assumed."""
import os, sys, time, math
import torch, torch.nn.functional as F
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig

TRUNK = os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-1.5B/snapshots")
TRUNK = os.path.join(TRUNK, os.listdir(TRUNK)[0])
DORY = os.path.expanduser("~/.cache/huggingface/hub/models--nvidia--NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16/snapshots")
DORY = os.path.join(DORY, os.listdir(DORY)[0])

def sec(t): return f"{time.time()-t:.1f}s"

# ---------- V1: tied embeddings? ----------
cfg = AutoConfig.from_pretrained(TRUNK)
print(f"V1 tie_word_embeddings={getattr(cfg,'tie_word_embeddings',None)} hidden={cfg.hidden_size} layers={cfg.num_hidden_layers} vocab={cfg.vocab_size} ctx={cfg.max_position_embeddings}")

t0 = time.time()
tok = AutoTokenizer.from_pretrained(TRUNK)
m = AutoModelForCausalLM.from_pretrained(TRUNK, dtype=torch.float32).eval()
print(f"loaded trunk fp32 cpu {sec(t0)}")
# ---------- V2: lm_head weights == embed_tokens weights (tied) and logits == h_norm @ E^T ----------
same = m.lm_head.weight.data_ptr() == m.model.embed_tokens.weight.data_ptr()
ids = tok("def f(x):\n    return x +", return_tensors="pt").input_ids
with torch.no_grad():
    out = m(input_ids=ids, output_hidden_states=True)
h_last = out.hidden_states[-1]           # after final norm
E = m.model.embed_tokens.weight
logits_ref = out.logits[0, -1]
logits_tied = h_last[0, -1] @ E.T
err = (logits_ref - logits_tied).abs().max().item()
print(f"V2 lm_head is embed_tokens (same storage)={same}; max|logits - h@E^T|={err:.4e}; top1 ref={logits_ref.argmax().item()} tied={logits_tied.argmax().item()} tok='{tok.decode([logits_ref.argmax().item()])}'")
# ---------- V2b: NCM tied-distance form at init: (2 h.E_i - ||E_i||^2)/scale vs LM logits ----------
E_sq = (E ** 2).sum(-1)
neg_d2 = 2.0 * (h_last[0, -1] @ E.T) - E_sq
kl = F.kl_div(F.log_softmax(neg_d2, -1), F.log_softmax(logits_ref, -1), log_target=True, reduction="sum").item()
top_agree = (neg_d2.argmax() == logits_ref.argmax()).item()
# with the per-token bias removed (what a learned scale cannot fix), i.e. plain dot product:
print(f"V2b distance form vs LM logits: KL={kl:.4f}, top1 agree={top_agree}; ||E_i||^2 spread: min={E_sq.min():.2f} med={E_sq.median():.2f} max={E_sq.max():.2f}")
# ---------- V5: seam hygiene: norms of hidden states per layer at the last position ----------
norms = [hs[0, -1].norm().item() for hs in out.hidden_states]
print("V5 |h| at last position per layer (0=emb,...,28=final-norm): " + " ".join(f"{i}:{n:.1f}" for i, n in enumerate(norms) if i in (0, 7, 14, 21, 27, 28)))
# ---------- V3: 4D attention mask (bidirectional within the last block of 6 positions) ----------
try:
    n = ids.shape[1]; blk = 6
    mask = torch.zeros(1, 1, n, n)
    for i in range(n):
        mask[0, 0, i, i + 1:] = float("-inf")          # causal
    s = n - blk
    mask[0, 0, s:, s:] = 0.0                            # bidirectional within the block
    mask = mask.expand(1, cfg.num_attention_heads, n, n)
    with torch.no_grad():
        out2 = m(input_ids=ids, attention_mask=mask)
    changed = (out2.logits[0, s] - out.logits[0, s]).abs().max().item()
    same_prefix = (out2.logits[0, :s] - out.logits[0, :s]).abs().max().item()
    print(f"V3 4D mask accepted: block-start logit changed by {changed:.3f} (0 means mask ignored), prefix unchanged={same_prefix:.2e}")
except Exception as e:
    print(f"V3 4D mask FAILED: {type(e).__name__}: {str(e)[:200]}")
del m
