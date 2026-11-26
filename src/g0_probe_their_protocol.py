"""G0 probe: tokenizer roundtrip under THEIR protocol (unpadded, unclipped, <=48 tok).

Their VQVAETokenizer.reconstruct() has a CPU-device assumption, so the same
logic is replicated inline with the input tensor on CUDA.
"""

import pickle
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reference" / "ncm"))

from tokenization.vqvae_tokenizer import VQVAETokenizer  # noqa: E402

SNAP = Path(
    "~/.cache/huggingface/hub/models--hazyresearch--ncm-checkpoints/"
    "snapshots/171e156fdf51d73e5013087e8eb45eb68c31fd39"
).expanduser()

config = OmegaConf.load(ROOT / "reference/ncm/config/eval/xsum.yaml")
config.tokenizer.vqvae.checkpoint_path = str(SNAP / "xsum" / "tokenizer.pt")
tokenizer = VQVAETokenizer.from_config(config.tokenizer)
tokenizer.vqvae.cuda().eval()

refs = pickle.load((ROOT / "data/xsum/reference_summaries.pickle").open("rb"))[:1000]
exact = skipped = 0
n_ok = 0
with torch.inference_mode():
    for ref in refs:
        ids = tokenizer.pre_tokenizer.encode(ref)
        if len(ids) > 48:
            skipped += 1
            continue
        n_ok += 1
        idx = torch.tensor(ids, dtype=torch.long, device="cuda").unsqueeze(0)
        logits = tokenizer.vqvae.reconstruct(idx)
        x = torch.argmax(logits, dim=-1).squeeze().tolist()
        recon = tokenizer.pre_tokenizer.decode(x)
        if recon.strip() == ref.strip():
            exact += 1

print(
    f"RESULT their-protocol unpadded: {exact}/{n_ok} = {exact / n_ok:.4f} exact; "
    f"skipped>48tok: {skipped}/1000",
    flush=True,
)
