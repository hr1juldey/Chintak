"""Download the remaining The Stack data/python shards (network + disk only,
zero GPU / zero interference with training). Purpose: rare-token variety for
the codec corpus — the pre-registered lever if leg-2/3 diagnostics still show
a thin rare-token tail. ~47 GB total, ~504 GB free. Resumable.
"""
import os
from huggingface_hub import snapshot_download

# auth: machine is logged in as riju279 (token from HF env/cred file)
snapshot_download(
    repo_id="bigcode/the-stack",
    repo_type="dataset",
    allow_patterns=["data/python/*"],
    local_dir="data/stack_python",
    max_workers=4,
)
print("DONE: shards in data/stack_python")
