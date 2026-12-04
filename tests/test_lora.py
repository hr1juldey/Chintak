"""LoRA (src/lora.py): zero-start identity, the forward formula, and merge equivalence."""
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.lora import LoRALinear, inject_lora, lora_state_dict, load_adapter, merge_adapter  # noqa: E402


class _Body(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.ModuleDict({"attn": nn.ModuleDict({"q_proj": nn.Linear(8, 8), "v_proj": nn.Linear(8, 8)}),
                                                    "mlp": nn.ModuleDict({"down_proj": nn.Linear(16, 8)})})])
        self.head = nn.Linear(8, 5)

    def forward(self, x):
        return x + self.layers[0].mlp.down_proj(torch.cat([x, x], -1)) * 0.1


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = _Body()
        self.lm_head = nn.Linear(8, 5)

    def forward(self, x):
        return self.lm_head(self.model(x))


def test_injected_model_starts_identical_and_adapts_only_targets():
    m = _Model()
    x = torch.randn(3, 8)
    y0 = m(x)
    for p in m.parameters():                      # as in scripts/ar_sft.py: freeze everything, then inject
        p.requires_grad_(False)
    loras = inject_lora(m, r=4, alpha=8)
    assert len(loras) == 3, "q_proj, v_proj, down_proj only: lm_head and model.head stay untouched"
    assert torch.equal(m(x), y0), "B = 0 means the injected model equals its base before training"
    trainable = {n for n, p in m.named_parameters() if p.requires_grad}
    assert trainable == {"model.layers.0.attn.q_proj.A", "model.layers.0.attn.q_proj.B",
                         "model.layers.0.attn.v_proj.A", "model.layers.0.attn.v_proj.B",
                         "model.layers.0.mlp.down_proj.A", "model.layers.0.mlp.down_proj.B"}


def test_forward_matches_formula_and_merge_folds_it_into_the_base():
    m = _Model()
    inject_lora(m, r=4, alpha=8, dropout=0.0)
    x = torch.randn(6, 8)
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, LoRALinear):
                mod.B.normal_()
        ref = x @ (m.model.layers[0].attn.q_proj.base.weight.T + m.model.layers[0].attn.q_proj.delta().T) + m.model.layers[0].attn.q_proj.base.bias
        assert torch.allclose(m.model.layers[0].attn.q_proj(x), ref, atol=1e-5)
        sd = lora_state_dict(m)
        q = m.model.layers[0].attn.q_proj
        w_before, delta = q.base.weight.clone(), q.delta()
        y_lora = m(x)
        n = merge_adapter(m, sd)
    assert n == 3 and not any(isinstance(mod, LoRALinear) for mod in m.modules())
    assert torch.allclose(m(x), y_lora, atol=1e-5), "merged base behaves as the adapted model"
    assert torch.allclose(m.model.layers[0].attn.q_proj.weight, w_before + delta, atol=1e-5), "W' = W + B A alpha/r"


def test_load_adapter_restores_a_saved_adapter():
    import copy

    base = _Model()
    a, b = copy.deepcopy(base), copy.deepcopy(base)          # same frozen base weights in both
    inject_lora(a, r=4, alpha=8)
    inject_lora(b, r=4, alpha=8)                             # its own random A, B = 0
    x = torch.randn(2, 8)
    with torch.no_grad():
        for mod in a.modules():
            if isinstance(mod, LoRALinear):
                mod.B.normal_()
    assert not torch.allclose(a(x), b(x))
    assert load_adapter(b, lora_state_dict(a)) == 3
    assert torch.allclose(a(x), b(x))
