"""scale/restore must be exact inverses and k=2 must double the tensor."""
import torch
import torch.nn as nn
from scripts.diagnose_task_gain import scale_task_proj, restore_task_proj


class _M(nn.Module):
    def __init__(self):
        super().__init__()
        self.task_proj = nn.Linear(8, 4)


def test_scale_then_restore_is_identity():
    m = _M()
    before = m.task_proj.weight.data.clone()
    saved = scale_task_proj(m, 4.0)
    restore_task_proj(m, saved)
    assert torch.equal(m.task_proj.weight.data, before)


def test_scale_doubles():
    m = _M()
    before = m.task_proj.weight.data.clone()
    scale_task_proj(m, 2.0)
    assert torch.allclose(m.task_proj.weight.data, before * 2.0)


def test_bias_scaled_and_restored():
    m = _M()
    b0 = m.task_proj.bias.data.clone()
    saved = scale_task_proj(m, 3.0)
    assert torch.allclose(m.task_proj.bias.data, b0 * 3.0)
    restore_task_proj(m, saved)
    assert torch.equal(m.task_proj.bias.data, b0)
