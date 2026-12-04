import torch

from src.nib_levels import action_to_levels, END
from src.nib_action import encode_action, make_inputs, END_ID


def test_f17_shift_no_target_token_at_its_own_input_position():
    from transformers import AutoTokenizer
    from pathlib import Path
    d = next(p for p in (Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-1.5B/snapshots").iterdir() if p.is_dir())
    tok = AutoTokenizer.from_pretrained(str(d))
    assert tok.convert_tokens_to_ids("<|fim_middle|>") == END_ID      # isolated marker, see nib_action.END_ID
    call = {"name": "edit", "arguments": {"path": "a/b.py", "edits": [{"oldText": "x = 1", "newText": "x = 2"}]}}
    tgt, lvl = encode_action(action_to_levels(call), tok)
    assert tgt.shape == lvl.shape and tgt.dim() == 1 and lvl.min() >= 1 and lvl.max() <= 4
    # four end-of-level markers, one per level, each tagged with its level
    assert (tgt == END_ID).sum() == 4
    assert [int(lvl[(tgt == END_ID).nonzero()[i]]) for i in range(4)] == [1, 2, 3, 4]
    # levels are contiguous runs 1..4
    runs = [int(x) for x in [lvl[0]] + [lvl[i] for i in range(1, len(lvl)) if lvl[i] != lvl[i - 1]]]
    assert runs == [1, 2, 3, 4]
    inp = make_inputs(tgt[None], lvl[None], end_id=END_ID, rate=0.0)   # corruption off for the shift check
    assert inp.shape == (1, len(tgt))
    assert inp[0, 0] == END_ID                                  # BOS is the END marker
    assert torch.equal(inp[0, 1:], tgt[:-1])                   # inputs = targets shifted right
    # no input position holds its own target (except BOS position by construction: target[0] != END)
    assert not torch.equal(inp[0], tgt)
    # with corruption on, level-1 input tokens are still untouched and the BOS is still END
    for _ in range(5):
        ic = make_inputs(tgt[None], lvl[None], end_id=END_ID)
        assert ic[0, 0] == END_ID and torch.equal(ic[0][lvl == 1], torch.cat([tgt.new_tensor([END_ID]), tgt[lvl == 1][:-1]]))
    # empty levels: stop action -> four END tokens only
    t2, l2 = encode_action(action_to_levels(None), tok)
    assert t2.tolist()[-4:] == [END_ID] * 4 and l2.max() == 4
