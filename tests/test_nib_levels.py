import torch
from src.nib_levels import TOOLS, action_to_levels, levels_to_tool_call, render_context, corrupt_plan


def test_edit_roundtrip():
    call = {"name": "edit", "arguments": {"path": "a/b.py",
            "edits": [{"oldText": "x = 1", "newText": "x = 2"}]}}
    lv = action_to_levels(call)
    assert lv["tool"] == "edit" and lv["path"] == "a/b.py" and lv["old"] == "x = 1" and lv["new"] == "x = 2"
    assert levels_to_tool_call(lv) == call


def test_bash_read_write_shapes():
    assert action_to_levels({"name": "bash", "arguments": {"command": "ls"}}) == \
        {"tool": "bash", "path": "", "old": "", "new": "ls"}
    assert action_to_levels({"name": "read", "arguments": {"path": "x"}})["path"] == "x"
    w = action_to_levels({"name": "write", "arguments": {"path": "x", "content": "c"}})
    assert w["new"] == "c" and levels_to_tool_call(w)["arguments"] == {"path": "x", "content": "c"}
    assert action_to_levels(None)["tool"] == "stop"
    assert set(TOOLS) == {"read", "write", "edit", "bash", "stop"}


def test_render_context_is_deterministic_and_drops_oldest():
    t = render_context("SYS", "TASK", [{"call": {"name": "read", "arguments": {"path": "x"}}, "id": "i1"},
                                        {"out": "hello", "id": "i1"}])
    assert t == render_context("SYS", "TASK", [{"call": {"name": "read", "arguments": {"path": "x"}}, "id": "i1"},
                                               {"out": "hello", "id": "i1"}])
    assert "SYS" in t and "TASK" in t and "hello" in t and "<tool_call>" in t
    assert t.endswith("<|im_start|>assistant\n")
    many = [{"call": {"name": "bash", "arguments": {"command": f"c{i}"}, "id": f"i{i}"}, "out": "o" * 10, "id": f"i{i}"}
            for i in range(400)]
    r = render_context("SYS", "TASK", many, max_chars=5000)
    assert len(r) <= 5100 and "TASK" in r and "c399" in r


def test_corruption_never_touches_tool_or_targets():
    torch.manual_seed(0)
    ids = torch.tensor([[5, 6, 7, 8, 9, 10]])
    lvl = torch.tensor([[1, 1, 2, 2, 3, 4]])
    for _ in range(20):
        c = corrupt_plan(ids, lvl)
        assert c[0, :2].tolist() == [5, 6]
        assert (c >= 0).all() and (c < 151936).all()
    assert corrupt_plan(ids, lvl, rate=0.0).tolist() == ids.tolist()
    full = corrupt_plan(ids, lvl, rate=1.0)
    assert full[0, 2:].tolist() != ids[0, 2:].tolist()


def test_multi_edit_read_window_bash_timeout_roundtrip():
    from src.nib_levels import SEP
    call = {"name": "edit", "arguments": {"path": "p.py", "edits": [
        {"oldText": "a", "newText": "b"}, {"oldText": "c\nd", "newText": "e"}]}}
    lv = action_to_levels(call)
    assert lv["old"] == "a" + SEP + "c\nd" and lv["new"] == "b" + SEP + "e"
    assert levels_to_tool_call(lv) == call
    # path may live per-edit instead of at the top level
    call2 = {"name": "edit", "arguments": {"edits": [{"oldText": "a", "newText": "b", "path": "q.py"}]}}
    # per-edit path is normalised to the top level (the decoder has no way to know it was per-edit):
    # the round trip differs, so the yield gate counts and drops such turns (4 of 3281 tonight)
    assert action_to_levels(call2)["path"] == "q.py"
    assert levels_to_tool_call(action_to_levels(call2)) == {"name": "edit", "arguments": {
        "path": "q.py", "edits": [{"oldText": "a", "newText": "b"}]}}
    r = {"name": "read", "arguments": {"path": "x", "offset": 10, "limit": 40}}
    assert levels_to_tool_call(action_to_levels(r)) == r
    b = {"name": "bash", "arguments": {"command": "ls", "timeout": 600}}
    assert levels_to_tool_call(action_to_levels(b)) == b
    # a separator collision is caught by the round trip (the encoder must not silently merge)
    bad = {"name": "edit", "arguments": {"path": "p", "edits": [{"oldText": SEP, "newText": "b"}]}}
    assert levels_to_tool_call(action_to_levels(bad)) != bad
