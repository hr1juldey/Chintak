"""Check 3, ONE PASS: the lesson (one pass of the body, the head at all 13 taught levels), its switch, and its page."""
from __future__ import annotations

import contextlib
import inspect
import json
import math
from types import SimpleNamespace

import torch

import scripts.writer_exp.body as BODY
from scripts.writer_exp import onepass_test as O
from scripts.writer_exp import writer_train as W

LEVELS = [4, 8, 12, 16] + [32] * 44          # 48 levels; the taught ones (28 to 40) have 32 units each
PAGE = list(range(1, 13))                      # a page of 12 tokens
SPAN = (4, 12)                                 # its hole: the last 8 tokens
LESSON = SimpleNamespace(page=PAGE, span=SPAN, ctx=[1, 2, 3])


class FakeHead(torch.nn.Module):
    """Writes the true class's logit as (k - 26): one level's loss can then be told from another's."""

    def __init__(self):
        super().__init__()
        self.seen = []

    def forward(self, h, k):
        self.seen.append(k)
        true = torch.full((1, h.shape[1], 1), float(k - 26)) + 0.0 * h[:, 0, 0][:, None, None]
        return torch.cat([true, torch.zeros(1, h.shape[1], 49)], dim=-1)


def fake_run(monkeypatch) -> tuple:
    """A Run with no model: every part the lesson touches is watched; the teacher's codes are all 0."""
    run, seen = W.Run.__new__(W.Run), {}
    run.dev, run.amp, run.pad_id = torch.device("cpu"), False, 99
    run.levels, run.n_codes = LEVELS, 50
    run.rel, run.model, run.head = SimpleNamespace(model=SimpleNamespace(vq=None)), None, FakeHead()

    def cum(vq, given, k):
        seen["k"], seen["given"] = k, given
        return torch.zeros(1, 1024, 4)

    def body(model, soft, way, ctx, hole):
        seen["passes"] = seen.get("passes", 0) + 1
        seen["hole"] = tuple(int(t) for t in hole[0])
        return torch.zeros(1, ctx.shape[1] + hole.shape[1], 8, requires_grad=True)

    monkeypatch.setattr(W.TG, "teacher_codes", lambda model, frame: (None, None))
    monkeypatch.setattr(W.TG, "split_codes", lambda idx, levels: [torch.zeros(1, n, dtype=torch.long) for n in levels])
    monkeypatch.setattr(W.TG, "readout_tokens", lambda model, z: torch.zeros(1, SPAN[1] - SPAN[0], dtype=torch.long))
    monkeypatch.setattr(W.P1, "cum_latent", cum)
    monkeypatch.setattr(W.P1, "body_state", body)
    monkeypatch.setattr(BODY, "autocast_ctx", lambda dev, amp: contextlib.nullcontext())
    return run, seen


def test_the_lesson_is_one_pass_of_the_body_and_the_head_at_all_thirteen_levels(monkeypatch):
    run, seen = fake_run(monkeypatch)
    loss = run.teach_all(LESSON, ())
    assert seen["passes"] == 1 and seen["k"] == 27                 # the levels below the band, as level 28's lesson reads them
    assert sorted(run.head.seen) == list(range(27, 40))              # levels 28 to 40, each once
    assert len(seen["hole"]) == SPAN[1] - SPAN[0]                    # the hole as the readout gave it
    want = sum(math.log(49 + math.exp(x)) - x for x in range(1, 14)) / 13
    assert abs(float(loss) - want) < 1e-4 and loss.requires_grad     # the mean of the 13 level losses
    loss.backward()                                                  # and the gradient reaches the body's state


def test_only_the_swapped_levels_the_pass_reads_are_disturbed(monkeypatch):
    run, seen = fake_run(monkeypatch)
    torch.manual_seed(0)
    run.teach_all(LESSON, (3, 28, 40))
    given = seen["given"]
    assert bool((given[2] != 0).any())                                # level 3 is below the band: the pass reads it
    assert bool((given[27] == 0).all() and (given[39] == 0).all())    # levels 28 and 40 are labels here: clean


def test_the_switch_chooses_the_lesson_and_is_off_unless_asked():
    got = []
    run = SimpleNamespace(one_pass=True, teach_all=lambda lesson, swaps: got.append(("all", swaps)) or 1.0,
                          teach_one=lambda lesson, level, swaps: got.append(("one", level, swaps)) or 2.0)
    assert W.Run.teach(run, LESSON, 5, (3,)) == 1.0 and got == [("all", (3,))]
    run.one_pass = False
    assert W.Run.teach(run, LESSON, 5, (3,)) == 2.0 and got[-1] == ("one", 5, (3,))
    loop_source = inspect.getsource(W.Run.loop)
    assert "loss = self.teach(lesson, level, swaps)" in loop_source
    assert "teach_one(lesson, level, swaps)" not in loop_source        # the loop has one door to the lesson
    assert 'self.one_pass = bool(getattr(a, "one_pass", False))' in inspect.getsource(W.Run.__init__)
    assert '"--one-pass", action="store_true"' in inspect.getsource(W.main)


def test_the_gate_needs_eight_up_judges_that_rise_and_the_gain_kept():
    gain = {0: 0.745, 1000: 0.9, 2000: 1.0, 3000: 1.1}
    ok = O.verdict({0: 21.3, 1000: 24.0, 2000: 26.0, 3000: 29.5}, gain)
    assert ok["verdict"] == "PASS" and ok["rise"] == 8.2 and all(ok["holds"].values())
    short = O.verdict({0: 21.3, 1000: 24.0, 2000: 26.0, 3000: 29.2}, gain)        # 7.9 up
    assert short["verdict"] == "FAIL" and short["holds"] == {"up": False, "rising": True, "gain": True}
    dipped = O.verdict({0: 21.3, 1000: 24.0, 2000: 23.5, 3000: 30.0}, gain)      # a judge under the one before
    level = O.verdict({0: 21.3, 1000: 24.0, 2000: 24.0, 3000: 30.0}, gain)       # equal is not above
    assert dipped["holds"]["rising"] is False and level["holds"]["rising"] is False
    lost = O.verdict({0: 21.3, 1000: 24.0, 2000: 26.0, 3000: 29.5}, {0: 0.745, 3000: 0.6})     # 0.145 under its start
    kept = O.verdict({0: 21.3, 1000: 24.0, 2000: 26.0, 3000: 29.5}, {0: 0.745, 3000: 0.645})    # the edge: 0.10 under
    assert lost["holds"]["gain"] is False and kept["holds"]["gain"] is True and kept["gain_move"] == -0.1
    edge = O.verdict({0: 21.5, 1000: 24.0, 2000: 26.0, 3000: 29.5}, gain)      # exactly 8 up: "8 or more"
    assert edge["verdict"] == "PASS" and edge["rise"] == 8.0
    unread = O.verdict({1000: 24.0, 2000: 26.0}, {0: 0.745})
    assert unread["verdict"] == "NOT READ" and unread["missing"] == [0, 3000]


def test_the_judge_keeps_its_own_codes_by_level_so_coarse_and_fine_can_be_read_apart(monkeypatch):
    from test_show_sample import fake_trainer
    run = fake_trainer(monkeypatch, n_pages=12, own_wrong=False)
    right = W.P1.code_logits

    def coarse_right_only(model, head, soft, way, ctx, hole, rows, j):
        out = right(model, head, soft, way, ctx, hole, rows, j)
        if j + 1 > 32:                                   # levels 33 to 40: the body's own code is wrong there
            out = torch.zeros_like(out)
            out[:, :, (j + 8) % 50] = 1.0
        return out

    monkeypatch.setattr(W.P1, "code_logits", coarse_right_only)
    free = run.free_write(None)
    assert free["level_codes_right_pct"] == [100.0] * 5 + [0.0] * 8     # levels 28 to 32 right, 33 to 40 wrong
    assert free["codes_right_pct"] < 50.0                                # the old whole number still counts every level
    row = {"kind": "judge", "step": 10000, "free": {"own_tokens_right": 21.0, "levels": list(range(28, 41)),
                                                  "level_codes_right_pct": [90.0] * 5 + [40.0] * 8}}
    assert O.band([row], "coarse") == {0: 90.0} and O.band([row], "fine") == {0: 40.0}
    assert O.band([{"kind": "judge", "step": 10000, "free": {"own_tokens_right": 21.29}}], "coarse") == {}   # an older row


def test_the_page_shows_the_gate_the_judges_and_the_control_beside(tmp_path, capsys):
    def row(step, free, kind="judge", gain=0.745):
        return {"kind": kind, "step": step, "free": {"own_tokens_right": free, "levels": list(range(28, 41)),
                                                    "level_codes_right_pct": [90.0] * 5 + [40.0] * 8}, "gain": gain, "above": 11,
                "level32_pct": 49.4, "floor32": 1.28}

    judge, control, out = tmp_path / "judge.jsonl", tmp_path / "control.jsonl", tmp_path / "onepass.txt"
    judge.write_text("\n".join(json.dumps(r) for r in [row(10000, 21.3, "judge_only"), row(11000, 24.0, gain=0.9),
                                                        row(12000, 26.0, gain=1.0), row(13000, 29.5, gain=1.1)]) + "\n")
    control.write_text("\n".join(json.dumps(r) for r in [row(10000, 21.29, "judge_only"), row(11000, 21.4),
                                                         row(13000, 21.5)]) + "\n")
    assert O.main([str(judge), str(out), str(control)]) == 0
    text = out.read_text()
    assert "VERDICT: PASS" in text and "Free writing rose 8.20 of 100 tokens" in text
    assert "step 3000: 29.50 of 100 tokens free" in text and "the gain moved +0.355 nats" in text
    assert "step 0: coarse 90.00; fine 40.00" in text and "step 3000: coarse 90.00; fine 40.00" in text
    assert "The control read: step 0: 21.29; step 1000: 21.40; step 3000: 21.50 of 100 tokens free." in text
    assert "One pass against the control at 3000 steps: 29.50 against 21.50, 8.00 between them." in text
    assert "VERDICT: PASS" in capsys.readouterr().out
    assert O.main([str(judge), str(out)]) == 0 and "The control read:" not in out.read_text()
    failing = tmp_path / "failing.jsonl"
    failing.write_text("\n".join(json.dumps(r) for r in [row(10000, 21.3, "judge_only"), row(11000, 24.0),
                                                          row(12000, 23.5), row(13000, 30.0)]) + "\n")
    page = tmp_path / "fail.txt"
    assert O.main([str(failing), str(page)]) == 0
    assert "VERDICT: FAIL (a judge was not above the one before)" in page.read_text()
