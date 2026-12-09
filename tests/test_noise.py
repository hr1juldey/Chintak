"""Check 4, NOISE: the authors' conditioning corruption on the control's lesson, its switch, and its page."""
from __future__ import annotations

import contextlib
import inspect
import json
from types import SimpleNamespace

import torch

import scripts.writer_exp.body as BODY
from scripts.writer_exp import noise_test as N
from scripts.writer_exp import writer_train as W

BIG = [torch.zeros(1, 20000, dtype=torch.long) for _ in range(48)]      # 48 levels, 20,000 codes each, all 0
LEVELS = [4, 8, 12, 16] + [32] * 44
LESSON = SimpleNamespace(page=list(range(1, 13)), span=(4, 12), ctx=[1, 2, 3])


def fake_run(monkeypatch, noise: bool):
    """A Run with no model: the lesson's parts are watched, the teacher's codes are all 0, the head scores 50 classes."""
    run, seen = W.Run.__new__(W.Run), {}
    run.dev, run.amp, run.pad_id, run.noise = torch.device("cpu"), False, 99, noise
    run.levels, run.n_codes = LEVELS, 50
    run.rel, run.model, run.head = SimpleNamespace(model=SimpleNamespace(vq=None)), None, None

    def cum(vq, given, k):
        seen["k"], seen["given"] = k, given
        return torch.zeros(1, 1024, 4)

    monkeypatch.setattr(W.TG, "teacher_codes", lambda model, frame: (None, None))
    monkeypatch.setattr(W.TG, "split_codes", lambda idx, levels: [torch.zeros(1, n, dtype=torch.long) for n in levels])
    monkeypatch.setattr(W.TG, "readout_tokens", lambda model, z: torch.zeros(1, 8, dtype=torch.long))
    monkeypatch.setattr(W.P1, "cum_latent", cum)
    monkeypatch.setattr(W.P1, "code_logits", lambda *a: torch.zeros(1, 1, 50, requires_grad=True))
    monkeypatch.setattr(BODY, "autocast_ctx", lambda dev, amp: contextlib.nullcontext())
    return run, seen


def test_the_share_falls_by_a_straight_line_from_the_coarsest_level_to_the_finest():
    def share(lv):
        return W.Run.noise_share(lv, 48)                                  # a plain rule: it needs nothing from the run

    assert share(1) == 0.75 and share(48) == 0.25                         # the authors' line, as read
    assert abs(share(27) - 0.4734) < 1e-4 and abs(share(24) - 0.5053) < 1e-4   # below the taught band: 0.75 to 0.47
    assert all(share(l) > share(l + 1) for l in range(1, 48))             # it only falls


def test_every_single_code_is_replaced_on_its_own_with_its_level_s_share_and_never_a_label():
    torch.manual_seed(0)
    holder = W.Run.__new__(W.Run)
    holder.n_codes = 50
    out = holder.noise_codes(BIG, 28)
    kept = [(o == 0).float().mean().item() for o in out]
    assert abs(1 - kept[0] - W.NOISE[0]) < 0.03                           # level 1: about 0.75 of its codes replaced
    assert abs(1 - kept[26] - W.Run.noise_share(27, 48)) < 0.03           # level 27: its own, smaller share
    assert kept[27] == 1.0 and kept[39] == 1.0                            # levels 28 and up are labels: clean
    assert (out[0] != 0).any() and (out[0] == 0).any()                     # inside one level some go and some stay
    assert all(0 <= int(c) < 50 for c in out[0][0])                        # a random code is a code of the book
    assert all((b == 0).all() for b in BIG)                               # the list it was given is not written into


def test_the_lesson_reads_noisy_codes_and_teaches_a_clean_label(monkeypatch):
    torch.manual_seed(0)
    run, seen = fake_run(monkeypatch, noise=True)
    loss = run.teach_one(LESSON, 28, (3,))
    given = seen["given"]
    assert seen["k"] == 27 and loss.requires_grad
    assert (given[2] != 0).any() and (given[2] == 0).any()                 # level 3 was asked as a swap: some codes go, not the level
    assert (given[26] != 0).any() and (given[27] == 0).all()               # the codes it reads are noisy, the label is clean
    run, seen = fake_run(monkeypatch, noise=False)
    run.teach_one(LESSON, 28, (3,))
    given = seen["given"]
    assert (given[2] != 0).all() and (given[26] == 0).all()                # off: the night run's whole-level swap, as before


def test_the_switch_is_off_unless_asked():
    init, main = inspect.getsource(W.Run.__init__), inspect.getsource(W.main)
    assert 'self.noise = bool(getattr(a, "noise", False))' in init and '"--noise", action="store_true"' in main
    assert 'getattr(self, "noise", False)' in inspect.getsource(W.Run.teach_one)


def test_the_page_is_check_threes_page_with_its_own_question(tmp_path, capsys):
    def row(step, free, kind="judge", gain=0.745):
        return {"kind": kind, "step": step, "free": {"own_tokens_right": free, "levels": list(range(28, 41)),
                                                     "level_codes_right_pct": [90.0] * 5 + [40.0] * 8}, "gain": gain,
                "above": 11, "level32_pct": 49.4, "floor32": 1.28}

    judge, control, out = tmp_path / "judge.jsonl", tmp_path / "control.jsonl", tmp_path / "noise.txt"
    judge.write_text("\n".join(json.dumps(r) for r in [row(10000, 21.3, "judge_only"), row(11000, 24.0, gain=0.9),
                                                       row(12000, 26.0, gain=1.0), row(13000, 29.5, gain=1.1)]) + "\n")
    control.write_text("\n".join(json.dumps(r) for r in [row(10000, 21.29, "judge_only"), row(11000, 21.4),
                                                         row(13000, 21.5)]) + "\n")
    assert N.main([str(judge), str(out), str(control)]) == 0
    text = out.read_text()
    assert "The control read: step 0: 21.29; step 1000: 21.40; step 3000: 21.50 of 100 tokens free." in text
    assert "CHECK 4, NOISE." in text and "VERDICT: PASS" in text and "CHECK 3" not in text
    assert "the authors' conditioning corruption" in text and "whole-level swaps leave it?" in text
    assert "Free writing rose 8.20 of 100 tokens" in text and "step 0: coarse 90.00; fine 40.00" in text
    assert "CHECK 4, noise: VERDICT: PASS" in capsys.readouterr().out
