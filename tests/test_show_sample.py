"""The debugging flag `--show` (plan: docs/design/SHOW_FLAG_2026-12-09.md): NCM codes as Python, C and Rust text.

Which pages are shown, the text, the file; then the real `free_write` and `judge` on fakes with the flag
off and on. Central processor only, no card."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.writer_exp import show_sample as SH
from scripts.writer_exp import writer_train as W


def test_show_picks_a_language_at_a_time_and_the_fullest_hole_first():
    langs = ["python", "python", "c", "c", "rust", "rust"]
    nonpad = [10, 256, 256, 3, 0, 200]
    assert SH.pick_pages(langs, nonpad, 3) == [1, 2, 5]          # the padding-only rust page and the 3-token page wait
    assert SH.pick_pages(langs, nonpad, 6) == [1, 2, 5, 0, 3, 4]


def test_show_picks_nothing_on_hostile_counts():
    assert SH.pick_pages(["python", "c", "rust"], [1, 2, 3], 0) == []
    assert SH.pick_pages(["python", "c", "rust"], [1, 2, 3], 50) == [0, 1, 2]
    assert SH.pick_pages([], [], 3) == []
    with pytest.raises(ValueError, match="disagree"):
        SH.pick_pages(["python"], [1, 2], 1)                     # a count a page: the two lists disagree


def fake_decode(ids):
    return " ".join(f"<{i}>" for i in ids)


def test_show_a_panel_is_exactly_its_tokens():
    assert SH.panel(fake_decode, [5, 6, 7]) == "<5> <6> <7>"
    assert SH.panel(fake_decode, [], pad=9) == "(empty)"

    def broken(ids):
        raise RuntimeError("no vocabulary")

    assert SH.panel(broken, [1, 2]) == "DECODE FAILED: RuntimeError: no vocabulary"


def test_show_a_run_of_pads_is_written_once_with_its_count():
    assert SH.panel(fake_decode, [5, 9, 9, 9, 9, 7], pad=9) == "<5> <9> x4 <7>"
    assert SH.panel(fake_decode, [5, 9, 9, 7], pad=9) == "<5> <9> <9> <7>"      # two pads: the plain text
    assert SH.panel(fake_decode, [9, 9, 9, 9], pad=9) == "<9> x4"


def test_show_the_file_names_its_step_and_time_and_never_rewrites_an_earlier_one(tmp_path, monkeypatch):
    text = SH.file_text(8000, "2026-12-09 11:00:00", ["PAGE 1\npython", "PAGE 2\nc"])
    first, rest = text.split("\n", 1)
    assert "step 8000" in first and "2026-12-09 11:00:00" in first and "2 pages" in first
    assert rest.strip() == "PAGE 1\npython\n\nPAGE 2\nc" and text.endswith("\n")
    monkeypatch.setattr(SH.time, "strftime", lambda fmt: "23:59:59")             # the wall clock moves; nothing else may
    again = SH.file_text(8000, "2026-12-09 11:00:01", ["PAGE 1\npython", "PAGE 2\nc"])
    assert again.split("\n", 1)[1] == rest                                  # the clock is in the first line only
    monkeypatch.undo()
    one = SH.write(tmp_path, 8000, text)
    two = SH.write(tmp_path, 8000, text)
    assert one != two and one.parent == two.parent == tmp_path / "examples"
    assert one.name.startswith("show_step_8000_") and one.read_text(encoding="utf-8") == text
    assert two.read_text(encoding="utf-8") == text


def fake_trainer(monkeypatch, n_pages: int = 12, own_wrong: bool = True):
    """A trainer without a model: the REAL `free_write` walks tiny fakes. A page is 16 tokens, the hole the
    middle 8. The teacher's code at level k is k on every page and position; the latent is the sum of the
    codes below; the body's own code is k, or k + 7 when it is wrong; the readout makes (sum mod 50) + 10."""
    import torch
    monkeypatch.setattr(W, "FRAME", 16)
    monkeypatch.setattr(W, "HOLE_JUDGE", 8)
    run = W.Run.__new__(W.Run)
    run.dev, run.amp, run.pad_id = torch.device("cpu"), False, 99
    modes: list[str] = []
    run.model = SimpleNamespace(eval=lambda: modes.append("eval"), train=lambda: modes.append("train"))
    run.modes = modes
    pages = np.array([[10 + (i * 7 + t) % 61 for t in range(16)] for i in range(n_pages)])
    pages[2, 4:12] = 99                                          # a python page whose hole is all padding
    run.judge_pages = pages
    run.judge_langs = [g for g in ("python", "c", "rust") for _ in range(n_pages // 3)]   # a block a language
    run.judge_contexts = lambda: np.zeros((n_pages, 8), dtype=np.int64)
    run.rel = SimpleNamespace(model=SimpleNamespace(vq=None))
    run.levels, run.bank_judge, run.head = list(range(1, 49)), "bank", None

    def logits(model, head, soft, way, ctx, hole, rows, j):
        own = (j + 1 + 7) % 50 if own_wrong else j + 1
        out = torch.zeros(hole.shape[0], len(rows), 50)
        out[:, :, own] = 1.0
        return out

    def cum(vq, codes, k):                                       # the sum of the first k levels; zeros for k = 0
        if k == 0:
            return torch.zeros(codes[0].shape[0], 16, 1)
        return torch.stack(list(codes[:k])).sum(0).float()[..., None]

    monkeypatch.setattr(W.TG, "split_codes", lambda bank, levels: [torch.full((n_pages, 16), lv) for lv in range(1, 49)])
    monkeypatch.setattr(W.P1, "cum_latent", cum)
    monkeypatch.setattr(W.P1, "unit_rows", lambda level, frame, span: (list(range(16)), list(range(16))))
    monkeypatch.setattr(W.P1, "hole_input", lambda rel, way, z, span, device, amp: z[:, span.a:span.b, 0])
    monkeypatch.setattr(W.P1, "code_logits", logits)
    monkeypatch.setattr(W.TG, "readout_tokens", lambda model, z: (z[..., 0].long() % 50) + 10)
    return run


def shown(run, n: int, read=None):
    """The flag on: a judge's free writing with `n` pages kept, and the text they make."""
    show = SH.Show(n, span=run.judge_span, pad=run.pad_id, taught=W.TAUGHT)
    res = run.free_write(show)
    cum = lambda rows, k: W.P1.cum_latent(None, [r[None] for r in rows], k)
    read = read or (lambda lat: W.TG.readout_tokens(None, lat))
    return show, res, show.build(8000, "2026-12-09 11:00:00", fake_decode, cum, read)


def line(block: str, label: str) -> str:
    return next(x for x in block.splitlines() if x.strip().startswith(label)).split(": ", 1)[1]


def rep(token: int, n: int = 8) -> str:
    """A hole of one value repeated (the fakes give every position the same token)."""
    return " ".join(f"<{token}>" for _ in range(n))


def test_show_the_bodys_panel_is_the_bodys_and_the_teachers_is_the_teachers(monkeypatch):
    run = fake_trainer(monkeypatch)
    show, _, text = shown(run, 3)
    assert show.picked == [0, 2, 4]                              # python, c, rust; the padding-only python page waits
    one, two, three = text.split("PAGE ")[1:]
    assert one.startswith("1 OF 3: python") and two.startswith("2 OF 3: c") and three.startswith("3 OF 3: rust")
    assert line(one, "WHAT THE BODY WROTE") == rep(21) and line(one, "THE TEACHER'S CODES") == rep(30)
    assert line(one, "BEFORE THE HOLE") == "<10> <11> <12> <13>" and line(one, "AFTER THE HOLE") == "<22> <23> <24> <25>"
    assert line(one, "THE TRUTH") == " ".join(f"<{t}>" for t in run.judge_pages[0][4:12])
    assert show.kept[0]["page"] == [int(t) for t in run.judge_pages[0]] and run.modes[-1] == "train"


def test_show_the_hole_is_the_judges_hole_and_nothing_outside_it(monkeypatch):
    run = fake_trainer(monkeypatch)
    show, _, text = shown(run, 1)
    kept, block = show.kept[0], text.split("PAGE ")[1]
    assert len(kept["own"]) == len(kept["teach"]) == 8 and len(kept["codes"]) == 48
    assert line(block, "BEFORE THE HOLE") == " ".join(f"<{t}>" for t in run.judge_pages[0][0:4])
    assert line(block, "AFTER THE HOLE") == " ".join(f"<{t}>" for t in run.judge_pages[0][12:16])


def test_show_the_control_holds_when_the_bodys_codes_are_the_teachers(monkeypatch):
    run = fake_trainer(monkeypatch, own_wrong=False)
    run.judge_pages[::2, 4:12] = 30                              # the truth is what the teacher's codes read out to
    _show, res, text = shown(run, 3)
    block = text.split("PAGE ")[1]
    assert res["own_tokens_right"] == 100.0 and res["teacher_tokens_right"] == 100.0
    assert line(block, "WHAT THE BODY WROTE") == line(block, "THE TEACHER'S CODES") == line(block, "THE TRUTH") == rep(30)
    assert "body 100.0 percent, the teacher's codes 100.0 percent" in block


def test_show_the_tokens_shown_are_the_tokens_counted(monkeypatch):
    run = fake_trainer(monkeypatch, n_pages=24)
    _show, res, text = shown(run, 12)                            # every free-writing page (three batches of four)
    numbers = [float(x.split("body ")[1].split(" percent")[0]) for x in text.splitlines() if x.startswith("TOKENS RIGHT")]
    assert len(numbers) == 12 and 0.0 < sum(numbers) / 12 < 100.0
    assert abs(sum(numbers) / 12 - res["own_tokens_right"]) < 0.011
    order = [x.split(": ", 1)[1].split(",")[0] for x in text.splitlines() if x.startswith("PAGE ")]
    assert order == ["python", "c", "rust"] * 4             # a language at a time; the padding-only page waits


def test_show_a_page_asked_for_and_never_kept_is_left_out_not_a_crash(monkeypatch):
    run = fake_trainer(monkeypatch)
    show = SH.Show(3, span=run.judge_span, pad=run.pad_id, taught=W.TAUGHT)
    show.choose(run.judge_pages[::2], run.judge_langs[::2])
    text = show.build(8000, "x", fake_decode, lambda rows, k: W.P1.cum_latent(None, [r[None] for r in rows], k),
                      lambda lat: W.TG.readout_tokens(None, lat))
    assert show.picked == [0, 2, 4] and text.startswith("CHINTAK WRITER, step 8000, x: 0 pages shown.")   # python, c, rust


def test_pick_pages_refuses_a_language_list_that_disagrees_with_its_counts():
    with pytest.raises(ValueError):
        SH.pick_pages(["python"], [1, 2], 1)
    assert SH.pick_pages([], [], 3) == [] and SH.pick_pages(["c"], [0], 0) == [] and SH.pick_pages(["c"], [0], 5) == [0]


def test_show_keeps_copies_not_the_walks_own_tensors():
    span = SimpleNamespace(a=4, b=12)
    show = SH.Show(2, span, 99, tuple(range(28, 41)))
    pages = np.array([[10 + t for t in range(16)] for _ in range(4)])
    show.choose(pages, ["python"] * 4)
    own, teach = torch.full((4, 8), 21), torch.full((4, 8), 30)
    codes = [torch.arange(64).reshape(4, 16) + 1000 * lv for lv in range(48)]
    show.keep(slice(0, 4), pages, own, teach, codes)
    before = [c.tolist() for c in show.kept[0]["codes"]]
    for c in codes:                                              # the walk goes on and reuses its buffers
        c.zero_()
    own.zero_()
    pages[:] = 0
    kept = show.kept[0]
    assert [c.tolist() for c in kept["codes"]] == before and kept["own"] == [21] * 8
    assert kept["page"][4:12] == list(range(14, 22))


def test_show_a_snapshot_sees_only_the_codes_below_its_level(monkeypatch):
    run = fake_trainer(monkeypatch)
    show, _, text = shown(run, 1)
    block = text.split("PAGE ")[1]
    assert line(block, "after level 32") == rep(23) and line(block, "after level 36") == rep(39)     # 378+185, 378+351, mod 50, plus 10
    assert line(block, "after level 40") == rep(21) == line(block, "WHAT THE BODY WROTE")
    codes = show.kept[0]["codes"]
    above = [c.clone() for c in codes[32:]]
    for c in codes[32:]:
        c.zero_()                                                # the codes above 32 changed
    _, _, later = shown_text_of(show, run)
    assert line(later, "after level 32") == rep(23) and line(later, "after level 40") != rep(21)
    for c, old in zip(codes[32:], above):
        c.copy_(old)
    codes[27].zero_()                                            # one of the body's own codes at level 28
    _, _, earlier = shown_text_of(show, run)
    assert line(earlier, "after level 32") != rep(23)


def shown_text_of(show, run):
    cum = lambda rows, k: W.P1.cum_latent(None, [r[None] for r in rows], k)
    read = lambda lat: W.TG.readout_tokens(None, lat)
    return show, None, show.build(8000, "2026-12-09 11:00:00", fake_decode, cum, read)


def test_show_the_pages_carry_no_clock_of_their_own(monkeypatch):
    run = fake_trainer(monkeypatch)
    show, _, text = shown(run, 2)
    monkeypatch.setattr(SH.time, "strftime", lambda fmt: "23:59:59")
    assert shown_text_of(show, run)[2] == text                # the time is written in the first line only


def test_show_a_failing_readout_is_written_and_the_rest_of_the_page_with_it(monkeypatch):
    run = fake_trainer(monkeypatch)

    def broken(lat):
        raise RuntimeError("bad code")

    _show, _, text = shown(run, 2, read=broken)
    assert text.count("READOUT FAILED: RuntimeError: bad code") == 6      # three snapshots, two pages
    assert "WHAT THE BODY WROTE" in text and text.count("PAGE ") == 2


def judged(run, tmp_path):
    """The REAL `judge` and `run_judge` on the fakes, with the flag at `run.show`: the judge row as written."""
    import torch
    run.out, run.mrun, run.hist, run.step = tmp_path, None, [], 8000
    run.why = getattr(run, "why", 0)             # the flag --why off, unless the test set it
    run.map = getattr(run, "map", 0)             # the flag --map off, unless the test set it
    run.lottery = getattr(run, "lottery", 0)     # the flag --lottery off, unless the test set it
    run.top, run.floor, run.last_loss = [0] * 48, [0.0] * 48, 4.5
    run.ent = torch.full((48,), 5.0)
    run.mixer = SimpleNamespace(recent_loss=lambda: 4.5)
    run.tok = SimpleNamespace(decode=lambda ids, skip_special_tokens=False: fake_decode(ids))
    W.P1.true_code_ce = lambda scores, tgt: torch.zeros(scores.shape[0], scores.shape[1])
    W.P1.nonmajor_hits = lambda pred, tgt, top: (int((pred == tgt).sum()), int(tgt.numel()))
    run.run_judge()
    return json.loads((tmp_path / "judge.jsonl").read_text().strip().splitlines()[-1])


def test_show_off_writes_nothing_and_on_writes_the_file_without_moving_a_reading(monkeypatch, tmp_path, capsys):
    run = fake_trainer(monkeypatch)
    run.show = 0
    (tmp_path / "off").mkdir()
    off = judged(run, tmp_path / "off")
    assert "show" not in off and not (tmp_path / "off" / "examples").exists()
    assert "--show" not in capsys.readouterr().out
    run.show = 2
    (tmp_path / "on").mkdir()
    on = judged(run, tmp_path / "on")
    path = Path(on["show"]["path"])
    text = path.read_text(encoding="utf-8")
    assert on["show"]["pages"] == 2 and path.parent == tmp_path / "on" / "examples"
    assert f"the flag --show wrote 2 page(s) as text: {path}" in capsys.readouterr().out
    assert "1 OF 2: python" in text and "2 OF 2: c" in text and run.modes[-1] == "train"
    first = text.split("PAGE ")[1]
    assert line(first, "after level 32") == rep(23) and line(first, "WHAT THE BODY WROTE") == rep(21)
    still = lambda row: {k: v for k, v in row.items() if k not in ("show", "seconds", "at")}
    assert still(on) == still(off)


def test_show_the_argument_parses_and_a_negative_is_refused(monkeypatch, tmp_path):
    seen = []

    class Stub:
        def __init__(self, a):
            seen.append(a)

        def go(self):
            return 0

    monkeypatch.setattr(W, "Run", Stub)
    assert W.main(["--out", str(tmp_path), "--no-mlflow", "--show", "3"]) == 0 and seen[-1].show == 3
    W.main(["--out", str(tmp_path), "--no-mlflow"])
    assert seen[-1].show == 0
    with pytest.raises(SystemExit):
        W.main(["--out", str(tmp_path), "--show", "-1"])
    with pytest.raises(SystemExit):
        W.main(["--out", str(tmp_path), "--show", "two"])
