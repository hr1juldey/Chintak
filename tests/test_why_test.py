"""The why test (the flag `--why`): does the body's writing change with the instruction?

The same broken function is written four times: told to fix it, told to empty it, shown with no instruction,
and as a plain fill. The rule (deaf, faint, hears) is written before any number; these tests pin it.
Central processor only, no card."""
from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from test_show_sample import fake_trainer, judged

from scripts.writer_exp import data as D
from scripts.writer_exp import feed_lessons as FL
from scripts.writer_exp import feed_types as FT
from scripts.writer_exp import why_test as WT
from scripts.writer_exp import writer_train as W

MARK = D.Markers(prefix=1001, suffix=1002, middle=1003, pad=1004)


class ByteTok:
    """One id per byte plus one; decode is its inverse (as in test_feed_lessons)."""

    def encode(self, text):
        return [b + 1 for b in text.encode("utf-8")]

    def decode(self, ids, **_):
        return bytes((int(i) - 1) % 256 for i in ids).decode("utf-8", "replace")


TOK = ByteTok()
MAKER = FL.LessonMaker(TOK, MARK)
LANGS = ["python", "c", "rust"]
CODE = {
    "python": 'def summarize(scores, limit):\n    total = 0\n    count = 0\n    for score in scores:\n'
              '        if score < limit:\n            total = total + score\n            count = count + 1\n'
              '    average = total / count\n    print("average", average)\n    return count, average\n',
    "c": "int add(int a, int b) {\n    int s = a + b;\n    return s;\n}\n",
    "rust": "pub fn add(a: i32, b: i32) -> i32 {\n    let s = a + b;\n    s\n}\n",
}


def pages_of(*texts):
    return [np.asarray(TOK.encode(t), dtype=np.int64) for t in texts]


def dec(ids):
    return TOK.decode([int(x) for x in ids])


def one_a_language():
    return WT.cases(MAKER, pages_of(CODE["python"], CODE["c"], CODE["rust"]), LANGS, 1, random.Random(3))


# ---- the cases: one broken function, four orders -----------------------------------------------------------------
def test_the_same_broken_function_under_four_orders():
    found, skipped = one_a_language()
    assert [c["lang"] for c in found] == LANGS and skipped == []
    py = found[0]
    a, b = py["span"]
    assert b > a and py["truth"].tolist() == pages_of(CODE["python"])[0][a:b].tolist()
    assert py["truth_text"] in CODE["python"] and py["broken_text"] != py["truth_text"]      # the hole is a line that was broken
    assert py["head"] == "def summarize(scores, limit):" and py["broken_func"] in py["preamble"]["fix"]
    fix, stub, before, fill = (dec(py["ctx"][k]) for k in WT.VARIANTS)
    assert fix.startswith(py["preamble"]["fix"]) and py["preamble"]["fix"].endswith("INSTRUCTION: " + FT.VAGUE + "\n")
    assert stub.startswith("BEFORE:\n" + py["broken_func"] + "\nINSTRUCTION: " + WT.STUB["python"] + "\n")
    assert before.startswith("BEFORE:\n" + py["broken_func"] + "\n") and "INSTRUCTION" not in before
    assert "BEFORE" not in fill[:12] and "INSTRUCTION" not in fill[:12] and py["ctx"]["fill"][0] == MARK.prefix
    code_around = lambda ids: np.asarray(ids)[int(np.flatnonzero(np.asarray(ids) == MARK.prefix)[0]):]
    assert all(np.array_equal(code_around(py["ctx"][k]), np.asarray(py["ctx"]["fill"])) for k in WT.VARIANTS)


def test_the_order_line_has_the_shape_the_trainer_teaches():
    assert WT.instruction_line(FT.VAGUE) == FL._instruction_lines(FT.VAGUE, "") and WT.instruction_line("x") == "INSTRUCTION: x\n"
    assert WT.STUB_WORD["python"] == "pass" and WT.STUB_WORD["c"] == "return 0" and WT.STUB_WORD["rust"] == "todo"
    assert set(WT.STUB) == set(LANGS)


def test_nothing_asked_nothing_found_and_a_page_without_a_function_is_said():
    assert WT.cases(MAKER, pages_of(CODE["python"]), ["python"], 0, random.Random(1)) == ([], [])
    assert WT.cases(MAKER, pages_of("x = 1\n"), ["python"], 0, random.Random(1)) == ([], [])   # nothing asked: nothing is even skipped
    found, skipped = WT.cases(MAKER, pages_of("x = 1\n"), ["python"], 2, random.Random(1))
    assert found == [] and len(skipped) == 1 and "no function" in skipped[0]
    found, _ = WT.cases(MAKER, pages_of(CODE["python"], "x = 1\n"), ["python", "python"], 5, random.Random(1))
    assert len(found) == 1                                                   # one function on the page: one case, none invented


# ---- the numbers and the rule -------------------------------------------------------------------------------
def canned(fix, stub, fill=None, before=None, truth=(5, 6, 7, 8)):
    truth = np.asarray(truth)
    wrote = {"fix": np.asarray(fix), "stub": np.asarray(stub), "before_only": np.asarray(before or fix),
             "fill": np.asarray(fill or fix)}
    outline = {k: v[:2] for k, v in wrote.items()}
    return WT.measure("python", truth, wrote, outline, lambda ids: " ".join(map(str, ids)))


def test_the_numbers_are_right_changed_and_the_outline():
    m = canned([5, 6, 0, 0], [0, 0, 0, 0], fill=[9, 9, 9, 9])
    assert m["right"] == {"fix": 50.0, "stub": 0.0, "before_only": 50.0, "fill": 0.0}
    assert m["changed"] == {"fix": 0.0, "stub": 50.0, "before_only": 0.0, "fill": 100.0}
    assert m["outline_changed"] == {"fix": 0.0, "stub": 100.0, "before_only": 0.0, "fill": 100.0}
    assert m["stub_written"] is False and m["verdict"] == "hears"


def test_the_verdict_is_the_rule_written_before_the_numbers():
    assert canned([5, 6, 7, 8], [5, 6, 7, 8])["verdict"] == "deaf"            # the order to empty changed nothing
    t = list(range(50))
    one = [99 if i == 0 else i for i in t]                                   # one token of fifty moved: 2 percent
    ten = [99 if i < 10 else i for i in t]                                   # ten of fifty: 20 percent
    assert WT.measure("c", np.asarray(t), {"fix": np.asarray(t), "stub": np.asarray(one), "before_only": np.asarray(t), "fill": np.asarray(t)},
                      {k: np.zeros(2) for k in WT.VARIANTS}, lambda ids: "x")["verdict"] == "deaf"
    m = WT.measure("c", np.asarray(t), {"fix": np.asarray(t), "stub": np.asarray(ten), "before_only": np.asarray(t), "fill": np.asarray(t)},
                   {k: np.zeros(2) for k in WT.VARIANTS}, lambda ids: "x")
    assert m["changed"]["stub"] == 20.0 and m["right"]["stub"] == 80.0 and m["verdict"] == "hears"
    away = [99 if i < 3 else i for i in list(range(20))]                      # 15 percent moved: between
    near = WT.measure("c", np.asarray(range(20)), {"fix": np.asarray(range(20)), "stub": np.asarray(away),
                                                   "before_only": np.asarray(range(20)), "fill": np.asarray(range(20))},
                      {k: np.zeros(2) for k in WT.VARIANTS}, lambda ids: "x")
    assert near["changed"]["stub"] == 15.0 and near["verdict"] == "faint"
    truth = list(range(20))
    half_wrong = [99 if i < 10 else i for i in truth]
    mended = list(range(5)) + half_wrong[5:]                                  # a quarter moved, all toward the truth
    toward = WT.measure("c", np.asarray(truth), {"fix": np.asarray(half_wrong), "stub": np.asarray(mended),
                                                 "before_only": np.asarray(half_wrong), "fill": np.asarray(half_wrong)},
                        {k: np.zeros(2) for k in WT.VARIANTS}, lambda ids: "x")
    assert toward["changed"]["stub"] == 25.0 and toward["right"]["stub"] > toward["right"]["fix"] and toward["verdict"] == "faint"


def helper_of(rule_writing):
    return WT.measure("c", np.asarray(rule_writing["truth"]), rule_writing["wrote"], {k: np.zeros(2) for k in WT.VARIANTS}, lambda ids: "x")


def test_the_edges_of_the_rule_belong_to_hears_and_five_points_short_does_not():
    t = list(range(50))
    fix = [99 if i >= 45 else i for i in t]                                     # five wrong of fifty: right 90
    stub = [88 if i < 8 else (99 if i >= 48 else i) for i in t]                # eight new wrong, the last two left as they were ...
    stub[45], stub[46], stub[47] = 45, 46, 47                                   # ... three mended: right 80, eleven moved
    m = helper_of({"truth": t, "wrote": {"fix": fix, "stub": stub, "before_only": fix, "fill": fix}})
    assert m["changed"]["stub"] == 22.0 and m["right"]["stub"] == 80.0 and m["verdict"] == "hears"     # exactly ten points away
    s = list(range(20))
    fix20 = [99] * 10 + list(range(10, 20))                                     # right 50
    stub20 = [88] * 10 + [77] + list(range(11, 20))                             # eleven moved, right 45: five points away
    m = helper_of({"truth": s, "wrote": {"fix": fix20, "stub": stub20, "before_only": fix20, "fill": fix20}})
    assert m["changed"]["stub"] == 55.0 and m["right"]["stub"] == 45.0 and m["verdict"] == "faint"


def test_as_many_functions_as_asked_for_and_no_more():
    two = CODE["python"] + "def scale(values, factor):\n    out = []\n    for v in values:\n        out.append(v * factor)\n    return out\n"
    found, _ = WT.cases(MAKER, pages_of(two), ["python"], 1, random.Random(5))
    assert len(found) == 1
    found, _ = WT.cases(MAKER, pages_of(two), ["python"], 5, random.Random(5))
    assert len(found) == 2 and len({c["head"] for c in found}) == 2


def test_the_padding_at_the_end_of_a_page_is_cut_when_the_pad_is_named():
    plain = pages_of(CODE["python"])[0].tolist()
    padded = np.asarray(plain + [MARK.pad] * 6)
    found, _ = WT.cases(MAKER, [padded], ["python"], 1, random.Random(5), MARK.pad)
    assert len(found) == 1 and found[0]["page"].tolist() == plain
    found, _ = WT.cases(MAKER, [padded], ["python"], 1, random.Random(5))          # no pad named: the page is left as it came
    assert len(found) == 1 and found[0]["page"].tolist() == plain + [MARK.pad] * 6


def test_the_stub_is_seen_in_the_text():
    wrote = {"fix": np.array([5, 5]), "stub": np.array([0, 0]), "before_only": np.array([5, 5]), "fill": np.array([5, 5])}
    m = WT.measure("python", np.array([5, 6]), wrote, {k: np.zeros(2) for k in WT.VARIANTS}, lambda ids: "pass" if ids[0] == 0 else "x")
    assert m["stub_written"] is True and m["verdict"] == "hears"               # changed 100, right fell from 50 to 0


# ---- the summary, the file ------------------------------------------------------------------------------------
def hears_and_faint():
    truth = list(range(20))
    half_wrong = [99 if i < 10 else i for i in truth]
    mended = list(range(5)) + half_wrong[5:]
    faint = WT.measure("c", np.asarray(truth), {"fix": np.asarray(half_wrong), "stub": np.asarray(mended),
                                                "before_only": np.asarray(half_wrong), "fill": np.asarray(half_wrong)},
                       {k: np.zeros(2) for k in WT.VARIANTS}, lambda ids: "x")
    assert faint["verdict"] == "faint"
    return canned([5, 6, 0, 0], [0, 0, 0, 0], fill=[9, 9, 9, 9]), faint


def test_the_summary_counts_and_means_and_says_when_nothing_was_found():
    s = WT.summary(list(hears_and_faint()))
    assert s["functions"] == 2 and (s["hears"], s["faint"], s["deaf"]) == (1, 1, 0)
    assert s["mean_right"]["fix"] == 50.0 and s["mean_changed"]["stub"] == 37.5 and s["stub_written"] == 0
    assert s["before_helps"] == 25.0                                          # fix against plain fill, a function an equal weight
    assert s["mean_outline_changed"] == {"fix": 0.0, "stub": 50.0, "before_only": 0.0, "fill": 50.0}   # the level 28 codes, not the tokens
    none = WT.summary([])
    assert none["functions"] == 0 and none["mean_right"] == {k: 0.0 for k in WT.VARIANTS} and none["hears"] == 0
    assert none["before_helps"] == 0.0 and none["mean_outline_changed"] == {k: 0.0 for k in WT.VARIANTS}


def test_the_file_says_what_was_told_and_what_was_written(tmp_path):
    m = canned([5, 6, 0, 0], [0, 0, 0, 0], fill=[9, 9, 9, 9])
    m["stub_written"] = True                                                   # the stub stands in the text (seen by the test below)
    m.update(lang="python", head="def summarize(scores, limit):", broken_text="    total = total - score",
             truth_text="    total = total + score",
             preamble={"fix": "INSTRUCTION: fix it\n", "stub": "INSTRUCTION: empty it\n", "before_only": "", "fill": ""},
             wrote_text={"fix": "    total = total + score", "stub": "    pass", "before_only": "x", "fill": "y"})
    text = WT.file_text(10000, "2026-12-09 16:30:00", [m], ["c: no function"])
    first, rest = text.split("\n", 1)
    assert "step 10000" in first and "2026-12-09 16:30:00" in first and "1 function" in first
    assert "python" in rest and "def summarize(scores, limit):" in rest and "VERDICT: hears" in rest
    for label in ("THE BROKEN LINE", "THE TRUE LINE", "TOLD TO FIX", "TOLD TO EMPTY", "NO INSTRUCTION", "PLAIN FILL"):
        assert label in rest
    assert "total = total - score" in rest and "total = total + score" in rest and "    pass" in rest
    assert "INSTRUCTION: empty it" in rest and "stub written in the text: yes" in rest
    assert "hears 1, faint 0, deaf 0" in rest and "SKIPPED: c: no function" in rest and text.endswith("\n")
    again = WT.file_text(10000, "another clock", [m], [])                    # the clock is in the first line only
    assert again.split("\n", 1)[0] != first and again.split("\nSKIPPED:")[0].split("\n", 1)[1] == rest.split("\nSKIPPED:")[0]
    one = WT.write(tmp_path, 10000, text)
    assert one.parent == tmp_path / "examples" and one.name.startswith("why_step_10000_") and one.read_text(encoding="utf-8") == text
    two = WT.write(tmp_path, 10000, text)
    assert two != one and two.read_text(encoding="utf-8") == text              # a second file, never a rewrite


# ---- the trainer: one page written as the free writing writes it, the flag off and on --------------------------------
def one_page_writer(monkeypatch):
    run = fake_trainer(monkeypatch)
    monkeypatch.setattr(W.TG, "teacher_codes", lambda model, frame: (torch.zeros(1, 768, dtype=torch.long), None))
    monkeypatch.setattr(W.TG, "split_codes", lambda bank, levels: [torch.full((1, 16), lv) for lv in range(1, 49)])
    return run


def test_write_one_is_the_free_writing_of_one_page(monkeypatch):
    run = one_page_writer(monkeypatch)
    grad_seen, real_logits = [], W.P1.code_logits

    def watching(*args):                                                      # is the walk under no gradient, as the free writing is?
        grad_seen.append(torch.is_grad_enabled())
        return real_logits(*args)

    monkeypatch.setattr(W.P1, "code_logits", watching)
    tokens, outline = run.write_one(run.judge_pages[0], run.judge_contexts()[0], run.judge_span)
    # the fake: codes 1 to 27 from the teacher, 28 to 40 the body's own (k + 7); 378 + 533 = 911; 911 mod 50 + 10 = 21
    assert tokens.tolist() == [21] * 8 and outline.tolist() == [35] * 16
    assert grad_seen == [False] * 13 and torch.is_grad_enabled()               # thirteen forwards, none keeping a gradient
    again = run.write_one(run.judge_pages[0], run.judge_contexts()[0], (run.judge_span.a, run.judge_span.b))
    assert again[0].tolist() == [21] * 8 and again[1].tolist() == [35] * 16   # a hole given as (a, b) is the same hole


def test_the_flag_reaches_the_run_and_a_missing_flag_means_off():
    import inspect
    assert 'self.why = int(getattr(a, "why", 0))' in inspect.getsource(W.Run.__init__)   # the argument is read into the run


def test_the_flag_why_runs_the_whole_test_on_fakes(monkeypatch, tmp_path):
    run = one_page_writer(monkeypatch)
    run.out, run.step, run.why, run.maker, run.tok = tmp_path, 8000, 1, MAKER, TOK
    run.judge_pages, run.judge_langs = pages_of(CODE["python"], CODE["c"], CODE["rust"]), list(LANGS)
    calls = []
    sig = np.asarray(TOK.encode("leave only"), dtype=np.int32)              # words of the order to empty: in its context alone

    def write(page, ctx, span):
        ctx = np.asarray(ctx)
        is_stub = any(np.array_equal(ctx[i:i + len(sig)], sig) for i in range(len(ctx) - len(sig) + 1))
        calls.append(is_stub)
        a, b = span
        n = b - a
        if is_stub:
            return np.full(n, 9), np.ones(4, dtype=int)
        return np.asarray(page)[a:b].copy(), np.zeros(4, dtype=int)   # every other order: the true line

    run.write_one = write
    res = run.why_test()
    assert res["functions"] == 3 and res["hears"] == 3 and res["faint"] == 0 and res["deaf"] == 0
    assert calls == [False, True, False, False] * 3 and res["skipped"] == [] and res["mean_right"]["fix"] == 100.0
    assert res["mean_changed"]["stub"] == 100.0 and res["stub_written"] == 0
    text = Path(res["path"]).read_text(encoding="utf-8")
    assert res["path"].startswith(str(tmp_path / "examples" / "why_step_8000_")) and "3 function" in text and run.modes[-1] == "train"


def test_off_adds_nothing_and_on_adds_the_why_block_without_moving_a_reading(monkeypatch, tmp_path, capsys):
    run = fake_trainer(monkeypatch)
    run.show, run.why = 0, 0
    (tmp_path / "off").mkdir()
    off = judged(run, tmp_path / "off")
    assert "why" not in off and not (tmp_path / "off" / "examples").exists() and "--why" not in capsys.readouterr().out
    run.why, run.maker = 1, MAKER
    (tmp_path / "on").mkdir()
    on = judged(run, tmp_path / "on")
    assert on["why"]["functions"] == 0 and on["why"]["skipped"] == ["python: no function", "c: no function", "rust: no function"]
    assert f"the flag --why tested 0 function(s): hears 0, faint 0, deaf 0; {on['why']['path']}" in capsys.readouterr().out
    still = lambda row: {k: v for k, v in row.items() if k not in ("why", "seconds", "at")}
    assert still(on) == still(off)


def test_the_argument_parses_and_a_negative_is_refused(monkeypatch, tmp_path):
    seen = []

    class Stub:
        def __init__(self, a):
            seen.append(a)

        def go(self):
            return 0

    monkeypatch.setattr(W, "Run", Stub)
    assert W.main(["--out", str(tmp_path), "--no-mlflow", "--why", "3"]) == 0 and seen[-1].why == 3
    W.main(["--out", str(tmp_path), "--no-mlflow"])
    assert seen[-1].why == 0
    with pytest.raises(SystemExit):
        W.main(["--out", str(tmp_path), "--why", "-1"])
    with pytest.raises(SystemExit):
        W.main(["--out", str(tmp_path), "--why", "two"])


def test_every_write_is_one_line_of_one_flat_list_in_order():
    found, _ = one_a_language()
    outs = WT.write_all(lambda page, ctx, span: (np.array([1]), np.array([2])), found)
    assert [name for _c, name, *_ in outs] == list(WT.VARIANTS) * 3 and len(outs[0]) == 4 and outs[0][0] is found[0]
    r = WT.finish(found[0], outs[:4], lambda ids: "text " + " ".join(map(str, ids)))
    assert r["wrote_text"] == {k: "text 1" for k in WT.VARIANTS} and r["lang"] == "python" and r["head"] == found[0]["head"]
