"""The error anatomy tool (6 December 2026). Pure parts first; then the load and collect paths on the tiny arm, both
the control and the arm with the body's token tables. Every test must be able to fail: a kind() that calls a number
a name fails the first and second; a collect() that reports no errors fails the fifth."""
import json

import numpy as np
import torch

from scripts import codec_v2_error_anatomy as AN
from scripts import codec_v2_train as T
from tests.test_codec_v2_body_tables import fake_body

TEXT = {0: " ", 1: "a", 2: "(", 3: "7"}


def test_kinds():
    assert AN.klass(" ") == "whitespace only"
    assert AN.klass("    return") == "indent + name or keyword"
    assert AN.klass("42") == "number"
    assert AN.klass('"x') == "string"
    assert AN.klass("# c") == "comment"
    assert AN.klass("(") == "punctuation or bracket"
    assert AN.klass("self") == "name or keyword"
    assert AN.klass("\t    x") == "indent + name or keyword"


def test_summary_counts():
    pages = np.array([[0, 1, 2, 3], [1, 1, 0, 0], [2, 2, 2, 2]])
    errors = [{"page": 0, "pos": 1, "target": 1, "pred": 0}, {"page": 2, "pos": 0, "target": 2, "pred": 1}, {"page": 2, "pos": 2, "target": 2, "pred": 3}]
    s = AN.summarize(errors, pages, TEXT.get)
    assert s["wrong_tokens"] == 3 and abs(s["tokens_right"] - 75.0) < 1e-9
    assert abs(s["whole_windows_right"] - 100.0 / 3) < 1e-3        # rounded to three decimals
    assert s["wrong_a_page"]["mean"] == 1.0 and s["wrong_a_page"]["pages"]["0"] == 1 and s["wrong_a_page"]["pages"]["2"] == 1
    assert abs(s["names"]["share_of_errors"] - 100.0 / 3) < 1e-2 and s["names"]["wrong_per_1000"] == 333.33     # one wrong of three names
    json.dumps(s)                                                                                        # everything in it can be saved
    assert s["by_kind"]["number"]["wrong_per_1000"] == 0.0 and abs(s["by_kind"]["number"]["share_of_tokens"] - 100.0 / 12) < 1e-2
    assert [w["text"] for w in s["worst_tokens"]] == ["(", "a"]


def test_counterfactual_windows():
    pages = np.array([[1, 1], [2, 2], [1, 2]])
    errors = [{"page": 0, "pos": 0, "target": 1, "pred": 0}, {"page": 2, "pos": 1, "target": 2, "pred": 0}]
    s = AN.summarize(errors, pages, TEXT.get)
    assert abs(s["whole_windows_right"] - 100.0 / 3) < 1e-3
    assert all(v == 100.0 for v in s["whole_windows_right_if_the_K_worst_types_were_always_right"].values())     # both kinds fixed: every window right


def _tiny_checkpoint(tmp_path, arm):
    """A tiny checkpoint and the config.json that describes it, the way a run folder holds both."""
    body = tmp_path / "body.safetensors"
    if arm:
        fake_body(body)
    m = T.build(dict(T.TINY), 0, body_tables=str(body) if arm else None)
    path = tmp_path / ("arm.pt" if arm else "control.pt")
    torch.save({"model": m.state_dict(), "step": 1, "update": 1}, path)
    cfg = tmp_path / ("config_arm.json" if arm else "config.json")
    cfg.write_text(json.dumps({"model": dict(T.TINY, body_tables=True) if arm else dict(T.TINY)}))
    return path, cfg


def test_collect_reports_every_wrong_position(tmp_path):
    path, cfg = _tiny_checkpoint(tmp_path, arm=False)
    loaded, ck = AN.load_model(path, cfg)
    assert ck["step"] == 1
    torch.manual_seed(0)
    pages = torch.randint(0, 257, (3, T.TINY["ctx"])).numpy()
    errs_page, rows = AN.collect(loaded, pages)
    assert len(rows) == int(errs_page.sum()) and len(rows) > 0 and errs_page.shape == (3,)
    assert all(0 <= r["page"] < 3 and 0 <= r["pos"] < T.TINY["ctx"] for r in rows)
    assert errs_page[0] == sum(r["page"] == 0 for r in rows)
    s = AN.summarize(rows, pages, str)
    assert abs(s["tokens_right"] - 100.0 * (1 - len(rows) / pages.size)) < 1e-3
    json.dumps(s)
    assert torch.is_grad_enabled()                              # collect() gave the caller's setting back


def test_the_arm_with_the_body_tables_loads_through_the_config(tmp_path):
    path, cfg = _tiny_checkpoint(tmp_path, arm=True)
    loaded, _ = AN.load_model(path, cfg, body_source=str(tmp_path / "body.safetensors"))   # rows loaded again, key from the file
    assert loaded.encoder.wte.W.shape == (64, T.TINY["E"])
    errs_page, rows = AN.collect(loaded, torch.randint(0, 257, (2, T.TINY["ctx"])).numpy())
    assert errs_page.shape == (2,) and len(rows) == int(errs_page.sum())


def test_pages_right_with_only_names_wrong():
    pages = np.array([[1, 2, 3, 0], [1, 1, 2, 0], [3, 3, 3, 3]])          # 1 is a name, 2 and 3 are not
    errors = [{"page": 0, "pos": 1, "target": 1, "pred": 0},              # a wrong name: forgiven
              {"page": 2, "pos": 0, "target": 3, "pred": 1}]              # a wrong number: not forgiven
    s = AN.summarize(errors, pages, TEXT.get)
    assert abs(s["whole_windows_right"] - 100.0 / 3) < 1e-3              # only page 1 is right to the letter
    assert abs(s["names"]["windows_right_with_names_forgiven"] - 200.0 / 3) < 1e-3   # pages 0 and 1
    assert abs(s["names"]["non_name_errors_a_page"]["mean"] - 1.0 / 3) < 1e-2          # printed to two decimals
    assert s["names"]["pages_by_non_name_errors"]["0"] == 2 and s["names"]["pages_by_non_name_errors"]["1"] == 1
    json.dumps(s)


def test_a_stored_error_file_is_summarised_without_a_model(tmp_path):
    ev = tmp_path / "eval.npz"
    small = np.array([[1, 2, 3, 0], [1, 1, 2, 0]])
    np.savez(ev, python=small, c=small, rust=small)
    f = tmp_path / "errors.jsonl"
    f.write_text(json.dumps({"lang": "python", "page": 0, "pos": 1, "target": 1, "pred": 0}) + "\n"
                 + json.dumps({"lang": "python", "page": 1, "pos": 0, "target": 3, "pred": 1}) + "\n")   # a wrong number on page 1
    out = tmp_path / "out"
    assert AN.from_errors(f, ev, out, pages=2, text=TEXT.get) == 0
    s = json.loads((out / "anatomy.json").read_text())
    assert s["python"]["pages"] == 2 and s["python"]["names"]["windows_right_with_names_forgiven"] == 50.0   # only page 0
    assert AN.from_errors(f, ev, out, pages=2, text=TEXT.get, first=1) == 0               # the first page only, as a later --limit run saw it
    s = json.loads((out / "anatomy.json").read_text())
    assert s["python"]["pages"] == 1 and s["python"]["names"]["windows_right_with_names_forgiven"] == 100.0 and s["first_page_excluded"] == 1
    assert "c" not in s                                                                   # a language with no errors listed is not invented


def test_a_page_is_printed_as_it_came_out_with_what_went_in():
    dec = lambda ids: "".join(TEXT.get(int(i), "?") for i in ids)                        # 0 " ", 1 "a", 2 "(", 3 "7"
    assert AN.render(dec, [1, 1, 2, 3], {1: (0, 1), 3: (1, 3)}) == "a{  | a}({a | 7}"
    assert AN.render(dec, [1, 2], {}) == "a("                                              # an exact page prints unchanged
    assert AN.visible("\n\t") == "\\n\\t"                                                  # a line break inside a token stays on one line
