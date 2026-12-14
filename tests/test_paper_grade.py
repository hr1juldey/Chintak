"""The model's grade of a spelled hole (15 December 2026, written BEFORE the module).

The owner: "Okay do it. Do it like that", on this shape: a separate caller beside the run (the trainer never talks
to the network), reading what the exam writes to disk, one bare question a hole to GLM-5.3-Flash, never an agent,
at the exam's cadence, silent in the 12 to 18 curfew and catching up after, a spend cap, the key never printed.
"""
import json
from datetime import datetime, timezone, timedelta

import pytest
import torch

from scripts.writer_exp import paper_grade as PG

IST = timezone(timedelta(hours=5, minutes=30))


# ---------- the answer ----------

def test_a_grade_is_read_from_json_alone_and_from_json_inside_prose():
    assert PG.parse_grade('{"valid_code": 1, "fits": 0, "score": 4, "why": "parses, wrong names"}') == {
        "valid_code": 1, "fits": 0, "score": 4, "why": "parses, wrong names"}
    fenced = 'Here it is:\n```json\n{"valid_code": 0, "fits": 0, "score": 1, "why": "noise"}\n```\nDone.'
    assert PG.parse_grade(fenced)["score"] == 1 and PG.parse_grade(fenced)["why"] == "noise"


def test_a_grade_out_of_range_or_unparsable_is_refused_never_guessed():
    assert PG.parse_grade("I cannot see the hole.") is None
    assert PG.parse_grade('{"valid_code": 1, "fits": 0, "score": 11, "why": "too kind"}') is None
    assert PG.parse_grade('{"valid_code": 1, "fits": 0, "score": "seven"}') is None
    g = PG.parse_grade('{"valid_code": true, "fits": false, "score": 6.0, "why": "ok"}')
    assert (g["valid_code"], g["fits"], g["score"]) == (1, 0, 6)


# ---------- the curfew and the money ----------

def test_the_curfew_is_noon_to_six_on_ordinary_days_only():
    tue = datetime(2026, 12, 15, 13, 0, tzinfo=IST)
    assert PG.in_curfew(tue) and PG.in_curfew(datetime(2026, 12, 15, 12, 0, tzinfo=IST))
    assert not PG.in_curfew(datetime(2026, 12, 15, 11, 59, tzinfo=IST))
    assert not PG.in_curfew(datetime(2026, 12, 15, 18, 0, tzinfo=IST))
    assert not PG.in_curfew(datetime(2026, 12, 19, 13, 0, tzinfo=IST)), "Saturday: no curfew (the owner, 13 Dec)"
    assert not PG.in_curfew(datetime(2026, 12, 20, 13, 0, tzinfo=IST)), "Sunday"


def test_the_cost_is_list_price_and_the_measured_exam_is_about_a_cent_and_a_half():
    assert PG.cost(78_899, 3_840) == pytest.approx(0.0138, abs=0.0002)
    assert PG.cost(0, 0) == 0.0


# ---------- the key ----------

def test_the_key_comes_from_the_environment_then_from_the_env_file_and_is_never_in_an_error(tmp_path, monkeypatch):
    monkeypatch.delenv("GLM_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    with pytest.raises(PG.NoKey) as e:
        PG.load_key(env_file)
    assert "GLM_API_KEY" in str(e.value)
    env_file.write_text('OTHER=1\nexport GLM_API_KEY="sk-secret-123"\n')
    assert PG.load_key(env_file) == "sk-secret-123"
    monkeypatch.setenv("GLM_API_KEY", "sk-from-environment")
    assert PG.load_key(env_file) == "sk-from-environment"


# ---------- one exam ----------

class _Tok:
    def batch_decode(self, rows, **_):
        return [" ".join(str(int(i)) for i in r) for r in rows]


def _exam_file(run, step: int, spelled: list[list[int]], truth: list[list[int]]) -> None:
    (run / "exams").mkdir(parents=True, exist_ok=True)
    page = [[5] * 384 + list(t) + [6] * 384 for t in truth]            # the page: the hole in the middle of its page
    torch.save({"spelled": torch.tensor(spelled, dtype=torch.int32), "truth": torch.tensor(truth, dtype=torch.int32),
                "page": torch.tensor(page, dtype=torch.int32), "a": 384},
               run / "exams" / f"step_{step:09d}.pt")


def test_one_exam_is_graded_a_hole_at_a_time_and_ledgered_so_it_is_never_graded_twice(tmp_path):
    run = tmp_path / "run"
    _exam_file(run, 50, [[1, 1], [2, 2], [3, 3]], [[9, 9], [8, 8], [7, 7]])
    asked = []

    def client(system, user):
        asked.append(user)
        i = len(asked)
        content = ('{"valid_code": 1, "fits": 1, "score": 8, "why": "fine"}' if i == 1
                   else '{"valid_code": 0, "fits": 0, "score": 1, "why": "noise"}' if i == 2 else "no json here")
        return content, {"prompt_tokens": 1600, "completion_tokens": 80}

    s = PG.grade_exam(run, 50, client, _Tok(), price=(0.15e-6, 0.50e-6))
    assert (s["holes"], s["valid_code"], s["fits"], s["unparsable"]) == (3, 1, 1, 1)
    assert s["score_mean"] == pytest.approx(4.5), "an unreadable answer is not a zero: the mean is over the holes that were read"
    assert s["dollars"] == pytest.approx(PG.cost(4800, 240)) and s["step"] == 50
    assert "<<<HOLE>>>" in asked[0] and "1 1" in asked[0] and "9 9" in asked[0] and "5 5" in asked[0], "the page, the spelling, the truth"
    assert PG.graded_steps(run) == {50}
    again = PG.grade_exam(run, 50, client, _Tok())          # a step already in the ledger is not asked again
    assert again is None and len(asked) == 3


def test_the_calibration_grades_the_truth_as_if_spelled_and_names_it(tmp_path):
    run = tmp_path / "run"
    _exam_file(run, 0, [[1, 1]], [[9, 9]])

    def client(system, user):
        assert "9 9" in user and "1 1" not in user, "the truth is graded, not the spelling"
        return '{"valid_code": 1, "fits": 1, "score": 10, "why": "it is the truth"}', {"prompt_tokens": 10, "completion_tokens": 5}

    s = PG.grade_exam(run, 0, client, _Tok(), calibrate=True)
    assert s["calibration"] is True and s["score_mean"] == 10 and PG.graded_steps(run, calibrate=True) == {0}
    assert PG.graded_steps(run) == set(), "the calibration is its own ledger"


def test_the_spend_cap_stops_the_calls_and_says_so(tmp_path):
    run = tmp_path / "run"
    _exam_file(run, 50, [[1, 1], [2, 2], [3, 3]], [[9, 9], [8, 8], [7, 7]])
    calls = []

    def client(system, user):
        calls.append(user)
        return '{"valid_code": 1, "fits": 1, "score": 8, "why": "fine"}', {"prompt_tokens": 2_000_000, "completion_tokens": 100}

    s = PG.grade_exam(run, 50, client, _Tok(), max_dollars=0.20)   # one hole costs 0.30 dollars: the cap trips after it
    assert len(calls) == 1 and s["holes"] == 1 and s["capped"] is True and len(PG.graded_steps(run)) == 0


def test_an_exam_file_without_its_shapes_is_refused(tmp_path):
    run = tmp_path / "run"
    (run / "exams").mkdir(parents=True)
    torch.save({"spelled": torch.zeros(2, 3, dtype=torch.int32), "truth": torch.zeros(2, 4, dtype=torch.int32)},
               run / "exams" / "step_000000050.pt")
    with pytest.raises(ValueError, match="same shape"):
        PG.grade_exam(run, 50, lambda s, u: ("{}", {}), _Tok())


def test_grades_are_written_and_read_back(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    PG.write_grades(run, [{"step": 50, "hole": 0, "valid_code": 1, "fits": 0, "score": 4, "why": "x",
                           "tokens_in": 1600, "tokens_out": 80, "dollars": 0.0003, "calibration": False}])
    g = PG.read_grades(run)
    assert len(g) == 1 and g[0]["step"] == 50 and json.loads((run / "grades.jsonl").read_text().splitlines()[0])["score"] == 4
