"""The morning report says what the files say: every line is checked against a toy summary built here."""
from __future__ import annotations

import ast
from pathlib import Path

from scripts.writer_exp import predictor_report as PR
from scripts.writer_exp import predictor_train as PT

SPREAD = {"n": 4, "mean": 0.5123, "min": 0.4, "max": 0.6, "low": 0.45, "high": 0.57}
L32 = {"n": 48, "mean": 61.2, "min": 40.0, "max": 80.0, "low": 55.0, "high": 66.0}


def toy(rung="1", free=True, l32=L32, held=True) -> dict:
    s = {"rung": rung, "spec": {"width": 256, "layers": 4, "heads": 4, "ffn": "swiglu", "steps": 2000}, "parameters": 3_545_648,
         "steps_run": 2000, "pace_s_per_step": 0.44, "writer": PT.WRITER,
         "rung0": {"gain": -0.232, "expected": {"gain": -0.229, "unseen_cost": 0.1434, "fair_gain": -0.1289}},
         "exam48": {"row": {"floor32": 1.28, "above": 6, "level_gain": [1.0] * 48, "level_pct": [60.0] * 48}, "gain": SPREAD, "l32": l32, "by_lang": {"python": {"level32_pct": 63.0, "band_ce": 5.0, "pages": 16}, "rust": {"level32_pct": 58.0, "band_ce": 5.1, "pages": 16}}},
         "free": ({"n": 48, "mean": 22.5, "low": 18.0, "high": 27.0, "teacher": {"mean": 99.0, "low": 98.0, "high": 100.0}} if free else None),
         "held240": {"gain": {"n": 240, "mean": 0.4, "low": 0.3, "high": 0.5}} if held else None,
         "train240": {"gain": 0.5} if held else None,           # the card keeps the training pages' gain as ONE mean
         "memorise_gap": 0.1 if held else None, "verdict": ["a"], "last_train_loss": 5.5}
    return s


def test_r1_the_lines_carry_the_file_s_numbers_with_the_writer_beside():
    lines = PR.report_lines(["r1"], {"r1": toy()})
    text = "\n".join(lines)
    assert "gain 0.512 (low 0.450, high 0.570, n 4) nats; the writer's is 0.774" in text
    assert "level 32 61.200 (low 55.000, high 66.000, n 48) percent of codes right; the writer's is 50.89, the floor 1.28" in text
    assert "free writing: own codes 22.500 (low 18.000, high 27.000, n 48) percent of tokens right; the writer's is 21.19; the teacher's codes read 99.000" in text
    assert "held-out gain 0.400 (low 0.300, high 0.500, n 240); the same count of training pages 0.500 (one mean, no spread kept); a held-out page costs 0.100 nats more" in text
    assert "reading: ['a']; the last training loss 5.500" in text and "python 63.000 (16 pages), rust 58.000 (16 pages)" in text
    numbered = [ln for ln in lines if not ln.startswith(" ")]            # numbered: 3 yardstick lines, then one a rung
    assert [ln.split(".")[0] for ln in numbered] == [str(i) for i in range(1, len(numbered) + 1)] and len(numbered) == 4


def test_r2_a_missing_mark_says_none_never_a_zero():
    text = "\n".join(PR.report_lines(["r1"], {"r1": toy(free=False, held=False)}))
    assert "free writing: not measured in this rung" in text
    assert "held-out gain none; the same count of training pages none; a held-out page costs none nats more" in text
    assert PR.gain_text({"mean": 0.4, "low": 0.3, "high": 0.5, "n": 240}).startswith("0.400 (low 0.300")   # a spread still reads as one
    assert PR.f(None) == "none" and PR.f(0.0) == "0.000" and PR.spread_text(None) == "none" and PR.spread_text({}) == "none"


def test_r3_the_floor_is_told_with_its_cost_and_the_gain_s_meaning():
    text = "\n".join(PR.report_lines(["r1"], {"r1": toy()}))
    assert "the floor, a frequency-only head, measured: gain -0.232; the banks alone say -0.229, of which 0.143 is the cost" in text
    assert "guessing itself sits about 0.23 under that line" in text


def test_r4_the_ladder_s_reading_keeps_the_plan_s_own_words_and_the_bounds():
    at = {"l32": {"low": 45.0, "high": 56.0}}        # the writer's 50.89 lies inside the spread
    above = {"l32": {"low": 55.4, "high": 59.2}}     # above the writer, by less than the plan's 15 points
    below = {"l32": {"low": 46.1, "high": 49.5}}     # under the writer, outside the spread
    assert PR.place(at["l32"], 50.89) == "at" and PR.place(above["l32"], 50.89) == "above" and PR.place(below["l32"], 50.89) == "below"
    assert PR.ladder_reading(at, above).startswith("(b)") and PR.ladder_reading(at, at).startswith("(c)")
    assert PR.ladder_reading(below, above) == "no reading (b) or (c) by the letter: on codes rung 1 sits below the writer, rung 2 above"
    assert PR.ladder_reading(above, above).startswith("no reading")     # what the 12 Dec runs did: never read as (c)
    lines = PR.report_lines(["r1", "r2"], {"r1": toy("1"), "r2": toy("2")})
    assert lines[-1].startswith(f"{len(lines)}. the ladder, rung 1 against rung 2")
    assert "  against the writer, by the bounds: codes above, gain below, free writing at" in lines   # the toy: 55.0 past 50.89; 0.57 under 0.774; 21.19 inside 18 to 27


def test_r5_the_report_has_no_branch_inside_a_branch_and_no_loop_inside_a_loop():
    tree = ast.parse(Path(PR.__file__).read_text())
    kinds = {ast.If: "branch", ast.For: "loop", ast.While: "loop", ast.comprehension: "loop"}

    def walk(node, inside):
        for child in ast.iter_child_nodes(node):
            kind = kinds.get(type(child))
            if kind and inside == kind:
                raise AssertionError(f"a {kind} inside a {kind} at line {getattr(child, 'lineno', '?')}")
            walk(child, kind or inside)
    walk(tree, None)


def test_r7_the_band_level_by_level_puts_the_writer_first_and_keeps_the_lines_narrow():
    w = {"level_gain": [0.0] * 27 + [0.866] + [1.5] * 20, "level_pct": [0.0] * 27 + [10.06] + [50.0] * 20}
    lines = PR.level_blocks(["r1", "r2"], {"r1": toy("1"), "r2": toy("2")}, w)
    assert lines[0].startswith("the band level by level, gain") and lines[1] == "  lvl  writer" + "    1" + "    2"
    assert lines[2] == "  28 " + "  writer +0.866" + "    1 +1.000" + "    2 +1.000"
    assert lines[2 + 13 + 2] == "  28 " + "  writer  10.1" + "    1  60.0" + "    2  60.0"   # after the gain block's 13 lines and the percent head
    assert len(lines) == 2 + 13 + 2 + 13 and max(len(ln) for ln in lines) < 70


def full(rung="1") -> dict:
    """The toy with what only finished runs keep: seconds, the floor's table, the curve."""
    t = toy(rung)
    t.update(seconds=942.0, baseline={"floor_pct": [1.0] * 48},
             curve=[{"step": 0, "gain": -2.296, "level32_pct": 2.41}, {"step": 2000, "gain": 0.5123, "level32_pct": 61.2}])
    return t


def test_r8_the_markdown_tables_carry_the_same_numbers_for_the_research_page():
    w = {"level_gain": [0.0] * 27 + [0.866] + [1.5] * 20, "level_pct": [0.0] * 27 + [10.06] + [50.0] * 20}
    text = PR.markdown_tables(["r1", "r2"], {"r1": full("1"), "r2": full("2")}, w)
    assert "| r1 | 3,545,648 | 2000 | 15.7 | 0.512 (0.450, 0.570) | 61.200 (55.000, 66.000) | 22.500 (18.000, 27.000) | 0.400 | 0.100 | 6 |" in text
    assert "| 28 | +0.866 | +1.000 | +1.000 |" in text and "| 28 | 1.0 | 10.1 | 60.0 | 60.0 |" in text
    assert "| r1 | 63.00 | 58.00 |" in text and "| r1 | 0, 2000 | -2.296, +0.512 | 2.41, 61.20 |" in text
    assert "| writer | +12.866 | +6.000 | +1.451 |" in text and "| r1 | +9.000 | +4.000 | +1.000 |" in text   # 0.866 + 8 x 1.5; 4 x 1.5
    assert text.count("\n\n| run |") == 3 and text.endswith("|\n") and "none" not in text   # marks, languages, curves each open with "| run |"
    assert "||" not in text   # every separator row is well formed
    assert PR.main(["--runs", "no-such-rung", "--markdown"]) == 2


def test_r6_a_missing_summary_stops_with_the_names():
    assert PR.main(["--runs", "no-such-rung"]) == 2
