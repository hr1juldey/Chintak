"""The recipe of record (docs/design/PAPER_RECIPE_RUN_2026-12-14.md), guarded (14 December 2026).

The owner: "Data is ours, recipe is theirs, that is the thing." This file holds the paper's numbers against the
three places that carry them: the configuration (configs/gym.paper_recipe.toml), the trainer's own defaults, and
the launch script's flags. A later hand that moves one of them without moving this file is caught here.
"""
import re
import tomllib
from pathlib import Path

import pytest

from scripts.writer_exp import printer_train as PT

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "configs" / "gym.paper_recipe.toml"
LAUNCH = ROOT / "scripts" / "paper_launch.sh"


def _cfg() -> dict:
    return tomllib.loads(RECIPE.read_text())


def _launch_flags() -> dict:
    """The launch script's FLAGS as a dict: a flag with the token after it, or True for a switch."""
    m = re.search(r'^FLAGS="(.*)"$', LAUNCH.read_text(), re.M)
    assert m, "the launch script's FLAGS line was not found"
    toks, out, i = m.group(1).split(), {}, 0
    while i < len(toks):
        if i + 1 < len(toks) and not toks[i + 1].startswith("--"):
            out[toks[i]], i = toks[i + 1], i + 2
        else:
            out[toks[i]], i = True, i + 1
    return out


def test_the_recipe_file_reads_as_the_papers_numbers():
    r = PT.Readings.from_config(_cfg())
    assert PT.asked_levels(r, 48)[-1] == 48, "every level in one pass (the paper, 3.4)"
    assert (r.corrupt_hi, r.corrupt_lo) == (0.9, 0.1), "a mean rate of 0.50, linearly decreasing (the paper, F.3)"
    assert (r.corrupt_hi + r.corrupt_lo) / 2 == pytest.approx(0.5)
    assert r.alpha == 0.0, "every code position weighs the same (the paper's main runs)"
    assert r.lr_scale == 1.0 and r.weight_decay == 0.1 and r.clip == 1.0, "Table 6, and no hand on the rate"
    assert r.own_share == 0.0 and r.own_upto == 0, "no own-codes lesson: that is the second run, not this one"
    assert r.walk == "soft" and r.temperature == 1.0


def test_the_recipe_has_one_phase_that_ends_by_its_budget_and_no_alarm():
    cfg = _cfg()
    phases = cfg["phases"]
    assert [p["name"] for p in phases] == ["paper"] and phases[0]["max_steps"] == 250000, "Table 6: 250,000 updates"
    assert phases[0]["gate"]["min_steps"] == 250000, "the only phase ends by its budget alone"
    assert "set" not in phases[0], "nothing is overridden inside the phase"
    assert "beams" not in cfg, "no alarm ladder in the paper's recipe"
    assert cfg["run"]["window_steps"] == 50


def test_the_launch_flags_and_the_trainer_s_defaults_are_the_papers_numbers():
    flag = _launch_flags()
    assert flag["--pages"] == "256", "Table 6: a global batch of 256 sequences of 1,024 tokens"
    assert flag["--steps"] == "250000" and flag["--exam-every"] == "50" and flag["--judge-model"] == "gpt2"
    assert flag["--mlflow"] is True and flag["--compile"] == "on"
    assert "--resume" not in flag and "--lr" not in flag and "--warmup" not in flag, "from zero, and the trainer's own rate"
    a = PT.build_parser().parse_args(["--out", "x", "--pages", "256", "--micro", "0"])
    assert a.lr == 3e-4 and a.warmup == 500 and a.seed == 42, "Table 6 and Appendix C"
    assert (a.width, a.layers, a.heads) == (768, 12, 12) and a.dropout == 0.1, "Table 6"
    assert a.resume in (None, "", False) or not a.resume, "ab initio: nothing carried from the week's weights"


def test_the_rate_curve_reaches_the_papers_floor_at_the_last_update():
    from scripts.writer_exp import t1_think as T1
    assert T1.lr_at(250000, 500, 3e-4, 250000) == pytest.approx(3e-5, rel=1e-6), "Table 6: the floor of 3e-5"
    assert T1.lr_at(500, 500, 3e-4, 250000) == pytest.approx(3e-4), "the peak at the end of the warm-up"
    assert T1.lr_at(10000, 500, 3e-4, 250000) > 0.99 * 3e-4, "near the peak at the paper's first reading, 10,000 updates"
