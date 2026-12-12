"""The live config: a good file is taken, a broken one is refused, the last good stays."""
from scripts.writer_exp.live_config import Gym, apply_fixes, diff, load, validate

GOOD = """
[run]
window_steps = 100

[data.sources.pages]
kind = "hub_stream"
weight = 1.0

[signals.ce_codes]
kind = "ce_codes"
weight = 1.0

[beams.sketch_not_rising]
rule = "flat"
metric = "sketch_codes_right_percent"
windows = 10
tolerance = 0.5
message = "The sketch is not learning."
"""


def write(tmp_path, text):
    p = tmp_path / "gym.toml"
    p.write_text(text)
    return p


def test_a_good_config_passes_and_is_hashed(tmp_path):
    p = write(tmp_path, GOOD)
    cfg, h = load(p)
    assert validate(cfg) == [] and len(h) == 12
    assert Gym(p).version == 0


def test_an_unchanged_file_gives_no_change(tmp_path):
    gym = Gym(write(tmp_path, GOOD))
    assert gym.tick(100, {"sketch_codes_right_percent": 5.0}) is None


def test_a_bad_edit_is_refused_and_the_last_good_stays(tmp_path):
    p = write(tmp_path, GOOD)
    gym = Gym(p)
    p.write_text(GOOD.replace("weight = 1.0\n\n[beams", "weight = -1.0\n\n[beams"))
    change = gym.tick(200, {"sketch_codes_right_percent": 5.1})
    assert change.accepted is False and any("negative" in r for r in change.reasons)
    assert gym.cfg["signals"]["ce_codes"]["weight"] == 1.0 and gym.version == 0
    p.write_text("this is not toml [")
    change = gym.tick(300, {"sketch_codes_right_percent": 5.2})
    assert change.accepted is False and "cannot be read" in change.reasons[0]
    assert gym.version == 0


def test_a_good_edit_is_taken_and_named(tmp_path):
    p = write(tmp_path, GOOD)
    gym = Gym(p)
    gym.tick(100, {"sketch_codes_right_percent": 5.0})
    p.write_text(GOOD.replace('kind = "ce_codes"\nweight = 1.0', 'kind = "ce_codes"\nweight = 2.0'))
    change = gym.tick(200, {"sketch_codes_right_percent": 5.0})
    assert change.accepted is True and change.diff == ["signals.ce_codes.weight: 1.0 -> 2.0"]
    assert gym.version == 1 and gym.cfg["signals"]["ce_codes"]["weight"] == 2.0
    gym.record(change, 200, tmp_path)
    assert '"accepted": true' in (tmp_path / "gym_changes.jsonl").read_text()


def test_a_restart_only_key_cannot_change_hot(tmp_path):
    cfg, _ = load(write(tmp_path, GOOD + "\n[frozen]\nbatch = 16\n"))
    assert validate(cfg, {"batch": 8, "codebook": "b5020b273f24"}) == [
        "frozen.batch may not change while the run trains: restart-only"]


def test_diff_names_added_and_removed():
    assert diff({"a": 1}, {"a": 1, "b": 2}) == ["b: added"]
    assert diff({"a": {"x": 1}}, {"a": {}}) == ["a.x: removed"]
    assert diff({"a": [1, 2]}, {"a": [1]}) == ["a: changed"]


def test_a_cascade_is_checked_like_the_rest(tmp_path):
    bad = GOOD.replace('message = "The sketch is not learning."',
                       'message = "x"\ntell_for = -1\ncascade = [{ note = "no set" }, { set = "run.window_steps.x", to = 1 }]')
    cfg, _ = load(write(tmp_path, bad))
    assert validate(cfg) == [
        "beam sketch_not_rising: tell_for is a count of windows, not negative",
        "beam sketch_not_rising: fix 1 has no set (the setting it changes)",
        "beam sketch_not_rising: fix 2: run.window_steps.x is not a setting of this config"]


def test_an_unknown_beam_key_is_refused(tmp_path):
    bad = GOOD.replace('tolerance = 0.5', 'tolerance = 0.5\nrescue = true')
    cfg, _ = load(write(tmp_path, bad))
    assert validate(cfg) == ["beam sketch_not_rising: unknown key rescue"]


def test_a_fix_is_a_small_patch_on_a_copy(tmp_path):
    cfg, _ = load(write(tmp_path, GOOD))
    fixed = apply_fixes(cfg, [{"set": "signals.ce_codes.weight", "to": 2.0, "note": "double"}])
    assert fixed["signals"]["ce_codes"]["weight"] == 2.0
    assert cfg["signals"]["ce_codes"]["weight"] == 1.0 and validate(fixed) == []


CASCADE = GOOD.replace('message = "The sketch is not learning."', """message = "The sketch is not learning."
then = "stop"
tell_for = 2
watch_after = 1
tell_again = 2
cascade = [
  { set = "signals.ce_codes.weight", to = 2.0, note = "the codes count double" },
  { set = "optim.lr_scale", to = 2.0, note = "twice the learning rate" },
]""")


def test_a_fix_lives_while_its_cascade_is_unchanged(tmp_path):
    p = write(tmp_path, CASCADE)
    gym = Gym(p, run_dir=tmp_path)
    fix = gym.cfg["beams"]["sketch_not_rising"]["cascade"][0]
    change = gym.take_fix("sketch_not_rising", fix)
    assert change.accepted and gym.version == 1
    assert gym.cfg["signals"]["ce_codes"]["weight"] == 2.0            # the fix is live
    assert (tmp_path / "gym.overlay.json").is_file()
    p.write_text(CASCADE.replace("window_steps = 100", "window_steps = 50"))    # a hand edit elsewhere
    change = gym.tick(200, {})
    assert change.accepted and gym.cfg["signals"]["ce_codes"]["weight"] == 2.0  # the fix survives it
    p.write_text(CASCADE.replace("to = 2.0", "to = 3.0"))                       # the cascade itself changed
    change = gym.tick(300, {})
    assert change.accepted and gym.cfg["signals"]["ce_codes"]["weight"] == 1.0  # so its fix dropped off


def test_a_resume_keeps_the_fixes_that_are_still_owed(tmp_path):
    p = write(tmp_path, CASCADE)
    gym = Gym(p, run_dir=tmp_path)
    gym.take_fix("sketch_not_rising", gym.cfg["beams"]["sketch_not_rising"]["cascade"][1])
    again = Gym(p, run_dir=tmp_path)                                    # a resume reads the overlay back
    assert again.cfg["optim"]["lr_scale"] == 2.0 and len(again.overlay) == 1


def test_the_corruption_and_the_weight_are_settings(tmp_path):
    bad = GOOD.replace("weight = 1.0\n\n[beams", 'weight = 1.0\nalpha = 2.0\nasked = "sides"\n\n[corruption]\nhi = 1.2\nlo = 0.1\n\n[beams')
    cfg, _ = load(write(tmp_path, bad))
    assert validate(cfg) == ["corruption.hi and corruption.lo: each 0 to 1, lo not above hi",
                             "signal ce_codes: alpha 0 to 1", "signal ce_codes: asked is hole or all"]


PHASES = GOOD + """
[[phases]]
name = "plain"
max_steps = 100
[phases.set]
"corruption.hi" = 0.1
[phases.gate]
metric = "sketch_codes_right_percent"
windows = 4

[[phases]]
name = "near-miss"
max_steps = 100
[phases.set]
"signals.ce_codes.weight" = 0.5
[phases.gate]
metric = "sketch_codes_right_percent"
windows = 4
"""


def test_the_last_level_asked_is_checked_like_the_rest_of_a_signal(tmp_path):
    """32 is the sketch alone; not written is every level. The file's door cannot know the codebook's count:
    the trainer's own door refuses a level beyond it."""
    with_top = GOOD.replace('kind = "ce_codes"\nweight = 1.0\n', 'kind = "ce_codes"\nweight = 1.0\ntop_level = 32\n')
    assert with_top != GOOD and validate(load(write(tmp_path, with_top))[0]) == []
    for value, reason in (("0", "signal ce_codes: top_level: 1 or more"), ("-2", "signal ce_codes: top_level: 1 or more"),
                          ('"many"', "signal ce_codes: top_level: a number, not 'many'"),
                          ("2.5", "signal ce_codes: top_level: a whole number, not 2.5")):
        assert validate(load(write(tmp_path, with_top.replace("top_level = 32", f"top_level = {value}")))[0]) == [reason], value
    fix = with_top.replace('message = "The sketch is not learning."\n',
                           'message = "The sketch is not learning."\ntell_for = 1\nwatch_after = 1\ntell_again = 1\nthen = "notify"\n'
                           'cascade = [{ set = "signals.ce_codes.top_level", to = 48 }]\n')
    assert fix != with_top and validate(load(write(tmp_path, fix))[0]) == []     # a cascade's fix may raise it: B to A goes through the door


def test_phases_are_checked_like_the_rest(tmp_path):
    cfg, _ = load(write(tmp_path, PHASES))
    assert validate(cfg) == [] and [p["name"] for p in cfg["phases"]] == ["plain", "near-miss"]
    bad = PHASES.replace('name = "near-miss"\nmax_steps = 100', 'name = "plain"\nmax_steps = 0').replace(
        '"signals.ce_codes.weight" = 0.5', '"frozen.batch" = 16').replace(
        'metric = "sketch_codes_right_percent"\nwindows = 4\n', 'windows = 4\n', 1)
    cfg, _ = load(write(tmp_path, bad))
    assert validate(cfg) == ["phases: every phase has a name, and no two share one",
                             "phase 1: its gate needs a metric and one window or more",
                             "phase 2: frozen.batch is not a setting of this config",
                             "phase 2: max_steps is one or more"]
