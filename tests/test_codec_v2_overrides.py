"""Tests for the trainer's overrides file (runs/codec_v2/overrides.json): how the winner of the A/B on a copy
reaches the live training. A file with a typo must stop the trainer loudly, never pass silently."""
import json
import os
import subprocess

import pytest
import torch

from scripts import codec_v2_train as T
from test_codec_v2_pipeline import _cmd, hub, reserve_copy  # noqa: F401  (the fake hub fixture and the tiny command)


def _tiny():
    torch.manual_seed(0)
    return T.build(dict(T.TINY), 0)


def test_no_file_is_no_override(tmp_path):
    assert T.load_overrides(tmp_path / "overrides.json") == {}
    m = _tiny()
    assert T.apply_overrides(m, {}) == {} and float(m.vq.commitment_cost) == 0.25


def test_unknown_keys_and_bad_values_are_refused(tmp_path):
    p = tmp_path / "overrides.json"
    p.write_text(json.dumps({"comit": 8.0}))
    with pytest.raises(SystemExit, match="comit"):
        T.load_overrides(p)
    p.write_text(json.dumps({"commit": 0}))
    with pytest.raises(SystemExit, match="greater than 0"):
        T.load_overrides(p)
    p.write_text(json.dumps({"freeze_upstream": "yes"}))
    with pytest.raises(SystemExit, match="true or false"):
        T.load_overrides(p)


def test_apply_overrides_does_exactly_what_the_file_says():
    m = _tiny()
    info = T.apply_overrides(m, {"commit": 8.0})
    assert info == {"commit": [0.25, 8.0]} and float(m.vq.commitment_cost) == 8.0
    assert all(p.requires_grad == q.requires_grad for p, q in zip(_tiny().parameters(), m.parameters()))
    m = _tiny()
    info = T.apply_overrides(m, {"freeze_upstream": True})
    names = dict(m.named_parameters())
    trainable_before = [n for n, p in _tiny().named_parameters() if p.requires_grad]
    frozen = [n for n in trainable_before if not names[n].requires_grad]
    assert frozen and not any(n.startswith("decoder") for n in frozen), "only what sits before the decoder is frozen"
    assert all(names[n].requires_grad for n in names if n.startswith("decoder")), "the decoder keeps learning"
    assert info == {"frozen_values": sum(names[n].numel() for n in frozen)}
    assert float(m.vq.commitment_cost) == 0.25, "the freeze does not touch the commitment cost"
    assert T.apply_overrides(m, {"freeze_upstream": True}) == {"frozen_values": 0}, "a second call is harmless"
    assert T.apply_overrides(m, {"freeze_upstream": False}) == {}


def test_the_trainer_applies_the_override_file_on_its_next_start(hub, tmp_path):
    data = tmp_path / "data"
    reserve_copy(hub, data)
    out = tmp_path / "out"
    env = {**os.environ, "CODEC_V2_FAKE_HUB": str(hub)}
    r1 = subprocess.run(_cmd(out, data, 6), capture_output=True, text=True, env=env, timeout=600)
    assert r1.returncode == 0, r1.stdout[-2500:]
    assert "OVERRIDES" not in r1.stdout, "with no file nothing is reported"
    (out / "overrides.json").write_text(json.dumps({"commit": 8.0, "freeze_upstream": True}))
    r2 = subprocess.run(_cmd(out, data, 12), capture_output=True, text=True, env=env, timeout=600)
    assert r2.returncode == 0, r2.stdout[-2500:]
    assert "RESUMED at step" in r2.stdout
    assert "OVERRIDES from overrides.json: {'commit': 8.0, 'freeze_upstream': True} -> " in r2.stdout, r2.stdout[-2500:]
    assert "'commit': [0.25, 8.0]" in r2.stdout and "'frozen_values':" in r2.stdout
    (out / "overrides.json").write_text(json.dumps({"comit": 8.0}))
    r3 = subprocess.run(_cmd(out, data, 12), capture_output=True, text=True, env=env, timeout=600)
    assert r3.returncode != 0 and "unknown key(s) ['comit']" in r3.stdout + r3.stderr, (r3.returncode, r3.stdout[-1500:])


def test_commit_weights_are_validated_and_applied(tmp_path):
    """Shares over the levels: a list, not negative, summing to one; the wrong length is refused at apply time."""
    k = len(_tiny().vq.levels)
    good = [1.0] + [0.0] * (k - 1)
    for bad in ([0.5, 0.2], [0.6, 0.5], [-0.5, 1.5], "uniform", [0.5, None]):
        p = tmp_path / f"ov_{abs(hash(str(bad)))}.json"
        p.write_text(json.dumps({"commit_weights": bad}))
        with pytest.raises(SystemExit):
            T.load_overrides(p)
    p = tmp_path / "ov_good.json"
    p.write_text(json.dumps({"commit_weights": good}))
    o = T.load_overrides(p)
    m = _tiny()
    info = T.apply_overrides(m, o)
    assert m.vq.commit_weights == [float(x) for x in good] and info["commit_weights"] == [0.0, 1.0]
    with pytest.raises(SystemExit):
        T.apply_overrides(_tiny(), {"commit_weights": [1.0]})
