"""Tests for scripts/pull_shares.py: the blend of a uniform and a proportional pull, the files the A/B harness
reads, the guards between a hand-written file and a running experiment, and the premises the blend rests on
(read from the stored probes when they are on disk). Tiny model on the processor. Every test must be able to fail."""
import hashlib
import json
from pathlib import Path

import pytest
import torch

from scripts import codec_v2_ab as AB
from scripts import codec_v2_train as T
from scripts import pull_shares as S

ROOT = Path(__file__).resolve().parents[1]
STORED = ("mini24/control", "mini24/commit10", "mini24/prop", "control", "freeze", "commit")


def _model():
    torch.manual_seed(0)
    return T.build(dict(T.TINY), 0)


def _short(w: list[float], k: int) -> list[float]:
    """The 32 shares seen by a model with k levels: consecutive groups, each group's share added up."""
    n = len(w)
    return [sum(w[(i * n) // k:((i + 1) * n) // k]) for i in range(k)]


def test_blend_zero_is_uniform_and_the_bands_move_the_right_way():
    k = S.LEVELS
    assert S.blend(0.0) == [1.0 / k] * k
    assert S.blend(1.0) == pytest.approx(S.proportional())
    blends = [S.blend(a) for a in (0.0, 0.3, 0.6, 1.0)]
    for w in blends:
        assert len(w) == k and abs(sum(w) - 1.0) < 1e-12 and min(w) >= 0
        assert len(set(w[1:24])) == 1 and len(set(w[24:])) == 1, "one number for the middle levels (2 to 24), one for the fine (25 to 32)"
    firsts, middles, fines = [w[0] for w in blends], [w[1] for w in blends], [w[-1] for w in blends]
    assert firsts == sorted(firsts) and fines == sorted(fines), "more extra: level 1 and the fine levels get more"
    assert middles == sorted(middles, reverse=True), "more extra: the middle levels get less"
    assert S.blend(0.3)[1] > 0.7 / k - 1e-12, "at 30 percent the middle levels keep at least 70 percent of a uniform share"


def test_fine_extra_moves_only_the_fine_levels():
    k = S.LEVELS
    w0, t0 = S.fine_extra(0.0)
    assert w0 == [1.0 / k] * k and t0 == 10.0
    w, total = S.fine_extra(10.0)
    assert abs(sum(w) - 1.0) < 1e-12 and total == pytest.approx(12.5)
    f = S.forces(w, total)
    assert f[:24] == pytest.approx([10.0] * 24), "levels 1 to 24 stay at the live pull"
    assert f[24:] == pytest.approx([20.0] * 8), "the fine levels double"


def test_the_two_files_carry_the_designed_forces_and_their_own_hash(tmp_path):
    assert S.main(["pull_shares", str(tmp_path)]) == 0
    b = json.loads((tmp_path / "weights_blend30.json").read_text())
    f = json.loads((tmp_path / "weights_fine20.json").read_text())
    for d in (b, f):
        w = d["weights"]
        assert len(w) == 32 and abs(sum(w) - 1.0) < 1e-8 and min(w) > 0
        assert d["sha256"] == hashlib.sha256(json.dumps(w).encode()).hexdigest()
        assert d["forces"] == pytest.approx(S.forces(w, d["total"]), rel=1e-5)
    u = b["total"] / 32                      # the share of a level under a uniform pull of 10
    fb, ff = b["forces"], f["forces"]
    assert fb[0] / 10 == pytest.approx(4.35, abs=0.01) and fb[1] / 10 == pytest.approx(0.77, abs=0.01) and fb[-1] / 10 == pytest.approx(1.25, abs=0.01)
    assert ff[:24] == pytest.approx([10.0] * 24, abs=1e-5) and ff[24:] == pytest.approx([20.0] * 8, abs=1e-5)
    assert b["total"] == 10.0 and f["total"] == pytest.approx(12.5)


def test_the_quantizer_spends_the_pull_as_the_file_says():
    """The loss with shares is the uniform formula's per-level loss, each level scaled by its share x level count."""
    c = dict(T.TINY)
    m = _model().eval()
    k = len(m.vq.levels)
    shares = _short(S.blend(0.3), k)
    assert abs(sum(shares) - 1.0) < 1e-9
    torch.manual_seed(0)
    z = torch.randn(2, c["ctx"], c["E"])

    def loss(weights, commit):
        m.vq.commit_weights, m.vq.commitment_cost = weights, commit
        return float(m.vq(z)[1])

    terms = []
    for i in range(k):
        e = [0.0] * k
        e[i] = 1.0
        terms.append(loss(e, 10.0))
    got = loss(shares, 10.0)
    want = sum(shares[i] * terms[i] for i in range(k))
    assert got != pytest.approx(loss(None, 10.0), rel=1e-3), "the blend must not be the uniform pull in disguise"
    assert abs(got - want) < 1e-4 * max(1.0, abs(want))
    m.vq.commit_weights = None


def test_apply_arm_takes_the_file_and_records_the_shares(tmp_path):
    S.main(["pull_shares", str(tmp_path)])
    w = json.loads((tmp_path / "weights_fine20.json").read_text())
    m = _model()
    k = len(m.vq.levels)
    shares = _short(w["weights"], k)
    info = AB.apply_arm(m, "prop", w["total"], shares)
    assert m.vq.commit_weights == pytest.approx(shares) and float(m.vq.commitment_cost) == pytest.approx(12.5)
    assert info["weights"] == [round(float(x), 5) for x in shares], "the summary must carry the shares it ran with"


def test_a_hand_written_file_cannot_silently_bend_an_arm():
    k = len(_model().vq.levels)
    even = [1.0 / k] * k
    bad = [
        [float("nan")] + even[1:],                       # a blank that passes every comparison
        [float("inf")] + [0.0] * (k - 1),
        even[:-1],                                       # one share short, still sums to 1
        even + [0.0],                                    # one share too many
        [1.0 / (k - 1)] * (k - 1),
        [-0.1] + [1.1 / (k - 1)] * (k - 1),
        [0.0] * k,
        None,
        [],
    ]
    for w in bad:
        with pytest.raises(SystemExit):
            AB.apply_arm(_model(), "prop", 10.0, w)
    assert AB.apply_arm(_model(), "prop", 10.0, even)["weights"] == [round(1.0 / k, 5)] * k


def test_the_trainer_refuses_the_same_files(tmp_path):
    k = len(_model().vq.levels)
    good = {"commit": 10.0, "commit_weights": [1.0 / k] * k}
    p = tmp_path / "overrides.json"
    p.write_text(json.dumps(good))
    o = T.load_overrides(p)
    m = _model()
    T.apply_overrides(m, o)
    assert m.vq.commit_weights == pytest.approx(good["commit_weights"]) and float(m.vq.commitment_cost) == 10.0
    for w in ([float("nan")] + good["commit_weights"][1:], [float("inf")] + [0.0] * (k - 1),
              [1.0 / (k - 1)] * (k - 1), [1.0 / (k + 1)] * (k + 1), [-0.1] + [1.1 / (k - 1)] * (k - 1)):
        p.write_text(json.dumps({**good, "commit_weights": w}))
        with pytest.raises(SystemExit):
            T.apply_overrides(_model(), T.load_overrides(p))


def _arms():
    for name in STORED:
        d = ROOT / "runs" / "codec_v2_ab" / name
        yield name, json.loads((d / "probe_before.json").read_text())["probe"], json.loads((d / "probe_after.json").read_text())["probe"]


@pytest.mark.skipif(not (ROOT / "runs/codec_v2_ab/mini24/prop/probe_after.json").exists(), reason="stored probes not on this machine")
def test_the_premises_of_the_blend_hold_in_the_stored_probes():
    """1. The reading is not a size effect: the page energy did not move in any stored arm.
       2. Under the proportional pull the leftover after level 1 did not move, the final leftover fell, the reading rose.
       3. Under the uniform pull 10 the final leftover barely moved."""
    arms = list(_arms())
    for name, b, a in arms:
        for lang in AB.LANGS:
            assert abs(a[lang]["energy"] / b[lang]["energy"] - 1.0) < 1e-4, f"{name} {lang}: the page energy moved"
    _, b, a = [x for x in arms if x[0] == "mini24/prop"][0]
    for lang in AB.LANGS:
        assert abs(a[lang]["level0_share"] - b[lang]["level0_share"]) < 5e-4, f"{lang}: level 1's leftover moved"
        assert a[lang]["final_residual_share"] < b[lang]["final_residual_share"] - 1e-3, f"{lang}: the final leftover did not fall"
        assert a[lang]["vq_like"] > b[lang]["vq_like"], f"{lang}: the reading did not rise"
    _, b, a = [x for x in arms if x[0] == "mini24/commit10"][0]
    for lang in AB.LANGS:
        assert abs(a[lang]["final_residual_share"] - b[lang]["final_residual_share"]) < 5e-3, f"{lang}: uniform 10 moved the final leftover"


def test_forty_eight_level_fine_pull_and_the_32_level_files_unchanged(tmp_path):
    """6 December 2026: 16 levels appended on the trained 32. Levels 1 to 24 keep pull 10, levels 25 to 48 get 20."""
    w, total = S.fine_extra(10.0, levels=48, fine=24)
    assert len(w) == 48 and abs(sum(w) - 1) < 1e-12 and abs(total - 15.0) < 1e-12
    f = S.forces(w, total)
    assert all(abs(x - 10) < 1e-9 for x in f[:24]), "levels 1 to 24 must feel exactly 10"
    assert all(abs(x - 20) < 1e-9 for x in f[24:]), "levels 25 to 48 must feel exactly 20"
    S.main(["pull_shares", str(tmp_path)])
    w48 = json.loads((tmp_path / "weights_fine20_48.json").read_text())
    assert w48["total"] == 15.0 and len(w48["weights"]) == 48 and w48["design"]["levels"] == 48
    assert [round(x, 6) for x in w48["forces"]] == [10.0] * 24 + [20.0] * 24
    stored = ROOT / "runs" / "codec_v2_ab" / "blend45" / "weights_fine20.json"
    if stored.exists():
        now = json.loads((tmp_path / "weights_fine20.json").read_text())
        assert now["sha256"] == json.loads(stored.read_text())["sha256"], "the file of the passed test changed its bytes"
