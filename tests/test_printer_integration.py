"""THE CAMPAIGN, INTEGRATION. The pieces in a row, and the trainer's REAL loop driven as a program, on the
processor at a tiny size (the plan's Task P11). What each is FOR: that the parts agree when they are put
together, that a run can be steered under itself, that a resume goes on with the same numbers, and that
what the files promise is what a reader gets."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.writer_exp import live_config as LC
from scripts.writer_exp import p1_codes as P1
from scripts.writer_exp import predictor as PD
from scripts.writer_exp import printer as PR
from scripts.writer_exp import printer_train as PT
from scripts.writer_exp import release as R
from scripts.writer_exp import targets as TG
from scripts.writer_exp.metrics_registry import Registry
from scripts.writer_exp.writer_train import FRAME

from tests.test_printer_unit import FakeVQ, inputs_for, tiny

ROOT = Path(__file__).resolve().parents[1]
PY, EXAMPLE = sys.executable, (ROOT / "configs" / "gym.example.toml").read_text()
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", UV_NO_SYNC="1")


def gym_text(window=1, plain_steps=1):
    """The example file as a test needs it: the cached local pages alone, a window of `window` updates, and
    a first phase whose budget is `plain_steps`, so the second phase enters early."""
    out, cur, name = [], None, None
    for line in EXAMPLE.split("\n"):
        if line.startswith("["):
            cur = line if line.startswith("[data.sources.") else None
        if line.startswith("name = "):
            name = line
        if cur and line.startswith("enabled = "):
            line = "enabled = " + ("true" if cur.startswith("[data.sources.local_pages]") else "false")
        if line.startswith("max_steps = ") and name == 'name = "plain"':
            line = f"max_steps = {plain_steps}"
        if line.startswith("window_steps = "):
            line = f"window_steps = {window}"
        out.append(line)
    return "\n".join(out)


def tiny_args(out, gym, steps):
    return ["--out", str(out), "--device", "cpu", "--width", "16", "--layers", "1", "--heads", "2", "--compile", "off",
            "--steps", str(steps), "--pages", "2", "--micro", "2", "--exam-every", "2", "--exam-batch", "48",
            "--gym-config", str(gym), "--seed", "3"]


def cli(args, log: Path) -> int:
    r = subprocess.run([PY, "scripts/writer_exp/printer_train.py", *args], cwd=ROOT, env=ENV,
                       capture_output=True, text=True, timeout=900)
    log.write_text(r.stdout + "\n--- stderr ---\n" + r.stderr)
    return r.returncode


def rows(d: Path) -> list[dict]:
    f = Path(d) / "rows.jsonl"
    return [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []


def last_row(d: Path, step: int) -> dict:
    return [r for r in rows(d) if r["step"] == step][-1]


def test_a_resume_goes_on_with_the_same_numbers_as_a_straight_run_and_the_files_keep_their_promises(tmp_path):
    a, b = tmp_path / "straight", tmp_path / "resumed"
    for d in (a, b):
        d.mkdir()
        (d / "gym.toml").write_text(gym_text())
    assert cli(tiny_args(a, a / "gym.toml", 2), a / "run.log") == 0, (a / "run.log").read_text()[-3000:]
    assert cli(tiny_args(b, b / "gym.toml", 1), b / "run.log") == 0, (b / "run.log").read_text()[-3000:]
    ck = torch.load(b / "checkpoint.pt", map_location="cpu", weights_only=True)
    assert ck["step"] == 1 and ck["examples_seen"] == 2 and ck["phase"] == {"phase": 1, "phase_start": 1}
    assert len(ck["gym_config_hash"]) == 12 and "rng" in ck and ck["rng"]["gen"] is not None
    assert cli(tiny_args(b, b / "gym.toml", 2) + ["--resume", str(b / "checkpoint.pt")], b / "run2.log") == 0
    straight, resumed = last_row(a, 2), last_row(b, 2)
    assert straight["train_loss_codes_nats"] == pytest.approx(resumed["train_loss_codes_nats"], abs=1e-5)
    assert straight["examples_seen_count"] == resumed["examples_seen_count"] == 4
    assert [r["step"] for r in rows(b)] == [0, 1, 1, 2]                    # the resumed run's first reading is at its step
    reg = Registry()
    assert all(PT.undeclared(r, reg) == [] for r in rows(a) + rows(b))     # every name a row carries is declared
    by_step = [r for r in rows(a) if r["step"] in (1, 2)]
    assert [r["gym_phase_index"] for r in by_step] == [1, 1] and [r["gym_config_version"] for r in by_step] == [2, 2]
    assert json.loads((a / "phase.json").read_text()) == {"phase": 1, "phase_start": 1, "name": "near-miss"}
    changes = [json.loads(x) for x in (a / "gym_changes.jsonl").read_text().splitlines()]
    assert [(c["step"], c["origin"], c["accepted"]) for c in changes] == [(0, "phase:plain", True), (1, "phase:near-miss", True)]
    assert all(c["accepted"] for c in changes)
    base = json.loads((a / "baseline.json").read_text())
    assert len(base["common_code_floor_percent"]) == 48 and base["pages_train"] == 6000 and base["judge_pages"] == 48
    last = rows(a)[-1]
    assert last["step"] == 2 and last["sketch_codes_right_percent"] is not None and last["hole_tokens_right_percent"] is not None
    assert all(r["mix_local_pages_served_percent"] == 100.0 for r in rows(a) if "mix_local_pages_served_percent" in r and r["mix_local_pages_served_percent"] is not None)
    summary = json.loads((a / "summary.json").read_text())
    assert summary["steps_run"] == 2 and summary["days"]["500_000_pages"] > 0


def test_the_exam_carries_the_papers_judge_and_says_none_never_zero(tmp_path):
    """The owner, 14 Dec: data ours, recipe theirs. The exam scores the spelled holes as the paper does: ROUGE-L
    against the true hole always; the perplexity of the spelled text under GPT-2 from the local cache when asked;
    None, never a zero, when no model is asked. Every name a row carries stays declared."""
    a, b = tmp_path / "judge", tmp_path / "no_model"
    for d in (a, b):
        d.mkdir()
        (d / "gym.toml").write_text(gym_text())
    assert cli(tiny_args(a, a / "gym.toml", 2) + ["--judge-model", "gpt2"], a / "run.log") == 0, (a / "run.log").read_text()[-3000:]
    assert cli(tiny_args(b, b / "gym.toml", 2), b / "run.log") == 0, (b / "run.log").read_text()[-3000:]
    exams = [r for r in rows(a) if "hole_rouge_l_percent" in r]
    assert exams, "no exam row carries the judge"
    for r in exams:
        assert 0.0 <= r["hole_rouge_l_percent"] <= 100.0 and r["hole_text_ppl"] is not None and r["hole_text_ppl"] > 1.0
        assert r["truth_text_ppl"] is not None and r["truth_text_ppl"] > 1.0
    for r in [r for r in rows(b) if "hole_rouge_l_percent" in r]:
        assert 0.0 <= r["hole_rouge_l_percent"] <= 100.0 and r["hole_text_ppl"] is None and r["truth_text_ppl"] is None
    assert json.loads((a / "args.json").read_text())["judge_model"] == "gpt2"
    assert all(PT.undeclared(r, Registry()) == [] for r in rows(a) + rows(b))
    # WHAT THE EXAM SPELLED IS KEPT (the owner, 15 Dec: "Okay do it. Do it like that"): the model's grade reads it
    # from the disk; the trainer never talks to the network. One file an exam; the truth is the page's own hole.
    import torch
    from transformers import AutoTokenizer
    from scripts.writer_exp import paper_grade as PG
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-1.5B")
    for d in (a, b):
        kept = sorted((d / "exams").glob("step_*.pt"))
        steps = [int(f.stem.split("_")[1]) for f in kept]
        assert steps == sorted({r["step"] for r in rows(d) if "hole_rouge_l_percent" in r}), steps
        for f in kept:
            ex = torch.load(f, weights_only=True)
            n = ex["spelled"].shape[0]
            assert ex["spelled"].dtype == torch.int32 and ex["spelled"].shape == (n, 640 - 384) == tuple(ex["truth"].shape)
            assert tuple(ex["page"].shape) == (n, 1024) and ex["a"] == 384
            assert torch.equal(ex["page"][:, 384:640].to(torch.int64), ex["truth"].to(torch.int64)), "the truth is the page's hole"
        asked = []
        s = PG.grade_exam(d, steps[0], lambda sys, u: (asked.append(u) or ('{"valid_code": 1, "fits": 1, "score": 9, "why": "ok"}',
                                                                           {"prompt_tokens": 5, "completion_tokens": 2})), tok)
        assert s["holes"] == n and len(asked) == n and "<<<HOLE>>>" in asked[0] and s["score_mean"] == 9 and s["dollars"] > 0


def test_the_real_loop_takes_a_hand_edit_under_the_run(tmp_path):
    d, gym = tmp_path / "hot", tmp_path / "hot" / "gym.toml"
    d.mkdir()
    gym.write_text(gym_text())
    with (d / "run.log").open("w") as f:
        p = subprocess.Popen([PY, "scripts/writer_exp/printer_train.py", *tiny_args(d, gym, 2)], cwd=ROOT, env=ENV,
                             stdout=f, stderr=subprocess.STDOUT)
        waited = 0
        while waited < 500 and not any(r["step"] == 1 for r in rows(d)):   # the first window is behind it: the run is training
            time.sleep(1)
            waited += 1
        gym.write_text(gym_text().replace("[optim]", "[optim]\nlr_scale = 1.2"))   # edited UNDER the run
        rc = p.wait(timeout=900)
    assert rc == 0 and waited < 500, (d / "run.log").read_text()[-3000:]
    changes = [json.loads(x) for x in (d / "gym_changes.jsonl").read_text().splitlines()]
    hand = [c for c in changes if c["origin"] == "hand"]
    assert len(hand) == 1 and hand[0]["accepted"] and hand[0]["changes"] == ["optim.lr_scale: added"]
    assert hand[0]["step"] == [r["step"] for r in rows(d)][-1]             # taken at the very next window


def test_shown_codes_corrupted_are_the_inputs_and_the_gradient_reaches_the_parameters_never_the_tables():
    m, tabs = tiny(seed=7)
    vq = FakeVQ(tabs)
    inp, teacher = inputs_for((1, 2, 4))
    flat = torch.cat(teacher, 1)
    shown = flat.clone()
    shown[:, 0] = (shown[:, 0] + 1) % 20                                  # level 1's code shown wrong
    shown[:, 1:3] = (shown[:, 1:3] + 1) % 20                              # level 2's codes shown wrong
    x = TG.level_inputs_from_codes(vq, TG.split_codes(shown, [1, 2, 4]), [1, 2, 4])
    x_true = TG.level_inputs_from_codes(vq, teacher, [1, 2, 4])
    assert torch.equal(x[0], x_true[0])                                  # level 1 is shown no code of any level
    assert not torch.equal(x[1], x_true[1]) and not torch.equal(x[2], x_true[2])   # levels 2 and 3 read the wrong ones
    PR.printer_loss(m, dict(inp, x=x), teacher, PR.unit_weights([1, 2, 4], 0.0), [1, 2, 3]).backward()
    assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in m.parameters())
    assert all(not b.requires_grad for b in m.buffers())                  # the tables are frozen: never a gradient
    assert m.n_parameters() == sum(p.numel() for p in m.parameters()) and m.n_parameters() > 0


def test_a_walk_that_names_the_teacher_s_codes_is_spelled_by_the_reader_as_well_as_the_codebook():
    rel = R.load_release(ROOT / "runs" / "exports" / "codebook" / "v2.0", verify_sha=False, device="cpu")
    levels, vq = [int(x) for x in rel.levels], rel.model.vq
    n_codes = int(rel.config["model"]["codes"])
    pool = np.load(ROOT / "runs" / "predictor" / "cache" / "pages_256.npz")["pages"][:2]
    codes = P1.encode_bank(rel, pool, torch.device("cpu"), False)
    teacher = TG.split_codes(codes, levels)
    spans = [PT.JUDGE_HOLE] * 2
    truth = torch.as_tensor(np.asarray(pool, dtype=np.int64))
    inp = PD.page_inputs(vq, codes, PD.frames_of(rel.model._encode_pre_quant, truth, spans, 151662),
                         PD.level_masks_batch(spans, levels, FRAME), levels)

    class Oracle:
        """A generator that always names the teacher's own code: the walk must then rebuild the codebook's latent."""

        def __call__(self, x, frame, hole, j):
            return torch.zeros(x.shape[0], x.shape[1], 1)

        def code_logits(self, h, j):
            want = teacher[j][inp["hole"][j] > 0]
            lg = torch.full((want.shape[0], n_codes), -10.0)
            lg[torch.arange(want.shape[0]), want] = 10.0
            return lg

    out = PR.walk(Oracle(), vq, inp, teacher, list(range(1, len(levels) + 1)), soft=True)
    assert sum(out["right"]) == sum(out["units"]) and sum(out["units"]) > 0
    assert torch.allclose(out["z_hat"], P1.cum_latent(vq, teacher, len(levels)), atol=1e-4)   # every level of the page
    a, b = PT.JUDGE_HOLE.a, PT.JUDGE_HOLE.b
    toks = TG.readout_tokens(rel.model, out["z_hat"][:, a:b])
    right = float((toks == truth[:, a:b]).float().mean())
    assert right >= 0.90, right                                           # the codebook and the reader spell the hole back


def test_the_real_loop_goes_from_the_sketch_alone_to_every_level_under_itself(tmp_path):
    """The week's plan (the owner, 12 Dec): the sketch alone first, then every level, with no stop. A phase
    raises the last level asked through the same door as a fix. A hand edit at the wrong place is refused and said
    (the entered phase sets it); in the phase's own table it lands at the next window. The lesson follows the file,
    the exam keeps walking every level, and every row says which lesson comes next."""
    d, gym = tmp_path / "switch", tmp_path / "switch" / "gym.toml"
    d.mkdir()
    text = gym_text(window=1, plain_steps=2)
    text = text.replace('kind = "ce_codes"\n', 'kind = "ce_codes"\ntop_level = 32\n', 1)      # inside the signal's table
    text = text.replace('"corruption.hi" = 0.9\n', '"corruption.hi" = 0.9\n"signals.ce_codes.top_level" = 48\n', 1)
    lines = text.splitlines()                                  # setting lines exactly: the example's comments name them too
    assert lines.count("top_level = 32") == 1 and lines.count('"signals.ce_codes.top_level" = 48') == 1
    gym.write_text(text)
    with (d / "run.log").open("w") as f:
        p = subprocess.Popen([PY, "scripts/writer_exp/printer_train.py", *tiny_args(d, gym, 6)], cwd=ROOT, env=ENV,
                             stdout=f, stderr=subprocess.STDOUT)
        waited = 0
        while waited < 600 and not any(r["step"] == 2 for r in rows(d)):     # the switch by the phase is behind it
            time.sleep(1)
            waited += 1
        gym.write_text(text.replace("\ntop_level = 32\n", "\ntop_level = 20\n", 1))   # by hand, at the WRONG place: the entered phase sets it
        waited2 = 0
        while waited2 < 600 and not any(r["step"] == 3 for r in rows(d)):   # that refusal is behind it
            time.sleep(1)
            waited2 += 1
        gym.write_text(text.replace('"signals.ce_codes.top_level" = 48\n', '"signals.ce_codes.top_level" = 20\n', 1))   # by hand, in the phase's own table
        rc = p.wait(timeout=900)
    log = (d / "run.log").read_text()
    assert rc == 0 and waited < 600 and waited2 < 600, log[-3000:]
    tops = {s: last_row(d, s)["asked_top_level"] for s in range(7)}
    assert tops == {0: 32, 1: 32, 2: 48, 3: 48, 4: 20, 5: 20, 6: 20}, tops
    assert "the lesson now asks levels 1 to 48" in log and "the lesson now asks levels 1 to 20" in log, log[-3000:]
    changes = [json.loads(x) for x in (d / "gym_changes.jsonl").read_text().splitlines()]
    assert [(c["origin"], c["accepted"]) for c in changes] == [
        ("phase:plain", True), ("phase:near-miss", True), ("hand", False), ("hand", True)]
    assert "signals.ce_codes.top_level: 32 -> 48" in changes[1]["changes"]
    assert any("Edit it in the phase's table" in r for r in changes[2]["reasons"]), changes[2]   # said, never silently undone
    assert changes[3]["changes"] == ["phases: changed", "signals.ce_codes.top_level: 48 -> 20"]   # the phase's table, and the lesson it now asks
    exam = last_row(d, 6)
    assert exam["sketch_codes_right_percent"] is not None and exam["level_48_codes_right_percent"] is not None   # every level is walked, whatever the lesson
    assert json.loads((d / "summary.json").read_text())["steps_run"] == 6
