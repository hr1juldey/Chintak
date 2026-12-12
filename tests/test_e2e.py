"""Tests for the end-to-end system (scripts/writer_exp/e2e.py) and its card script (scripts/writer_exp/e2e_train.py),
on the tiny Qwen2 and the fake codebook of tests/test_body_writer.py, with lessons from the fake store of
tests/test_e2e_pool.py (B: docs/design/E2E_NO_HELP_PLAN_2026-12-12.md).

Every test must be able to fail: each one names the mistake it catches in its docstring."""
from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch
from test_body_writer import (
    LEVELS,
    MARKERS,
    PAGE,
    FakeCodec,
    H,
    V,
    context,
    page_batch,
    tiny_body,
)
from test_e2e_pool import CHAR, FT_LANGS, REPOS, nests, tiny_pages, tiny_world
from transformers import Qwen2Config, Qwen2ForCausalLM

from scripts.writer_exp import body_writer as BW
from scripts.writer_exp import data as DT
from scripts.writer_exp import e2e as EE
from scripts.writer_exp import e2e_pool as EP
from scripts.writer_exp import e2e_train as ET
from scripts.writer_exp import p1_codes as P1
from scripts.writer_exp import targets as TG
from scripts.writer_exp.body import Body

ROOT = Path(__file__).resolve().parents[1]
WRITTEN = (1, 3)                      # the fake codebook has three levels: level 2 is dropped
HOLES = ((5, 13), (9, 20))            # two holes: 8 tokens and 11, each in its own place
TOKENIZER_IDS = "250,251,252,253"


def ragged(seed: int = 0):
    """Two pages with holes of a different place and length: the kept context, each sample's a and b."""
    torch.manual_seed(seed)
    base, codec = tiny_body(), FakeCodec()
    pages = page_batch(2, seed=1)
    ctxs = [DT.build_context(pg, "span", MARKERS, span=DT.Span(a, b))[0] for pg, (a, b) in zip(pages, HOLES, strict=True)]
    ids, pad = DT.collate_contexts(ctxs, MARKERS.pad)
    kv = BW.context_cache(base, ids, pad)
    idx, _ = TG.teacher_codes(codec.model, pages)
    head = P1.CodeHead(H, V, len(LEVELS))
    P1.init_head_bias(head, idx, LEVELS)
    a, b = torch.tensor([x[0] for x in HOLES]), torch.tensor([x[1] for x in HOLES])
    teacher = TG.split_codes(idx, LEVELS)
    return {"base": base, "codec": codec, "head": head, "kv": kv, "clen": (~pad).sum(1), "valid": ~pad, "a": a, "b": b, "teacher": teacher,
                "readout": lambda rows: TG.readout_tokens(codec, rows), "pages": pages, "idx": idx, "tab": EE.unit_tables(LEVELS, a, b)}


def force(head, code: int) -> None:
    """A head that writes `code` wherever it writes (the bias trick of test_body_writer)."""
    with torch.no_grad():
        head.w.weight.zero_()
        head.bias[:, :] = -50.0
        head.bias[:, code] = 50.0


def written(teacher, tab, own, k: int) -> list:
    """The codebook's codes of both frames with `own` [B, U] in the valid units of level k that touch each hole."""
    codes = [t.clone() for t in teacher]
    units, valid, _ = tab[k]
    for i in range(len(teacher[0])):
        codes[k - 1][i, units[i][valid[i]]] = own[i][valid[i]]
    return codes


def own_codes(w, out: dict, upto: int) -> list:
    """The codebook's codes of both frames with the walk's own codes at every written level under `upto`."""
    codes = list(w["teacher"])
    for k in WRITTEN:
        if k <= upto:
            codes = written(codes, w["tab"], out["codes"][k], k)
    return codes


def read_hole(w, codes, i: int, upto: int) -> torch.Tensor:
    """The readout's text of sample i's hole from a code list over the written levels under `upto`."""
    z = EE.latent_of([c[i:i + 1] for c in codes], w["codec"].vq, tuple(x for x in WRITTEN if x <= upto))
    return w["readout"](EE.hole_rows(z, w["a"][i:i + 1], w["b"][i:i + 1]))[0]


def test_no_loop_in_a_loop_and_no_branch_in_a_branch():
    """Catches: a nested loop or branch in the system or its card script (the owner's rule: flat code)."""
    for name in ("e2e.py", "e2e_train.py"):
        assert nests(ROOT / "scripts" / "writer_exp" / name) == [], name


def test_hole_pass_equals_one_full_pass():
    """Catches: the hole's pass over the kept context differing from the writer of record's one full pass over
    [context, hole] (a wrong mask, a wrong position, a cache read wrongly, a cache left longer)."""
    base = tiny_body()
    pages = page_batch(1)
    ids, pad, clen = context(pages, DT.Span(5, 13))
    kv = BW.context_cache(base, ids, pad)
    hole = torch.randint(0, 250, (1, 8), generator=torch.Generator().manual_seed(4))
    h = EE.hole_pass(base, kv, clen, ~pad, hole)
    ref = base(input_ids=torch.cat([ids, hole], 1)).last_hidden_state
    assert torch.allclose(h, ref[:, ids.shape[1]:], atol=1e-5)
    assert kv.get_seq_length() == ids.shape[1], "the cache must be cropped back after the pass"


def test_the_walk_hands_nothing_inside_the_hole():
    """Catches: the walk reading the codebook's codes inside the hole, or a dropped level slipping into the sum."""
    w = ragged()
    force(w["head"], 3)
    out = EE.walk(w["base"], w["head"], w["readout"], w["codec"].vq, w["kv"], w["clen"], w["valid"], w["a"], w["b"],
                  w["teacher"], LEVELS, WRITTEN)
    three = torch.full((2, 11), 3)
    both = written(written(w["teacher"], w["tab"], torch.full((2, 3), 3), 1), w["tab"], three, 3)     # code 3 at levels 1 and 3
    for k in WRITTEN:
        assert (out["codes"][k][out["valid"][k]] == 3).all() and not out["codes"][k].requires_grad
        assert torch.equal(out["targets"][k][out["valid"][k]], w["teacher"][k - 1].gather(1, w["tab"][k][0])[out["valid"][k]])
    assert out["units"] == {1: 6, 3: 19}, "level 1: 3 units touch each hole (the hole's last token belongs to no further unit); level 3: 8 and 11 tokens"
    for i, (x, y) in enumerate(HOLES):
        answer = read_hole(w, both, i, 3)
        assert torch.equal(out["tokens"][i, :y - x], answer[:y - x]), "the answer is the readout of the model's own codes"
        assert (out["tokens"][i, y - x:] == out["tokens"][i, y - x - 1]).all(), "a padded hole token repeats the last real one"
    whole = TG.codes_to_z_q(w["codec"].vq, w["teacher"], LEVELS)
    dropped, _ = w["codec"].vq.get_next_autoregressive_input(1, torch.zeros_like(whole), w["codec"].vq.embeddings[1](w["teacher"][1]))
    assert torch.allclose(whole - EE.latent_of(w["teacher"], w["codec"].vq, WRITTEN), dropped, atol=1e-6)
    assert not torch.equal(out["tokens"][0, :8], read_hole(w, w["teacher"], 0, 48)[:8]), "not the codebook's reading"


def test_a_level_reads_the_text_its_own_lower_levels_write():
    """Catches: a level read over the codebook's codes or over the true text instead of over what the model itself
    wrote below it (help by the back door), or over the other sample's hole."""
    w = ragged()
    texts = {}
    for code in (3, 5):
        force(w["head"], code)
        out = EE.walk(w["base"], w["head"], w["readout"], w["codec"].vq, w["kv"], w["clen"], w["valid"], w["a"], w["b"],
                      w["teacher"], LEVELS, WRITTEN, upto=3)
        for i, (x, y) in enumerate(HOLES):
            assert torch.equal(out["text"][1][i, :y - x], read_hole(w, own_codes(w, out, 1), i, 1)[:y - x])
        texts[code] = out["text"][1]
    assert not torch.equal(texts[3][:, :8], texts[5][:, :8]), "level 3 must read what level 1 wrote"
    assert not torch.equal(texts[3][0, :8], texts[3][1, :8]) or torch.equal(w["pages"][0], w["pages"][1])


def test_the_lesson_keeps_a_gradient_at_its_level_only(monkeypatch):
    """Catches: a gradient through the walk below the taught level (the model taught to trust its own guesses as if
    they were right), a unit of the padding scored, or no gradient at all."""
    w = ragged()
    seen = []
    real = EE.hole_pass
    monkeypatch.setattr(EE, "hole_pass", lambda *args, **kw: (seen.append(torch.is_grad_enabled()), real(*args, **kw))[1])
    loss, out = EE.lesson(w["base"], w["head"], w["readout"], w["codec"].vq, w["kv"], w["clen"], w["valid"], w["a"], w["b"],
                          w["teacher"], LEVELS, 3, WRITTEN)
    loss.backward()
    assert seen == [False, True], "one pass without a gradient (level 1), one with (level 3)"
    rows3 = w["tab"][3][2].unsqueeze(-1).expand(-1, -1, H)
    with torch.no_grad():
        h = real(w["base"], w["kv"], w["clen"], w["valid"], out["text"][1])
    assert torch.equal(out["scores"], w["head"](h.gather(1, rows3), 2)), "the head reads each unit's own last token"
    assert w["head"].w.weight.grad is not None and torch.isfinite(w["head"].w.weight.grad).all()
    assert all(p.grad is None for p in w["base"].parameters()), "the body is frozen"
    assert out["scores"].shape == (2, 11, V) and set(out["codes"]) == set(WRITTEN) and out["units"] == {1: 6, 3: 19}
    right, units = EE.hits(out, 3)
    assert units == 19 and 0 <= right <= 19
    with pytest.raises(ValueError):
        EE.lesson(w["base"], w["head"], w["readout"], w["codec"].vq, w["kv"], w["clen"], w["valid"], w["a"], w["b"],
                  w["teacher"], LEVELS, 2, WRITTEN)               # level 2 is dropped: it cannot be taught


def test_the_reading_after_a_level_counts_the_hole_only():
    """Catches: the reading after a level counted over the whole frame or over a padded token, or taken on another
    code list than the walk's own; and a loss that scores a padded unit."""
    w = ragged()
    truth = torch.stack([torch.nn.functional.pad(w["pages"][0][5:13], (0, 3)), w["pages"][1][9:20]])
    out = EE.walk(w["base"], w["head"], w["readout"], w["codec"].vq, w["kv"], w["clen"], w["valid"], w["a"], w["b"],
                  w["teacher"], LEVELS, WRITTEN, truth=truth)
    for k in WRITTEN:
        codes = own_codes(w, out, k)
        for i, (x, y) in enumerate(HOLES):
            want = (read_hole(w, codes, i, k)[:y - x] == w["pages"][i, x:y]).float().mean()
            assert torch.allclose(out["read"][k][i], want)
    assert torch.equal(out["tokens"], out["text"][WRITTEN[-1]])
    loss, taught = EE.lesson(w["base"], w["head"], w["readout"], w["codec"].vq, w["kv"], w["clen"], w["valid"], w["a"], w["b"],
                             w["teacher"], LEVELS, 3, WRITTEN)
    by_hand = torch.nn.functional.cross_entropy(taught["scores"].float()[taught["valid"][3]], taught["targets"][3][taught["valid"][3]])
    assert torch.allclose(loss, by_hand) and loss.ndim == 0


def test_the_blind_guess_writes_the_most_frequent_code():
    """Catches: a blind head that still reads its input (a weight left on), or a bias off the frequencies."""
    w = ragged()
    EE.blind_head(w["head"], w["idx"], LEVELS)
    top = P1.majority_codes(w["idx"], LEVELS, V)
    assert float(w["head"].w.weight.abs().sum()) == 0.0
    for k in range(len(LEVELS)):
        assert (w["head"](torch.randn(3, 5, H), k).argmax(-1) == int(top[k])).all()


def test_answer_marks():
    """Catches: a hole called exact with a wrong token in it, a longest right start that jumps over a wrong token,
    or a padded token counted as right or wrong."""
    truth = torch.tensor([[1, 2, 3, 4], [1, 2, 3, 4], [1, 1, 9, 9]])
    toks = torch.tensor([[1, 2, 9, 4], [1, 2, 3, 4], [1, 1, 0, 0]])
    in_hole = torch.tensor([[True, True, True, True], [True, True, True, True], [True, True, False, False]])
    m = EE.answer_marks(toks, truth, in_hole)
    assert m["tokens_right"].tolist() == [0.75, 1.0, 1.0]
    assert m["exact"].tolist() == [False, True, True]
    assert m["right_start"].tolist() == [2, 4, 2]
    whole = EE.answer_marks(toks[:1], truth[:1])
    assert whole["tokens_right"].tolist() == [0.75] and whole["exact"].tolist() == [False]


def test_the_watched_table_and_the_written_levels():
    """Catches: a watched percent over the padded units, a reading averaged over nothing, and a written set that is
    not rising or falls outside the codebook."""
    assert EE.parse_written("1,25-40") == EE.WRITTEN == (1,) + tuple(range(25, 41))
    assert EE.parse_written("1") == (1,)
    for bad in ("", "3,1", "0,2", "2,2", "1,49"):
        with pytest.raises(ValueError):
            EE.check_written(EE.parse_written(bad), 48)
    acc = {}
    out = {"codes": {3: torch.tensor([[1, 2, 9], [1, 1, 1]])}, "targets": {3: torch.tensor([[1, 0, 9], [1, 1, 0]])},
           "valid": {3: torch.tensor([[True, True, False], [True, True, True]])},
           "read": {3: torch.tensor([0.5, 0.25])}}
    EE.watched_add(acc, out)
    EE.watched_add(acc, out)
    t = EE.watched_table(acc, [9.0, 9.0, 0.5], 4)
    assert t["levels"] == [3] and t["codes_right_pct"] == [60.0] and t["units"] == [10]     # 1 of 2, then 2 of 3, twice
    assert t["floor_pct"] == [0.5] and t["read_after_pct"] == [37.5] and t["judged"] == 4


def test_the_floor_of_holes_of_any_size():
    """Catches: a frequency floor that counts a padded unit, or that differs from the ladder's own on equal holes."""
    w = ragged()
    top = P1.majority_codes(w["idx"], LEVELS, V)
    same = EE.unit_tables(LEVELS, torch.tensor([5, 5]), torch.tensor([13, 13]))
    want = P1.floor_level({}, w["teacher"], [P1.unit_rows(L, PAGE, DT.Span(5, 13)) for L in LEVELS], top)
    assert EE.floors(same, w["teacher"], top, LEVELS) == want
    rag = EE.floors(w["tab"], w["teacher"], top, LEVELS)
    units, valid_u, _ = w["tab"][3]
    hand = 100.0 * float(((w["teacher"][2].gather(1, units) == int(top[2])) & valid_u).sum() / valid_u.sum())
    assert rag[2] == pytest.approx(hand, abs=0.01) and len(rag) == 3
    units1, valid1, rows1 = w["tab"][1]
    assert units1.tolist() == [[1, 2, 3], [2, 3, 4]] and valid1.sum(1).tolist() == [3, 3]
    assert rows1.tolist() == [[2, 6, 7], [2, 6, 10]]            # each unit's last token in the hole, counted from its start


def test_the_verdict_reads_the_rule():
    """Catches: a right answer read without the blind guess's beside it, a reading that fires on a mean instead of a
    bound, or with a sketch level under its floor."""
    lines = {"blind_guess": {"low": 1.0, "mean": 2.0, "high": 3.0}, "blind_holes_exact": 0}
    watched = {"levels": [1, 25, 32], "codes_right_pct": [100.0, 9.0, 3.0], "floor_pct": [100.0, 0.15, 1.28]}
    ok = {"tokens_right": {"low": 4.0, "mean": 5.0, "high": 6.0}, "holes_exact": 1}
    assert ET.verdict(ok, watched, lines) == list(ET.READINGS)
    assert ET.verdict({**ok, "holes_exact": 0}, watched, lines) == list(ET.READINGS[:2])
    assert ET.verdict(ok, watched, {**lines, "blind_holes_exact": 1}) == list(ET.READINGS[:2])
    touching = {"tokens_right": {"low": 3.0, "mean": 5.0, "high": 6.0}, "holes_exact": 0}
    assert ET.verdict(touching, watched, lines) == [ET.READINGS[1]]
    under = {**watched, "codes_right_pct": [100.0, 0.1, 3.0]}
    assert ET.verdict(ok, under, lines) == [ET.READINGS[0], ET.READINGS[2]]


def test_the_loss_guard_and_the_dropped_cost():
    """Catches: a run whose loss did not fall read as a lesson; a dropped cost read off the wrong lines."""
    assert ET.loss_fell([{"loss": 9.0}, {"loss": 8.0}]) and not ET.loss_fell([{"loss": 9.0}, {"loss": 8.96}])
    assert not ET.loss_fell([{"loss": 9.0}]) and not ET.loss_fell([])
    lines = {"blind_guess": {"mean": 2.0}, "ceiling": {"mean": 98.0}, "codebook_own": {"mean": 99.2}}
    assert ET.dropped_cost(lines) == pytest.approx(1.2)
    assert ET.refuse_dropped_cost(lines, 1.5) is None
    with pytest.raises(SystemExit):
        ET.refuse_dropped_cost(lines, 1.0)


def tiny_parts(w: dict, dev=None):
    """The tiny world's body and pages, as a run on it takes them; on `dev` when one is given (the card too)."""
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=257, hidden_size=H, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, intermediate_size=64, max_position_embeddings=512, rope_theta=10000.0)
    dev = torch.device(dev or "cpu")
    cpu = torch.device("cpu")
    bank = P1.encode_bank(w["rel"], np.asarray(w["pages"], dtype=np.int64), cpu, False).to(dev)
    jbank = P1.encode_bank(w["rel"], np.asarray(w["judge_pages"], dtype=np.int64), cpu, False).to(dev)
    w["rel"].model.to(dev)
    world = ET.Pages(w["pages"], bank, w["judge_pages"], jbank, ["python"] * len(w["judge_pages"]), bank, MARKERS, LEVELS, V, PAGE)
    return Body(Qwen2ForCausalLM(cfg).eval().to(dev)), world


def tiny_run(w: dict, argv: list):
    """One whole run on the tiny world."""
    body, world = tiny_parts(w)
    return ET.run(ET.build_parser().parse_args(argv), body=body, release=w["rel"], pages=world, pool=w["pool"], page_len=PAGE)


def test_the_overfit_check_teaches_only_the_first_k_lessons_again_and_again(tmp_path):
    """--pool-k K: only the first K lessons of the pool's order are taught, again and again. The check it serves: can
    this road learn at all (the loss on K lessons must fall to near nothing). Catches: a flag that changes nothing."""
    w = tiny_world(tmp_path / "w", n_each=4, n_judge=1)
    whole, few = tmp_path / "whole", tmp_path / "few"
    tiny_run(w, ["--out", str(whole), *RUN_ARGS])
    tiny_run(w, ["--out", str(few), "--pool-k", "3", *RUN_ARGS])
    rows_whole = [json.loads(x) for x in (whole / "rows.jsonl").read_text().splitlines()]
    rows_few = [json.loads(x) for x in (few / "rows.jsonl").read_text().splitlines()]
    assert all(r["lessons"] == 3 for r in rows_few), "three lessons, and no other"
    assert rows_whole[-1]["lessons"] > 3 and rows_whole[-1]["lessons"] > rows_whole[0]["lessons"], "the whole pool: lesson after lesson"
    with pytest.raises(ValueError, match="pool-k"):
        tiny_run(w, ["--out", str(tmp_path / "bad"), "--pool-k", "-1", *RUN_ARGS])


def test_mlflow_gets_every_exam_and_every_row_as_the_run_goes(tmp_path, monkeypatch):
    """The owner's rule: a long run is tracked live. MLflow gets each exam at its own step (the judge holes' tokens
    right and holes exact, and the exam lessons') and each row's training loss. Before this it sent three numbers
    when the run ended. Catches: logging only at the end; a test that writes into the repo's own store."""
    pytest.importorskip("mlflow")
    monkeypatch.setattr(ET, "MLFLOW_DB", tmp_path / "mlflow.db")
    monkeypatch.setattr(ET, "EXPERIMENT", "e2e.test")
    w = tiny_world(tmp_path / "w", n_each=4, n_judge=1)
    out = tmp_path / "run"
    tiny_run(w, ["--out", str(out), "--mlflow", *RUN_ARGS])
    from mlflow.tracking import MlflowClient
    client = MlflowClient(tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}")
    rid = json.loads((out / "mlflow_run.json").read_text())["run_id"]
    history = {k: {m.step: m.value for m in client.get_metric_history(rid, k)}
               for k in ("judge_tokens_right", "judge_holes_exact", "examA_tokens_right", "train_loss")}
    assert sorted(history["judge_tokens_right"]) == [0, 6], "the exam before the first lesson and the final one, each at its step"
    assert sorted(history["train_loss"]) == [2, 4, 6], "every row at its own step"
    assert sorted(history["judge_holes_exact"]) == [0, 6] and sorted(history["examA_tokens_right"]) == [0, 6]
    assert history["judge_holes_exact"][0] == 0
    assert client.get_run(rid).info.status == "FINISHED"
    kept = {f.path for f in client.list_artifacts(rid)}
    assert kept >= {"summary.json", "exam_final.json", "examples.txt", "rows.jsonl", "exams.jsonl"}, kept


def test_smoke_shrinks_the_pool_before_anything_is_built(tmp_path, monkeypatch):
    """Catches: the smoke's small pool applied only inside the run, after the entry point has built the full one
    (seen on the card 12 Dec 14:13: a 'smoke' built and kept the 1,500-a-form pool), or its learning rates scaled
    twice."""
    seen: dict = {}

    def load_pages(a, *x):
        seen["pool"] = (int(a.n_each), int(a.n_judge))
        return "pages"

    def run(a, **kw):
        seen["run"] = (int(a.steps), int(a.n_each), round(float(a.lr) / LR[0], 6), round(float(a.new_lr) / LR[1], 6))
        return {"step": 0}
    LR = (ET.build_parser().parse_args(["--out", str(tmp_path / "s")]).lr, ET.build_parser().parse_args(["--out", str(tmp_path / "s")]).new_lr)
    monkeypatch.setattr(ET.R, "load_release", lambda *x, **k: "release")
    monkeypatch.setattr(ET, "load_pages", load_pages)
    monkeypatch.setattr(ET, "load_pool", lambda a, *x: "pool")
    monkeypatch.setattr(ET, "run", run)
    assert ET.main(["--out", str(tmp_path / "smoke"), "--smoke", "--device", "cpu"]) == 0
    assert seen["pool"] == (12, 1), "the pool is built small"
    assert seen["run"] == (12, 12, 10.0, 10.0), "12 steps, and the learning rates scaled once"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no card on this machine")
def test_the_whole_road_runs_on_the_card(tmp_path):
    """Catches: a table the walk gathers with (the units, their rows) built on the processor while the holes sit on
    the card (seen on the card 12 Dec 14:13:28: 'index is on cpu, different from other tensors on cuda:0'), and the
    LoRA's own weights left on the processor after they are injected into a body that sits on the card (seen on the
    card 12 Dec 14:21: 'mat2 is on cpu'). The processor-only tests cannot see either: the whole road must walk on the
    card too, with the LoRA as the card runs it."""
    w = tiny_world(tmp_path / "w", n_each=4, n_judge=1)
    body, world = tiny_parts(w, dev="cuda")
    rest = [x for x in RUN_ARGS if x not in ("--device", "cpu", "--no-lora")]     # with the LoRA, as the card runs
    a = ET.build_parser().parse_args(["--out", str(tmp_path / "card"), "--device", "cuda", *rest])
    final = ET.run(a, body=body, release=w["rel"], pages=world, pool=w["pool"], page_len=PAGE)
    assert final["A"]["answer"]["judged"] > 0 and final["B"]["answer"]["judged"] > 0 and final["step"] == 6
    assert all(q.device.type == "cuda" for q in body.m.parameters()) and world.ref_bank.device.type == "cuda"


def test_the_hole_s_rows_are_the_hole_s_own_tokens():
    """Catches: the hole's tokens read at other rows than their own (the first row everywhere, or one off), a padded
    hole token repeating anything but the hole's last token, a unit read outside the hole or past its end."""
    w = ragged()
    marks = torch.arange(32).view(1, 32, 1).expand(2, 32, 8).clone()
    got = EE.hole_rows(marks, w["a"], w["b"])[:, :, 0]
    assert got.tolist() == [[5, 6, 7, 8, 9, 10, 11, 12, 12, 12, 12], list(range(9, 20))]
    assert EE.in_hole(w["a"], w["b"]).sum(1).tolist() == [8, 11]
    for k in WRITTEN:
        _, valid, rows = EE.unit_tables(LEVELS, w["a"], w["b"])[k]
        for i, (x, y) in enumerate(HOLES):
            mine = [int(r) for r, ok in zip(rows[i], valid[i], strict=True) if ok]
            rest = [int(r) for r, ok in zip(rows[i], valid[i], strict=True) if not ok]
            assert mine == sorted(mine) and all(0 <= r < y - x for r in mine) and mine[-1] == y - x - 1, "in the hole, to its last token"
            assert all(0 <= r < y - x for r in rest), "a padded unit's row stays inside the hole (it is never read)"


def test_hits_count_the_model_s_own_codes_that_equal_the_codebook_s():
    """Catches: hits counted for every unit (the codebook's codes against themselves) or over the padding."""
    out = {"codes": {2: torch.tensor([[3, 1, 2, 0]])}, "targets": {2: torch.tensor([[3, 0, 2, 0]])},
           "valid": {2: torch.tensor([[True, True, True, False]])}}
    assert EE.hits(out, 2) == (2, 3)


def test_a_right_answer_reads_one_hundred_and_nothing_less_is_exact():
    """The judge's reading on answers made to order. Catches: a reading after a level that counts a padded token
    (the truth itself would then read 8 of 11), an exact read from a part of the hole, a start that jumps a wrong
    token."""
    w = ragged()
    truth = torch.stack([torch.nn.functional.pad(w["pages"][0][5:13], (0, 3)), w["pages"][1][9:20]])
    real = EE.in_hole(w["a"], w["b"])
    assert not (truth == 250).any() and real.sum(1).tolist() == [8, 11]
    right = truth.masked_fill(~real, 250)                              # the truth, something else where the hole is padded
    late = right.clone()
    late[0, 7] = 250                                                    # sample 0's last real token wrong
    first = right.clone()
    first[1, 0] = 250                                                   # sample 1's first token wrong
    for text, share, exact, start in ((right, [1.0, 1.0], [True, True], [8, 11]), (late, [0.875, 1.0], [False, True], [7, 11]),
                                      (first, [1.0, 10 / 11], [True, False], [8, 0])):
        m = EE.answer_marks(text, truth, real)
        assert m["tokens_right"].tolist() == pytest.approx(share) and m["exact"].tolist() == exact and m["right_start"].tolist() == start
    out = EE.walk(w["base"], w["head"], lambda z: right, w["codec"].vq, w["kv"], w["clen"], w["valid"], w["a"], w["b"],
                  w["teacher"], LEVELS, WRITTEN, truth=truth)
    assert all(out["read"][k].tolist() == [1.0, 1.0] for k in WRITTEN), "a right answer reads 100 after every level"


def test_the_truth_of_a_hole_is_the_hole_and_nothing_else(tmp_path):
    """Catches: the truth of a hole read from the frame's start, or padded with a token the answer may hold."""
    w = tiny_world(tmp_path / "w", n_each=4, n_judge=1)
    inside = [it for it in w["train"] + w["judge"] if it.span[0] > 0]
    assert inside, "this world has holes that do not start the frame (F1 and F2)"
    for it in w["train"] + w["judge"]:
        t = ET.truth_of([it])
        a, b = int(it.span[0]), int(it.span[1])
        assert t.shape == (1, it.hole) and t[0].tolist() == [int(x) for x in it.page[a:b]]
    mixed = ET.truth_of([inside[0], w["train"][0]])
    longest = max(inside[0].hole, w["train"][0].hole)
    assert mixed.shape == (2, longest) and (mixed == -1).sum().item() == longest - inside[0].hole + longest - w["train"][0].hole


def test_the_page_world_keeps_the_judge_hole_and_the_reference_pages(tmp_path):
    """Catches: exam B's hole moved on a real page; a reference page also set to judge; the pool kept without the
    language of each of its pages; an eval page left in the pool (A25)."""
    rel = tiny_world(tmp_path / "w")["rel"]
    a = ET.build_parser().parse_args(["--out", str(tmp_path / "pw"), "--device", "cpu"])
    pool, ev = tiny_pages(6), tiny_pages(6, "g")
    langs = ["python"] * 2 + ["c"] * 2 + ["rust"] * 2
    bank = torch.arange(12 * 3, dtype=torch.int32).reshape(12, 3) + 1
    world = ET.page_world(a, rel, MARKERS, pool, ["python", "c", "rust"] * 2, ev, langs, bank, per_lang=2, ref=1, page_len=PAGE)
    assert world.hole == ET.judge_hole(PAGE) == DT.Span(12, 20) and world.pool_langs == ["python", "c", "rust"] * 2
    assert world.judge_langs == ["python", "c", "rust"] and len(world.ref_bank) == 3 and len(world.bank_judge) == 3
    assert torch.equal(world.bank_judge[0], bank[6 + 1]) and torch.equal(world.bank_pool[-1], bank[5]) and world.page_len == PAGE
    with pytest.raises(ValueError, match="eval page"):
        ET.page_world(a, rel, MARKERS, ev, ["python"] * 6, ev, langs, bank, per_lang=2, ref=1, page_len=PAGE)


def test_the_rows_say_what_was_taught_and_how_far_the_weights_moved(tmp_path):
    """Catches: a taught level that never changes with the step, a lesson that moves no weight (nothing is learned),
    a final exam that is an old one, two exams sharing one frequency floor."""
    w = tiny_world(tmp_path / "w", n_each=4, n_judge=1)
    out = tmp_path / "run"
    final = tiny_run(w, ["--out", str(out), *RUN_ARGS])
    rows = [json.loads(x) for x in (out / "rows.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == [2, 4, 6] and [r["level"] for r in rows] == [3, 3, 3], "the level cycles with the step"
    assert all(r["moved"] > 0 for r in rows), "every row's weights moved from the start"
    assert all(r["loss_steps"] == 2 for r in rows), "a row's loss is the mean of the steps since the row before, every level"
    assert any(r["loss"] != r["step_loss"] for r in rows), "not one step's own loss (a few lessons at one level is noise)"
    assert final["step"] == final["taken_at"] == 6
    assert final["A"]["floor"] != final["B"]["floor"] and len(final["B"]["floor"]) == len(LEVELS), "each exam its own floor"
    odd = tiny_run(w, ["--out", str(tmp_path / "odd"), "--steps", "5", "--row-every", "1", "--judge-every", "3", "--written", "1,3",
                       "--device", "cpu", "--no-lora", "--markers", TOKENIZER_IDS, "--pages", "2", "--warmup", "0",
                       "--loss-fall", "-1000", "--drop-cost-max", "100", "--examples", "0", "--budget-minutes", "0"])
    steps = [json.loads(x)["step"] for x in (tmp_path / "odd" / "exams.jsonl").read_text().splitlines()]
    assert odd["step"] == 5 and odd["taken_at"] == 5 and steps == [0, 3, 5], "the final exam is taken at the last step"


def test_the_pool_loader_gives_each_page_its_language(tmp_path, monkeypatch):
    """The card script's own loader (not the tests' world): every page lesson carries the language of its page.
    Catches: pages handed to the feed under the store's name, where F2 finds no function (12 Dec 13:32, real data)."""
    w = tiny_world(tmp_path / "w", n_each=2)
    w["rel"].tokenizer = CHAR
    body, world = tiny_parts(w)
    world.pool_langs = ["python"] * len(world.pool)
    del body                                                               # the loader keeps the body out of this
    monkeypatch.setattr(ET.EP, "EditRows", functools.partial(ET.EP.EditRows, repositories=REPOS))
    monkeypatch.setattr(ET, "FRAME", PAGE)                                    # the loader pads to the page it is given
    a = ET.build_parser().parse_args(["--out", str(tmp_path / "load"), "--n-each", "2", "--n-judge", "1", "--device", "cpu",
                                      "--cache", str(tmp_path / "cache")])
    a.edits, a.max_hole = str(w["root"]), PAGE                                # the tiny store, laid out as the feed's tests shape it
    pool = ET.load_pool(a, w["rel"], MARKERS, world)
    forms = Counter(it.form for it in pool.train)
    assert forms["F2"] == 2 and forms["F1"] == 2, f"{dict(forms)}"
    assert all(it.lang == "python" and it.bank == "pool" for it in pool.train if it.form in ("F1", "F2"))
    assert ET.load_pool(a, w["rel"], MARKERS, world).counts() == pool.counts(), "kept under the cache, read back the same"


def test_a_hung_nvidia_smi_never_stops_the_lessons(monkeypatch):
    """Catches: the card's reading waited for with no end (it hung 45 s once under the tests, 12 Dec 13:03)."""
    monkeypatch.setattr(ET.PT, "gpu_state", lambda: time.sleep(30))
    assert ET.gpu_state.__defaults__ == (3.0,), "on the card the reading is waited for three seconds, no longer"
    t = time.time()
    assert ET.gpu_state(wait=0.5) == {"gpu_mib": None, "gpu_c": None} and 0.5 <= time.time() - t < 2.0
    monkeypatch.setattr(ET.PT, "gpu_state", lambda: {"gpu_mib": 1021, "gpu_c": 39})
    assert ET.gpu_state() == {"gpu_mib": 1021, "gpu_c": 39}


def test_a_lesson_scores_its_own_frame_s_codes(tmp_path):
    """Catches: a lesson scored against the codebook's codes of another frame (the target would be another lesson's)."""
    w = tiny_world(tmp_path / "w", n_each=4, n_judge=1)
    w["rel"].tokenizer = CHAR
    body, world = tiny_parts(w)
    S = ET.E2E(ET.build_parser().parse_args(["--out", str(tmp_path / "s"), "--written", "1,3", "--device", "cpu", "--no-lora",
                                             "--markers", TOKENIZER_IDS]), body=body, release=w["rel"], pages=world, pool=w["pool"], page_len=PAGE)
    for i in (0, 5, 9, 12):
        loss, out = S.lesson(i, 3)
        item = w["pool"].train[i]
        units = EE.unit_tables(LEVELS, torch.tensor([item.span[0]]), torch.tensor([item.span[1]]))[3][0]
        want = TG.split_codes(w["pool"].codes[[i]].long(), LEVELS)[2][0][units[0]]
        assert torch.equal(out["targets"][3][0], want) and torch.isfinite(loss)


RUN_ARGS = ["--steps", "6", "--pages", "2", "--written", "1,3", "--device", "cpu", "--no-lora", "--markers", TOKENIZER_IDS,   # -1000: a toy world's loss need not fall in six steps
            "--row-every", "2", "--judge-every", "6", "--warmup", "0", "--loss-fall", "-1000", "--drop-cost-max", "100",
            "--examples", "1", "--budget-minutes", "0"]


def test_the_trainer_runs_end_to_end(tmp_path):
    """Catches: the command-line path breaking (the pool's lessons, padded contexts, the two exams, the files) while
    the unit tests stay green; a second run writing over a finished record."""
    w = tiny_world(tmp_path / "w", n_each=6, n_judge=1)
    w["rel"].tokenizer = CHAR
    out = tmp_path / "run"
    final = tiny_run(w, ["--out", str(out), *RUN_ARGS])
    for name in ("rows.jsonl", "exams.jsonl", "summary.json", "exam_final.json", "model.pt", "args.json", "examples.txt"):
        assert (out / name).exists(), name
    s = json.loads((out / "summary.json").read_text())
    rows = [json.loads(line) for line in (out / "rows.jsonl").read_text().splitlines()]
    exams = [json.loads(line) for line in (out / "exams.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == [2, 4, 6] and [e["step"] for e in exams] == [0, 6]
    assert all(np.isfinite(r["loss"]) and r["units"] > 0 for r in rows) and rows[0]["units"] == sum(r["units"] for r in rows if r["step"] <= 2)
    assert s["steps_run"] == 6 and s["written"] == [1, 3] and s["lessons"]["forms"]["F1"] == 6
    for name, judged in (("A", len(w["judge"])), ("B", len(w["judge_pages"]))):
        ans, lines = final[name]["answer"], final[name]["lines"]
        assert ans["judged"] == judged and 0 <= ans["p_right"] <= 1 and ans["p_right"] == ans["holes_exact"] / judged
        assert 0.0 <= ans["tokens_right"]["mean"] <= 100.0 and ans["tokens_right"]["n"] == judged
        assert final[name]["watched"]["levels"] == [1, 3] and len(final[name]["watched"]["floor_pct"]) == 2
        assert set(lines) == {"blind_guess", "blind_holes_exact", "blind_is_blind", "ceiling", "codebook_own", "writer_of_record_given_1_to_27"}
        assert lines["blind_is_blind"] is True
        assert set(final[name]["verdict"]) <= set(ET.READINGS)
    assert final["B"]["answer"]["hole_len"] == {"min": 8, "median": 8, "max": 8}      # the judge's hole of a 32-token page: 12 to 20
    assert set(final["A"]["answer"]["by_form"]) == {"F2", "F3", "F4"} and set(final["A"]["answer"]["by_lang"]) == set(FT_LANGS)
    assert final["B"]["answer"]["by_form"] == {} and final["A"]["answer"]["hole_len"]["max"] > final["A"]["answer"]["hole_len"]["min"] >= 5
    assert set(s["lessons"]["forms"]) == {"F1", "F2", "F3", "F4"} and "P(right answer)" in ET.judge_line(final, 0.0)
    quiet = {**final, "A": {**final["A"], "verdict": []}}
    assert "a right answer" not in ET.judge_line(quiet, 0.0) and "reading []" in ET.judge_line(quiet, 0.0)
    text = (out / "examples.txt").read_text()
    assert text.count("--- THE TRUTH") == 1 and "--- THE ANSWER" in text and "INSTRUCTION: " in text
    taught = [f for r in rows for f, n in r["forms"].items() for _ in range(n)]
    assert set(taught) == {"F1", "F2", "F3", "F4"} and len(taught) == 12, "the pool's order is walked, not one lesson again"
    with pytest.raises(SystemExit):
        tiny_run(w, ["--out", str(out), *RUN_ARGS])
    with pytest.raises(SystemExit, match="did not fall"):                        # a run that taught nothing is no reading
        tiny_run(w, ["--out", str(tmp_path / "flat"), *[x for x in RUN_ARGS if x not in ("--loss-fall", "-1000")], "--loss-fall", "100000"])
    kept = tmp_path / "flat"
    assert (kept / "exam_final.json").exists() and (kept / "examples.txt").exists(), "the final exam is kept, whatever the loss did"
    assert not (kept / "summary.json").exists() and not (kept / "model.pt").exists(), "and nothing of it counts as a reading"


def test_the_smoke_flag_is_a_whole_run_in_twelve_steps(tmp_path):
    """Catches: a smoke that skips the exam or the lines (a smoke must run the whole road once)."""
    w = tiny_world(tmp_path / "w", n_each=4, n_judge=1)
    final = tiny_run(w, ["--out", str(tmp_path / "smoke"), "--smoke", "--written", "1,3", "--device", "cpu", "--no-lora",
                         "--markers", TOKENIZER_IDS, "--loss-fall", "-1000", "--drop-cost-max", "100"])
    s = json.loads((tmp_path / "smoke" / "summary.json").read_text())
    assert s["steps_run"] == 12 and final["step"] == 12 and final["A"]["answer"]["judged"] > 0
    assert final["B"]["answer"]["judged"] > 0 and s["pace_s_per_step"] is not None and s["pace_s_per_step"] > 0


def test_a_judge_lesson_in_the_pool_stops_the_run_before_any_lesson(tmp_path):
    """Catches: the rule A25 not holding for lessons: an exam row taught makes every exam number worthless."""
    w = tiny_world(tmp_path / "w", n_each=4, n_judge=1)
    p = w["pool"]
    w["pool"] = ET.EP.Pool(p.train + [p.judge[0]], torch.cat([p.codes, p.judge_codes[:1]]), p.judge, p.judge_codes, p.meta)
    with pytest.raises(SystemExit, match="exam"):
        tiny_run(w, ["--out", str(tmp_path / "leak"), *RUN_ARGS])
    assert not (tmp_path / "leak" / "rows.jsonl").read_text().strip()
    other = dataclasses.replace(p.judge[0], rid="pages|stack|judge/1|0")     # the same judge page under another id
    leaky = ET.EP.Pool(p.train + [other], torch.cat([p.codes, p.judge_codes[:1]]), p.judge, p.judge_codes, p.meta)
    with pytest.raises(SystemExit, match="exam"):
        EP.guard_apart(leaky)


def test_the_budget_cuts_the_steps_once_the_pace_is_measured(tmp_path, monkeypatch):
    """Catches: a time budget that never cuts (a run over its hours), or one that cuts before the pace is known."""
    assert ET.cut_steps(0.5, 1.0, 100) == 100 and ET.cut_steps(0.5, 0.5, 100) == 60 and ET.cut_steps(0.5, 0.0, 100) == 100
    w = tiny_world(tmp_path / "w", n_each=4, n_judge=1)
    monkeypatch.setattr(ET, "cut_steps", lambda pace, minutes, planned: 4)
    final = tiny_run(w, ["--out", str(tmp_path / "cut"), "--steps", "12", "--written", "1,3", "--device", "cpu", "--no-lora",
                         "--markers", TOKENIZER_IDS, "--row-every", "1", "--judge-every", "6", "--warmup", "0", "--loss-fall", "-1000",
                         "--drop-cost-max", "100", "--budget-minutes", "1", "--examples", "0"])
    assert final["step"] == 4


def test_exam_b_is_the_judge_hole_in_the_judge_pages():
    """Catches: exam B walked with another hole than the judge's, without the page's context, or as a pool lesson."""
    pages = page_batch(3, seed=9).numpy()
    hole = ET.judge_hole(1024)
    assert hole == DT.Span(384, 640) and ET.judge_hole(32) == DT.Span(12, 20)      # the record's own hole, and the tests' page
    items = ET.plain_lessons(pages, ["python", "c", "rust"], hole, MARKERS)
    assert [it.hole for it in items] == [256, 256, 256] and [it.span for it in items] == [(384, 640)] * 3
    assert [it.lang for it in items] == ["python", "c", "rust"] and [it.page_no for it in items] == [0, 1, 2]
    assert all(np.array_equal(it.ctx, DT.build_context(pg, "span", MARKERS, span=hole)[0]) for it, pg in zip(items, pages, strict=True))
    assert all(it.judge and it.bank == "judge" and np.array_equal(it.page, pg) for it, pg in zip(items, pages, strict=True))
    with pytest.raises(ValueError):
        ET.markers_of(argparse.Namespace(markers="1,2,3"))
