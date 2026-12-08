"""Tests for scripts/writer_exp/g3_stock_baseline.py: the greedy hole is the model's own greedy continuation
(checked against the library's generator and against a pass a prefix), and the scoring and the summary count
what they say they count."""
import numpy as np
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from scripts.writer_exp import data as DT
from scripts.writer_exp import g3_stock_baseline as G
from test_body_writer import MARKERS, page_batch


def tiny():
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=257, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, intermediate_size=64, max_position_embeddings=512, rope_theta=10000.0)
    return Qwen2ForCausalLM(cfg).eval()


def test_the_greedy_hole_is_the_model_s_own_greedy_continuation():
    """Catches: a step that feeds the wrong token back, drops or repeats the memory, or writes a wrong count."""
    m = tiny()
    ctx = torch.randint(0, 250, (1, 12))
    ours, t_read, t_write = G.greedy_hole(m, ctx, 5)
    theirs = [int(x) for x in m.generate(input_ids=ctx, max_new_tokens=5, do_sample=False)[0, 12:]]
    assert ours == theirs and len(ours) == 5
    assert t_read >= 0.0 and t_write >= 0.0


def test_the_forced_hole_equals_a_pass_on_every_prefix():
    m = tiny()
    ctx = torch.randint(0, 250, (1, 12))
    truth = np.array([7, 8, 9], dtype=np.int64)
    want = []
    for j in range(3):
        ids = torch.cat([ctx, torch.as_tensor(truth[:j])[None]], 1)
        want.append(int(m(input_ids=ids).logits[0, -1].argmax(-1)))
    assert G.forced_hole(m, ctx, truth) == want
    assert len(G.forced_hole(m, ctx, np.array([7], dtype=np.int64))) == 1, "a one-token hole"


def test_score_and_summary_count_what_they_say():
    s = G.score_hole([5, 6, 99, 7, 8], np.array([5, 6, 7, 8, 9]))
    assert (s["hole_tokens"], s["right"], s["wrong"], s["hole_acc"], s["exact"]) == (5, 2, 3, 40.0, False)
    assert G.score_hole([5, 6], np.array([5, 6]))["exact"] is True
    assert G.score_hole([5], np.array([5, 6]))["exact"] is False, "a hole written short is not exact"
    assert G.score_hole([5, 6, 7], np.array([5, 6]))["exact"] is True, "only the hole's own tokens are compared"
    rows = [{"lang": "x", "hole_tokens": 10, "right": 8, "wrong": 2, "hole_acc": 80.0, "exact": False, "read_s": 1.0, "write_s": 2.0, "body_passes": 20},
            {"lang": "x", "hole_tokens": 10, "right": 0, "wrong": 10, "hole_acc": 0.0, "exact": False, "read_s": 1.0, "write_s": 2.0, "body_passes": 20, "elsewhere": 10},
            {"lang": "x", "hole_tokens": 10, "right": 1, "wrong": 9, "hole_acc": 10.0, "exact": False, "read_s": 1.0, "write_s": 2.0, "body_passes": 20, "elsewhere": 9}]
    s = G.summarize(rows)
    assert (s["pages"], s["hole_tokens"], s["tokens_right"], s["token_acc"], s["tokens_wrong"]) == (3, 30, 9, 30.0, 21)
    assert (s["truth_elsewhere"], s["truth_elsewhere_pct"]) == (19, 90.48), "of 21 wrong tokens, 19 live elsewhere on the page"
    assert (s["exact_spans"], s["pages_all_wrong"], s["wrong_a_page_mean"]) == (0, 1, 7.0)
    assert (s["page_acc_mean"], s["page_acc_median"], s["page_acc_p25"], s["page_acc_p75"]) == (30.0, 10.0, 5.0, 45.0)
    assert (s["read_s_mean"], s["write_s_mean"], s["tokens_a_s_write"], s["body_passes"]) == (1.0, 2.0, 5.0, 60)


def test_run_on_a_tiny_body_with_the_page_layout(monkeypatch):
    m = tiny()
    pages = page_batch(3, seed=4).numpy()
    out = G.run(m, pages, ["a", "b", "c"], MARKERS, 12345)
    assert len(out["rows"]) == 3 and out["all"]["pages"] == 3 and out["all"]["body_passes"] == sum(r["body_passes"] for r in out["rows"])
    for i, r in enumerate(out["rows"]):
        span = DT.sample_span(len(pages[i]), DT.seeded_rng(i, 12345))
        assert r["span"] == [span.a, span.b] and r["hole_tokens"] == span.b - span.a and r["body_passes"] == len(pages[i]) + 3   # the page minus the hole plus three markers, then the hole a token a pass
        assert r["hole_tokens"] == r["right"] + r["wrong"] and r["forced"]["hole_tokens"] == r["hole_tokens"]
    assert set(out) >= {"rows", "a", "b", "c", "all"} and all("forced_exact_spans" in out[l] for l in ("a", "b", "c", "all"))
    assert out["a"]["hole_tokens"] == out["rows"][0]["hole_tokens"] and out["all"]["tokens_wrong"] == sum(r["wrong"] for r in out["rows"])
    monkeypatch.setattr(G, "forced_hole", lambda base, ctx, truth: [int(x) for x in truth])     # a forced read that is always right
    out = G.run(m, pages, ["a", "b", "c"], MARKERS, 12345)
    assert out["all"]["forced_token_acc"] == 100.0 and out["all"]["forced_exact_spans"] == 3 and out["c"]["forced_exact_spans"] == 1
    assert out["c"]["forced_token_acc"] == 100.0 and out["c"]["token_acc"] < 100.0, "the forced block and the written block are separate"


def test_truth_elsewhere_counts_the_wrong_tokens_that_live_elsewhere_on_the_page():
    """Catches: counting a token that was right, and looking for the truth inside the hole itself."""
    page = np.array([5, 6, 7, 8, 9, 5, 6, 7], dtype=np.int64)        # the hole is positions 2 to 5: 7, 8, 9, 5
    span = DT.Span(2, 6)
    assert G.truth_elsewhere(page, span, [7, 0, 0, 0]) == 1, "of the three wrong (8, 9, 5) only 5 lives elsewhere"
    assert G.truth_elsewhere(page, span, [0, 0, 0, 0]) == 2, "with all wrong, 7 and 5 live elsewhere, 8 and 9 do not"
    assert G.truth_elsewhere(page, span, [7, 8, 9, 5]) == 0, "nothing wrong, nothing to point at"


def test_the_sweep_makes_a_hole_of_each_size_at_a_seeded_place():
    """Catches: a hole of the wrong length, a hole that eats the page's edge, a place that is not repeatable."""
    sizes = (16, 32, 64, 128, 256)
    rng = DT.seeded_rng(3, 12345)
    spans = [G.fixed_span(1024, s, rng) for s in sizes]
    assert [s.b - s.a for s in spans] == list(sizes)
    assert all(s.a >= 64 and s.b <= 1024 - 64 for s in spans), "true text kept on both sides"
    assert [G.fixed_span(1024, s, DT.seeded_rng(3, 12345)) for s in sizes] != spans, "the sizes draw in turn from one page seed"
    rng2 = DT.seeded_rng(3, 12345)                                         # the page's seed again, drawn in the same order
    again = [G.fixed_span(1024, s, rng2) for s in sizes]
    assert [(s.a, s.b) for s in again] == [(s.a, s.b) for s in spans], "the same page and seed give the same holes"


def test_run_sweeps_every_size_and_blocks_the_summary_by_size():
    m = tiny()
    pages = np.stack([np.tile(page_batch(1, seed=4).numpy()[0], 8), np.tile(page_batch(1, seed=5).numpy()[0], 8)])
    out = G.run(m, pages, ["a", "b"], MARKERS, 12345, [16, 32])
    assert [r["size"] for r in out["rows"]] == [16, 32, 16, 32] and all(r["hole_tokens"] == r["size"] for r in out["rows"])
    assert [r["page"] for r in out["rows"]] == [0, 0, 1, 1]
    assert out["rows"][0]["span"] != out["rows"][2]["span"], "each page draws its own holes"
    assert set(out) == {"rows", "all", "a", "b", "size_16", "size_32", "size_16_a", "size_16_b", "size_32_a", "size_32_b"}, "only the sizes asked for, each also within a language"
    assert out["size_16"]["pages"] == 2 and out["size_16"]["hole_tokens"] == 32 and out["size_32_a"]["pages"] == 1
    assert out["all"]["pages"] == 4 and out["a"]["pages"] == 2 and out["size_16_b"]["hole_tokens"] == 16
