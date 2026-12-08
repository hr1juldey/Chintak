"""Tests for scripts/writer_exp/g3_stock_baseline.py: the greedy hole is the model's own greedy continuation
(checked against the library's generator and against a pass a prefix), and the scoring and the summary count
what they say they count."""
import numpy as np
import pytest
import re
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from scripts.writer_exp import body as B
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


def test_the_lottery_picks_a_try_without_seeing_the_answer(monkeypatch):
    """Catches: a best-of that needs every try exact, a pick by the lowest confidence, a pick of the try that
    disagrees most, a pick scored against another try, a confidence average over tokens weighted by pages."""
    order = [{"tokens": [7, 8], "logp": -0.1}, {"tokens": [7, 9], "logp": -0.9}, {"tokens": [9, 9], "logp": -0.05},
             {"tokens": [7, 8], "logp": -0.3}]
    calls = []

    def fake(base, ctx, n, temperature, top_p, gen):
        t = order[len(calls)]
        calls.append(1)
        return {**t, "read_s": 0.0, "write_s": 1.0}

    monkeypatch.setattr(G, "_decode", fake)
    out = G.lottery(None, torch.zeros((1, 1), dtype=torch.long), np.array([7, 8], dtype=np.int64), 4, 1.0, 0.9, 0)
    assert (out["best_exact"], out["logp_exact"], out["agree_exact"]) == (True, False, True), \
        "two of four tries exact; the most confident try is the wrong one; agreement keeps an exact one"
    assert (out["best_acc"], out["logp_acc"], out["agree_acc"], out["lottery_s"]) == (100.0, 0.0, 100.0, 4.0)
    tries = [{"logp": -1.0, "tokens": [1, 2, 3]}, {"logp": -0.2, "tokens": [1, 2, 4]}, {"logp": -0.7, "tokens": [1, 2, 4]},
             {"logp": -0.1, "tokens": [9, 9, 9]}]
    assert G.mean_logprob_pick(tries) == 3, "the body was surest of the last try"
    assert G.agreement_pick([t["tokens"] for t in tries]) == 1, "tries 1 and 2 agree with each other fully; the first of them is kept"
    assert G.agreement_pick([[5]]) == 0 and G.agreement_pick([5, 6]) == 0, "one try, or not a list of tries: the first"
    base = {"read_s": 1.0, "write_s": 2.0, "body_passes": 20, "forced": {"right": 0, "exact": False}}
    rows = [{**base, "lang": "x", "hole_tokens": 10, "right": 0, "wrong": 10, "hole_acc": 0.0, "exact": False,
             "best_exact": True, "best_acc": 100.0, "logp_exact": False, "logp_acc": 0.0, "agree_exact": True, "agree_acc": 100.0, "lottery_s": 8.0},
            {**base, "lang": "x", "hole_tokens": 4, "right": 0, "wrong": 4, "hole_acc": 0.0, "exact": True,
             "best_exact": False, "best_acc": 50.0, "logp_exact": False, "logp_acc": 50.0, "agree_exact": False, "agree_acc": 0.0, "lottery_s": 3.0}]
    s = G.finish(rows)
    assert (s["lottery_holes"], s["greedy_exact_pct"], s["best_exact_pct"], s["logp_pick_exact_pct"],
            s["agree_pick_exact_pct"]) == (2, 50.0, 50.0, 0.0, 50.0)
    assert (s["logp_pick_token_acc"], s["agree_pick_token_acc"]) == (round(50.0 * 4 / 14, 3), round(100.0 * 10 / 14, 3)), \
        "tokens, not pages, carry the weight: 10 tokens against 4; the figures are already percentages"
    assert s["agree_pick_token_acc"] <= 100.0, "a share of tokens never passes one hundred"


def test_the_lottery_is_repeatable_and_no_pick_beats_the_best_try():
    """Catches: tries that ignore the seed, a try scored against another try's truth."""
    m = tiny()
    ctx = torch.randint(0, 250, (1, 12))
    truth = np.array([7, 8], dtype=np.int64)
    a = G.lottery(m, ctx, truth, samples=4, temperature=1.0, top_p=0.9, seed=5)
    b = G.lottery(m, ctx, truth, samples=4, temperature=1.0, top_p=0.9, seed=5)
    c = G.lottery(m, ctx, truth, samples=4, temperature=1.0, top_p=0.9, seed=6)
    without_clock = lambda d: {k: v for k, v in d.items() if k != "lottery_s"}
    assert without_clock(a) == without_clock(b), "the same seed gives the same lot"
    assert without_clock(c) == without_clock(G.lottery(m, ctx, truth, samples=4, temperature=1.0, top_p=0.9, seed=6)), \
        "another seed is repeatable too"
    assert a["best_acc"] >= max(a["logp_acc"], a["agree_acc"]), "no judge beats the best try of the lot"
    assert a["best_acc"] <= 100.0 and a["lottery_s"] >= 0.0
    t0 = G._decode(m, ctx, 5, 0.0, 1.0, None)["tokens"]
    assert t0 == G.greedy_hole(m, ctx, 5)[0] and len(G._decode(m, ctx, 5, 1.0, 0.9, torch.Generator().manual_seed(1))["tokens"]) == 5


def test_the_split_counts_name_pieces_and_whitespace_among_the_wrong_tokens():
    """Catches: a split over all hole tokens instead of the wrong ones, a name whose truth is looked for inside
    the hole, keywords counted as names, a share over the wrong tokens instead of the name pieces."""
    word = np.zeros(12, dtype=bool)
    word[[5, 8]] = True                                      # 5 and 8 are name pieces
    space = np.zeros(12, dtype=bool)
    space[9] = True                                          # 9 is whitespace
    page = np.array([5, 6, 7, 8, 9, 5, 6, 7], dtype=np.int64)   # the hole is positions 2 to 5: 7, 8, 9, 5
    span = DT.Span(2, 6)
    assert G.split_wrong(page, span, [7, 0, 0, 0], word, space) == {"wrong_word": 2, "wrong_space": 1, "word_elsewhere": 1}, \
        "the wrong are 8 (a name, not elsewhere), 9 (whitespace) and 5 (a name, elsewhere)"
    assert G.split_wrong(page, span, [7, 8, 9, 5], word, space) == {"wrong_word": 0, "wrong_space": 0, "word_elsewhere": 0}
    assert G.split_wrong(np.array([99, 5], dtype=np.int64), DT.Span(0, 1), [7], word, space)["wrong_word"] == 0, \
        "a token outside the lookup tables (a marker id) is neither a name nor whitespace"
    rows = [{"wrong": 10, "wrong_word": 6, "wrong_space": 3, "word_elsewhere": 3},
            {"wrong": 5, "wrong_word": 0, "wrong_space": 0, "word_elsewhere": 0}]
    s = G.split_summary(rows)
    assert (s["wrong_tokens"], s["wrong_word_pct"], s["wrong_space_pct"], s["word_elsewhere_pct"]) == (15, 40.0, 20.0, 50.0), \
        "6 of 15 wrong tokens are names and 3 whitespace; 3 of the 6 names live elsewhere"
    base = {"lang": "x", "hole_tokens": 10, "right": 5, "wrong": 5, "hole_acc": 50.0, "exact": False, "read_s": 1.0, "write_s": 2.0,
            "body_passes": 20, "forced": {"right": 9, "exact": False}}
    s = G.finish([{**base, "wrong_word": 4, "wrong_space": 1, "word_elsewhere": 2}])
    assert (s["wrong_word_pct"], s["word_elsewhere_pct"]) == (80.0, 50.0), "the split reaches the group summary"


def test_token_classes_on_the_body_s_own_tokenizer():
    """Catches: keywords counted as names, whitespace tokens not seen, digits counted as names."""
    tok = pytest.importorskip("transformers").AutoTokenizer.from_pretrained(B.BODY_NAME)
    word, space = G.token_classes(tok)
    tid = tok.convert_tokens_to_ids
    assert len(word) == len(space) > int(tok.vocab_size), "the lookup covers the marker ids, which sit above the base vocabulary"
    assert word[tid("Ġvalue")] and word[tid("Ġfoo")], "pieces of a name"
    assert not word[tid("Ġdef")] and not word[tid("Ġreturn")], "a keyword is not a name"
    numbers = [i for i, t in enumerate(tok.convert_ids_to_tokens(list(range(int(tok.vocab_size))))) if re.fullmatch(r"Ġ?\d+", t)]
    assert len(numbers) >= 10 and not any(word[i] for i in numbers), "a number is not a name"
    assert space[tid("ĠĠĠĠ")] and space[tid("ĠĠĠĠĠĠĠĠ")], "indentation is whitespace"
    assert not space[tid("Ġvalue")], "a name is not whitespace"
    assert not word[DT.markers_from_tokenizer(tok).prefix], "a marker is not a name"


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
