"""Tests for scripts/writer_exp/g0_fim.py: the fill-in-the-middle context is the page's own layout with one
position as the middle, a batched pass with left padding and position ids equals single passes, the scoring
counts fixes and breaks over all wrong and all right tokens, and the whole measurement runs on a tiny body with
the fake codec."""
import argparse
import numpy as np
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from scripts.writer_exp import g0_fim as F
from scripts.writer_exp.body import Body
from test_body_writer import H, MARKERS, PAGE, FakeCodec, FakeRelease, page_batch


def tiny_body(seed=0):
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=257, hidden_size=H, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, intermediate_size=64, max_position_embeddings=512, rope_theta=10000.0)
    return Body(Qwen2ForCausalLM(cfg).eval())


def test_fim_context_is_the_page_layout_with_one_middle():
    page = np.arange(100, 112, dtype=np.int64)
    ctx = F.fim_context(page, 5, MARKERS)
    want = np.concatenate([[250], page[:5], [251], page[6:], [252]])
    assert ctx.tolist() == want.tolist()


def test_batched_pass_equals_single_passes():
    """Catches: left padding without position ids (the padded rows' real tokens sit at shifted positions)."""
    body = tiny_body()
    pages = page_batch(5, seed=3).numpy()
    ctxs = [F.fim_context(pages[b][:18 + 4 * b], 7, MARKERS) for b in range(5)]     # lengths differ: the batch pads
    prop_b, conf_b = F.fim_proposals(body, ctxs, MARKERS.pad, "cpu", batch=5)
    with torch.no_grad():                                       # the reference: one unpadded pass a context
        ref = []
        for c in ctxs:
            h = body.m.base_model(input_ids=torch.as_tensor(c)[None]).last_hidden_state[:, -1]
            lg = body.m.lm_head(h).float()
            top = lg.argmax(-1)
            ref.append((int(top), float(torch.softmax(lg, -1)[0, top[0]])))
    assert [int(x) for x in prop_b] == [r[0] for r in ref]
    assert torch.allclose(conf_b, torch.tensor([r[1] for r in ref]), atol=1e-5)
    assert bool(((conf_b > 0) & (conf_b < 1)).all())


def test_score_counts_fixes_and_breaks_over_all_wrong_and_right():
    wrong = np.array([[True, False, False, True], [False, False, True, False]])
    pred = np.array([[5, 6, 7, 8], [9, 1, 2, 3]])
    truth = np.array([[5, 6, 70, 8], [9, 1, 20, 3]])
    p_own = np.array([[0.2, 0.2, 0.9, 0.9], [0.9, 0.9, 0.2, 0.9]])
    prop = np.array([[5, 60, 7, 8], [9, 1, 20, 3]])          # differs at one right token (col 1) and fixes row 1 col 2
    conf = np.array([[0.9, 0.95, 0.9, 0.9], [0.9, 0.9, 0.4, 0.9]])
    r = F.score(wrong, pred, truth, p_own, prop, conf, tau=0.3, c=0.0)
    assert (r["selected"], r["fixed"], r["broken"], r["net"]) == (2, 1, 1, 0) and r["fix"] == 0.3333 and r["false_fix"] == 0.2
    r2 = F.score(wrong, pred, truth, p_own, prop, conf, tau=0.3, c=0.5)
    assert (r2["selected"], r2["fixed"], r2["broken"]) == (1, 0, 1), "the low-confidence fix is not taken"
    r3 = F.score(wrong, pred, truth, p_own, prop, conf, tau=0.1, c=0.0)
    assert r3["selected"] == 0, "every doubtful position here has doubt 0.2, above tau 0.1: nothing is touched"


def test_run_language_on_the_fake_codec():
    torch.manual_seed(1)
    codec = FakeCodec()
    rel = FakeRelease(codec)
    pages = page_batch(4, seed=9).numpy()
    a = argparse.Namespace(batch=4)
    res = F.run_language(rel, tiny_body(), pages, MARKERS, "cpu", a)
    assert res["pages"] == 4 and res["wrong"] > 0 and len(res["rows"]) == len(F.TAUS) * len(F.CONFS)
    assert 0.0 <= res["oracle_fim_right_at_wrong"] <= 1.0 and 0.0 <= res["tokens_right_before"] <= 100.0
    for r in res["rows"]:
        assert r["fixed"] + r["broken"] <= r["selected"] <= res["doubtful_positions"]
