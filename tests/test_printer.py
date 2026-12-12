"""The printer's pure parts: the paper's corruption, its weights, its head, its loss, its soft walk."""
import pytest
import torch

from scripts.writer_exp import predictor as PD
from scripts.writer_exp import printer as PR


def test_the_corruption_line_has_the_papers_shape_and_mean():
    r = PR.corrupt_rates(48, 0.9, 0.1)
    assert float(r[0]) == pytest.approx(0.9) and float(r[-1]) == pytest.approx(0.1)
    assert abs(float(r.mean()) - 0.5) < 1e-6
    assert bool((r[:-1] > r[1:]).all())                       # it falls at every level


def test_a_replaced_code_is_never_the_true_one_and_the_label_is_kept():
    g = torch.Generator().manual_seed(0)
    codes = torch.zeros(3, 6, dtype=torch.long)
    out = PR.corrupt_codes(codes, [2, 4], 1.0, 1.0, 4, g)
    assert (out != codes).all() and (codes == 0).all() and ((0 <= out) & (out < 4)).all()


def test_zero_corruption_changes_nothing_and_a_seed_repeats():
    g = torch.Generator().manual_seed(1)
    codes = torch.randint(0, 4096, (2, 8), generator=g)
    assert torch.equal(PR.corrupt_codes(codes, [4, 4], 0.0, 0.0, 4096, g), codes)
    a = PR.corrupt_codes(codes, [4, 4], 0.5, 0.5, 4096, torch.Generator().manual_seed(7))
    b = PR.corrupt_codes(codes, [4, 4], 0.5, 0.5, 4096, torch.Generator().manual_seed(7))
    assert torch.equal(a, b)


def test_a_corruption_that_rises_or_leaves_the_unit_is_refused():
    codes = torch.zeros(1, 4, dtype=torch.long)
    with pytest.raises(ValueError, match="corruption"):
        PR.corrupt_codes(codes, [4], 0.2, 0.8, 16, torch.Generator().manual_seed(0))


def test_alpha_zero_gives_every_position_the_same_weight():
    w = PR.unit_weights([2, 4, 4], 0.0)
    assert w == pytest.approx([0.1, 0.1, 0.1])                # ten positions in the page: a tenth each
    assert sum(n * x for n, x in zip([2, 4, 4], w)) == pytest.approx(1.0)


def test_alpha_one_gives_every_level_the_same_weight():
    w = PR.unit_weights([4, 4, 4], 1.0)
    assert [n * x for n, x in zip([4, 4, 4], w)] == pytest.approx([1 / 3, 1 / 3, 1 / 3])


def test_the_weight_rule_is_the_papers_equation_ten():
    lengths, alpha = [3, 5, 8], 0.3
    den = sum(float(n) ** (1 - alpha) for n in lengths)       # the paper, line 611: w_k = l_k^-a / sum l_j^(1-a)
    assert PR.unit_weights(lengths, alpha) == pytest.approx([float(n) ** (-alpha) / den for n in lengths])
    with pytest.raises(ValueError, match="alpha"):
        PR.unit_weights(lengths, 1.5)


def _tiny(dropout=0.0):
    torch.manual_seed(0)
    tabs = torch.randn(3, 20, 8) * 0.1
    return PR.Printer([4, 4, 4], 20, tabs, width=8, layers=1, heads=2, dropout=dropout), tabs


def _inp(pages=2, hole=None):
    hole = hole if hole is not None else [[1.0, 0.0, 0.5, 0.0]] * pages
    return {"x": [torch.randn(pages, 4, 8) for _ in range(3)], "frame": [torch.randn(pages, 4, 8) for _ in range(3)],
            "hole": [torch.tensor(hole) for _ in range(3)]}


def _teachers():
    return [torch.randint(0, 20, (2, 4)) for _ in range(3)]


def test_the_paper_size_counts_and_the_head_has_no_bias():
    torch.manual_seed(0)
    tabs = torch.randn(48, 256, 384) * 0.01                 # 256 codes a level: the count does not depend on it
    m = PR.Printer([1] * 48, 256, tabs, width=768, layers=12, heads=12, dropout=0.1)
    assert 80_000_000 < m.n_parameters() < 130_000_000 and not hasattr(m, "bias")
    assert all(not p.requires_grad for p in m.codebooks_buffers())    # the tables are frozen


def test_the_head_is_the_inverse_of_the_nearest_entry_rule():
    torch.manual_seed(0)
    tabs = torch.randn(3, 50, 16)
    m = PR.Printer([4, 4, 4], 50, tabs, width=16, layers=1, heads=2)
    with torch.no_grad():
        m.log_temp.zero_()
    h = torch.randn(5, 16)
    z = h @ m.recon_proj.weight                              # what the head reads back
    near = (z[:, None] - tabs[1][None]).pow(2).sum(-1).argmin(-1)
    assert torch.equal(m.code_logits(h, 1).argmax(-1), near)


def test_the_chunked_loss_is_the_plain_loss():
    m, teacher = _tiny()[0], _teachers()
    inp, w = _inp(), PR.unit_weights([4, 4, 4], 0.0)
    whole = PR.printer_loss(m, inp, teacher, w, [1, 2, 3], chunk=64)
    piece = PR.printer_loss(m, inp, teacher, w, [1, 2, 3], chunk=3)
    assert torch.isclose(whole, piece, rtol=1e-4, atol=1e-6) and float(whole) > 0


def test_the_head_never_holds_more_than_a_chunk():
    m, _ = _tiny()
    seen, real = [], m.code_logits

    def counting(h, j):
        seen.append(h.shape[0])
        return real(h, j)

    m.code_logits = counting
    PR.printer_loss(m, _inp(hole=[[1.0] * 4] * 2), _teachers(), PR.unit_weights([4, 4, 4], 0.0), [1, 2, 3], chunk=5)
    assert seen == [5, 3] * 3                                 # 8 units a level, 5 a chunk: two reads, three levels


def test_a_cold_soft_embedding_is_the_hard_one_and_a_warm_one_is_the_expectation():
    torch.manual_seed(0)
    logits, emb = torch.randn(7, 20), torch.randn(20, 8)
    assert torch.allclose(PR.soft_embedding(logits, emb, temperature=1e-6), emb[logits.argmax(-1)], atol=1e-3)
    assert torch.allclose(PR.soft_embedding(logits, emb, 1.0)[0], logits[0].softmax(-1) @ emb, atol=1e-6)


class _SumVQ:
    """A codebook of sums for the test: a level's reconstruction is the sum of its codes' embeddings."""

    def __init__(self, tabs):
        self.embeddings = [torch.nn.Embedding.from_pretrained(t, freeze=True) for t in tabs]
        self.embed_dim = tabs[0].shape[1]
        self.levels = [4, 4, 4]

    def get_next_autoregressive_input(self, j, z_hat, embedded):
        return z_hat + embedded, z_hat + embedded


def test_the_walk_keeps_the_teacher_outside_the_hole_and_writes_hard_codes_inside():
    m, tabs = _tiny()
    m.eval()
    inp, teacher = _inp(hole=[[1.0, 1.0, 0.0, 0.0]] * 2), _teachers()
    hard = PR.walk(m, _SumVQ(tabs), inp, teacher, [1, 2, 3], soft=False)
    soft = PR.walk(m, _SumVQ(tabs), inp, teacher, [1, 2, 3], soft=True)
    rows = inp["hole"][0] > 0
    for k in range(3):
        assert torch.equal(hard["codes"][k][~rows], teacher[k][~rows])
        assert torch.equal(soft["codes"][k][~rows], teacher[k][~rows])
        assert ((0 <= hard["codes"][k][rows]) & (hard["codes"][k][rows] < 20)).all()
    assert torch.equal(hard["codes"][0], soft["codes"][0])   # level 1 is conditioned by nothing of its own
    assert hard["z_hat"].shape == soft["z_hat"].shape == (2, 4, 8)
