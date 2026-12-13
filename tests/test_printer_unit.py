"""THE CAMPAIGN, UNIT. Each pure part of the printer on the inputs it will meet, and on inputs it will not
(the plan's Task P11). A test is FOR a behaviour somebody will rely on. A wrong copy that was meant to fail
proves nothing, so none is here."""
import copy
import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from scripts.writer_exp import data as DT
from scripts.writer_exp import printer as PR
from scripts.writer_exp import predictor as PD

LENGTHS = [1, 1, 2, 2, 2, 3, 4, 5, 6, 7, 9, 12, 15, 18, 23, 29, 36, 45, 56, 70, 88, 109, 137, 171, 214, 268, 335,
           419, 524, 655, 819] + [1024] * 17          # release v2.0: 48 levels, 21,493 codes a page


def tiny(levels=(1, 2, 4), n_codes=20, seed=0, norm=False):
    torch.manual_seed(seed)
    tabs = torch.randn(len(levels), n_codes, 8)
    tabs = F.normalize(tabs, dim=-1) if norm else tabs
    return PR.Printer(list(levels), n_codes, tabs, width=16, layers=1, heads=2, dropout=0.0), tabs


def inputs_for(levels, pages=2, span=DT.Span(2, 6), page_len=8, seed=1):
    """What the generator sees for a small made-up batch, with the REAL rule for a unit's hole share."""
    g = torch.Generator().manual_seed(seed)
    x = [torch.randn(pages, L, 8, generator=g) for L in levels]
    frame = [torch.randn(pages, L, 8, generator=g) for L in levels]
    masks = [m[None].expand(pages, -1) for m in PD.level_masks(span, list(levels), page_len)]
    teacher = [torch.randint(0, 20, (pages, L), generator=g) for L in levels]
    return {"x": x, "frame": frame, "hole": masks}, teacher


class FakeVQ:
    """The quantizer's loop on a small made-up table: each level's embedding is carried to the page's
    resolution and added; the next level reads the sum pooled at its own length (targets.level_inputs_from_codes)."""

    def __init__(self, tabs, levels=(1, 2, 4)):
        self.levels, self.embed_dim = list(levels), 8
        self.embeddings = nn.ModuleList([nn.Embedding(tabs.shape[1], 8) for _ in tabs])
        with torch.no_grad():
            for e, t in zip(self.embeddings, tabs):
                e.weight.copy_(t)

    def get_next_autoregressive_input(self, i, z_hat, embedded):
        full = self.levels[-1]
        up = embedded if embedded.shape[1] == full else F.interpolate(
            embedded.transpose(-1, -2), size=full, mode="linear", align_corners=False).transpose(-1, -2)
        z_hat = z_hat + up
        return z_hat, (PD.pool(z_hat, self.levels[i + 1]) if i + 1 < len(self.levels) else z_hat)


# ---- the corruption --------------------------------------------------------------------------------------

def test_no_corruption_changes_nothing_and_full_corruption_changes_every_code():
    g = torch.Generator().manual_seed(0)
    codes = torch.randint(0, 20, (6, 7), generator=g)
    assert torch.equal(PR.corrupt_codes(codes, [3, 4], 0.0, 0.0, 20, g), codes)
    new = PR.corrupt_codes(codes, [3, 4], 1.0, 1.0, 20, g)
    assert bool((new != codes).all()) and int(new.min()) >= 0 and int(new.max()) < 20


def test_the_line_of_corruption_is_met_by_the_draws_on_the_real_levels():
    assert len(LENGTHS) == 48 and sum(LENGTHS) == 21493 and sum(LENGTHS[:32]) == 5109
    g = torch.Generator().manual_seed(0)
    codes = torch.randint(0, 4096, (64, sum(LENGTHS)), generator=g)
    shown = PR.corrupt_codes(codes, LENGTHS, 0.9, 0.1, 4096, g)
    rates, o = PR.corrupt_rates(48, 0.9, 0.1), 0
    for j, L in enumerate(LENGTHS):
        share = float((shown[:, o:o + L] != codes[:, o:o + L]).float().mean())
        r, n = float(rates[j]), 64 * L
        assert abs(share - r) < 4 * math.sqrt(r * (1 - r) / n) + 1e-9, (j, share, r)     # four standard deviations
        o += L
    assert float(rates[0]) == pytest.approx(0.9) and float(rates[-1]) == pytest.approx(0.1)
    assert float(rates.mean()) == pytest.approx(0.5, abs=1e-6)                           # the paper's mean
    assert PR.corrupt_codes(torch.zeros(5, 3, dtype=torch.long), [1, 1, 1], 0.9, 0.1, 20, g).shape == (5, 3)


def test_the_last_code_of_the_table_gets_another_and_a_code_outside_the_table_is_refused():
    g = torch.Generator().manual_seed(0)
    last = torch.full((4, 5), 19, dtype=torch.long)
    assert bool((PR.corrupt_codes(last, [5], 1.0, 1.0, 20, g) < 19).all())
    outside = last.clone()
    outside[0, 0] = 20
    with pytest.raises(ValueError, match="code 20 is outside the table, which holds 20 codes"):
        PR.corrupt_codes(outside, [5], 0.5, 0.5, 20, g)
    with pytest.raises(ValueError, match="each 0 to 1"):
        PR.corrupt_codes(last, [5], 0.2, 0.5, 20, g)


# ---- the weight of a code position ----------------------------------------------------------------------

def test_the_weight_of_one_position_on_the_real_levels_at_both_ends_and_between():
    def page(weights):                                   # what a whole page weighs: a level's length times the weight of one of its positions
        return [n * w for n, w in zip(LENGTHS, weights)]
    flat = PR.unit_weights(LENGTHS, 0.0)
    assert len(flat) == 48 and flat == pytest.approx([1 / 21493] * 48)       # one weight a LEVEL, the weight of one position in it
    assert sum(page(flat)) == pytest.approx(1.0)
    assert sum(page(flat)[:32]) == pytest.approx(5109 / 21493, rel=1e-6)     # the sketch: about a quarter of a page
    assert page(PR.unit_weights(LENGTHS, 1.0)) == pytest.approx([1 / 48] * 48)   # every level the same
    half = PR.unit_weights(LENGTHS, 0.5)
    assert sum(page(half)) == pytest.approx(1.0) and half[0] > half[-1]
    assert all(a >= b for a, b in zip(half, half[1:]))                       # a longer level: a lighter position
    assert sum(page(half)[:32]) > 5109 / 21493                               # between: the sketch weighs more than flat


# ---- the head --------------------------------------------------------------------------------------------

def test_the_head_names_the_entry_it_is_shown_however_far_the_rest():
    m, tabs = tiny(levels=(4,), n_codes=20, seed=3)
    with torch.no_grad():
        m.log_temp.zero_()
    h = tabs[0] @ torch.linalg.pinv(m.recon_proj.weight)    # chosen so that h @ W is the table's own row
    assert torch.equal(m.code_logits(h, 0).argmax(-1), torch.arange(20))
    far = m.code_logits(torch.randn(64, 16) * 1000, 0)              # the generator's width, far from every entry
    assert bool(torch.isfinite(far).all()) and bool(((far.argmax(-1) >= 0) & (far.argmax(-1) < 20)).all())


def test_a_level_longer_than_the_one_the_generator_was_built_for_is_named():
    m, tabs = tiny(levels=(4,), seed=3)
    with pytest.raises(ValueError, match="a level of 9 units: this generator was built for at most 4"):
        m(torch.zeros(2, 9, 8), torch.zeros(2, 9, 8), torch.zeros(2, 9), 0)


# ---- the loss --------------------------------------------------------------------------------------------

def test_the_loss_is_one_number_whatever_the_chunk_and_the_way_it_goes_backward():
    m, tabs = tiny(seed=5)
    inp, teacher = inputs_for((1, 2, 4))
    weights = PR.unit_weights([1, 2, 4], 0.0)
    plain = float(PR.printer_loss(m, inp, teacher, weights, [1, 2, 3]))
    for chunk in (1, 7, 10 ** 6):                              # a unit, a odd number, more than a whole level
        assert float(PR.printer_loss(m, inp, teacher, weights, [1, 2, 3], chunk=chunk)) == pytest.approx(plain, rel=1e-5)
    each, once, half = copy.deepcopy(m), copy.deepcopy(m), copy.deepcopy(m)
    info = {}
    PR.printer_loss(each, inp, teacher, weights, [1, 2, 3], backward_each=True, info=info)
    PR.printer_loss(once, inp, teacher, weights, [1, 2, 3]).backward()
    PR.printer_loss(half, inp, teacher, weights, [1, 2, 3], backward_each=True, scale=0.5)
    for (n, a), (_, b), (_, c) in zip(each.named_parameters(), once.named_parameters(), half.named_parameters(), strict=True):
        assert torch.allclose(a.grad, b.grad, rtol=1e-4, atol=1e-6), n        # a level at a time: the same gradients
        assert torch.allclose(c.grad, b.grad * 0.5, rtol=1e-4, atol=1e-6), n   # a scale: the gradients scaled
    assert info["units"] == int(sum(h.sum() for h in inp["hole"])) and info["ce"] > 0


def test_a_page_with_no_hole_is_asked_nothing_unless_every_unit_is_asked():
    m, tabs = tiny(seed=5)
    clear, teacher = inputs_for((1, 2, 4), span=DT.Span(0, 0))                  # an empty hole
    assert all(float(h.sum()) == 0 for h in clear["hole"])
    weights, info = PR.unit_weights([1, 2, 4], 0.0), {}
    loss = PR.printer_loss(m, clear, teacher, weights, [1, 2, 3], backward_each=True, info=info)
    assert float(loss) == 0.0 and info == {"ce": 0.0, "units": 0} and all(p.grad is None for p in m.parameters())
    info_all = {}
    PR.printer_loss(m, clear, teacher, weights, [1, 2, 3], ask_all=True, info=info_all)
    assert info_all["units"] == 2 * (1 + 2 + 4) and info_all["ce"] > 0           # asked "all": all fourteen units


def test_one_page_is_a_batch():
    m, tabs = tiny(seed=5)
    inp, teacher = inputs_for((1, 2, 4), pages=1)
    info = {}
    loss = PR.printer_loss(m, inp, teacher, PR.unit_weights([1, 2, 4], 0.0), [1, 2, 3], backward_each=True, info=info)
    assert math.isfinite(float(loss)) and 0 < info["units"] <= 7 and any(p.grad is not None for p in m.parameters())


def test_the_head_is_asked_in_chunks_and_only_for_the_asked_units():
    """The card's memory hangs on this: a fine level's logits never sit on the card at once, and a clear
    unit is never run through the head. The numbers are the same either way, so only this sees it."""
    m, tabs = tiny(seed=5)
    inp, teacher = inputs_for((1, 2, 4))
    seen, real = [], m.code_logits
    m.code_logits = lambda h, j: (seen.append(int(h.shape[0])), real(h, j))[1]
    info = {}
    PR.printer_loss(m, inp, teacher, PR.unit_weights([1, 2, 4], 0.0), [1, 2, 3], chunk=3, info=info)
    assert seen == [2, 3, 1, 3, 1]                 # two asked at level 1; four at each of the others, in three and one
    assert sum(seen) == 10                         # of fourteen units on the two pages: four clear ones never reach the head
    counted = {}
    for size in (1, 3, 10 ** 6):
        counted[size] = {}
        PR.printer_loss(m, inp, teacher, PR.unit_weights([1, 2, 4], 0.0), [1, 2, 3], chunk=size, info=counted[size])
    for size in (1, 10 ** 6):                      # the chunk is a knob for the card's memory: it must move no number
        assert counted[size]["units"] == pytest.approx(counted[3]["units"])
        assert counted[size]["ce"] == pytest.approx(counted[3]["ce"])
    assert counted[3]["units"] == pytest.approx(sum(float(t.sum()) for t in inp["hole"][:3]))   # the asked shares, whole


# ---- the walk --------------------------------------------------------------------------------------------

def test_a_uniform_guess_names_code_zero_and_feeds_the_table_s_mean():
    signs = torch.where(torch.arange(160).reshape(20, 8) % 3 == 0, -1.0, 1.0)
    tabs = (signs * (8 ** -0.5)).float().unsqueeze(0).expand(3, -1, -1).contiguous()   # three levels, one table of entries each of EXACTLY one norm
    torch.manual_seed(2)
    m = PR.Printer([1, 2, 4], 20, tabs, width=16, layers=1, heads=2, dropout=0.0)
    with torch.no_grad():
        m.recon_proj.weight.zero_()                                 # the head reads nothing back
        m.log_temp.zero_()
    sq = m.codebooks[0].pow(2).sum(-1)
    assert torch.equal(sq, sq[0].expand(20))                       # one norm for every entry, to the last bit: one flat score
    inp, teacher = inputs_for((1, 2, 4))
    m.eval()
    out = PR.walk(m, FakeVQ(tabs), inp, teacher, [1, 2, 3], soft=True)
    rows = inp["hole"][2] > 0
    assert bool((out["codes"][2][rows] == 0).all()) and sum(out["units"]) == 10
    assert torch.allclose(PR.soft_embedding(torch.zeros(7, 20), tabs[0]), tabs[0].mean(0).expand(7, -1))
    with pytest.raises(ValueError, match="greater than zero"):
        PR.soft_embedding(torch.zeros(7, 20), tabs[0], temperature=0.0)


def test_outside_the_hole_the_walk_keeps_the_teacher_and_its_latent_is_built_from_its_own_codes():
    m, tabs = tiny(seed=4)
    inp, teacher = inputs_for((1, 2, 4))
    vq = FakeVQ(tabs)
    m.eval()
    out = PR.walk(m, vq, inp, teacher, [1, 2, 3], soft=False)
    for j in range(3):
        assert torch.equal(out["codes"][j][~(inp["hole"][j] > 0)], teacher[j][~(inp["hole"][j] > 0)])
    rebuilt = torch.zeros(2, 4, 8)
    for j in range(3):
        rebuilt, _ = vq.get_next_autoregressive_input(j, rebuilt, vq.embeddings[j](out["codes"][j]))
    assert torch.allclose(out["z_hat"], rebuilt, atol=1e-6)          # what a reader would read is exactly the walk's codes
    assert sum(out["units"]) == 10 and all(len(r) == 3 for r in (out["codes"], out["right"], out["units"]))


def test_the_sketch_never_looks_at_the_fine_levels_so_the_needle_is_one_quantity_on_both_sides_of_a_switch():
    """The walk goes coarse to fine. So the coarse codes of a walk that stops at level 2 are those of a walk
    over every level: a lesson asked for the sketch alone and one asked for every level are judged alike."""
    m, tabs = tiny(seed=8)
    inp, teacher = inputs_for((1, 2, 4))
    m.eval()
    sketch = PR.walk(m, FakeVQ(tabs), inp, teacher, [1, 2], soft=True)
    whole = PR.walk(m, FakeVQ(tabs), inp, teacher, [1, 2, 3], soft=True)
    assert len(whole["codes"]) == 3 and len(sketch["codes"]) == 2
    assert all(torch.equal(a, b) for a, b in zip(sketch["codes"], whole["codes"][:2], strict=True))
    assert sketch["right"] == whole["right"][:2] and sketch["units"] == whole["units"][:2]


def test_the_walk_is_cold_at_birth_and_warms_on_one_page():
    m, tabs = tiny(seed=6)
    inp, teacher = inputs_for((1, 2, 4))
    vq, weights = FakeVQ(tabs), PR.unit_weights([1, 2, 4], 0.0)
    m.eval()
    cold = sum(PR.walk(m, vq, inp, teacher, [1, 2, 3], soft=False)["right"])
    opt = torch.optim.Adam(m.parameters(), lr=2e-2)
    for _ in range(150):                                            # taught the same page, again and again
        opt.zero_grad(set_to_none=True)
        PR.printer_loss(m, inp, teacher, weights, [1, 2, 3]).backward()
        opt.step()
    m.eval()
    warm = PR.walk(m, vq, inp, teacher, [1, 2, 3], soft=False)
    assert sum(warm["right"]) > cold and sum(warm["units"]) == 10


def test_the_soft_walk_under_autocast_stamps_its_hard_codes_in_the_lookup_s_own_kind():
    """The card's own case. Its exam runs under autocast: the lookup of a code stays in single precision and
    the blend, a matrix product, comes back in half. The first smoke on the card died at its first exam on it."""
    m, tabs = tiny(seed=9)
    inp, teacher = inputs_for((1, 2, 4))
    m.eval()
    with torch.no_grad():
        full = PR.walk(m, FakeVQ(tabs), inp, teacher, [1, 2, 3], soft=True)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            half = PR.walk(m, FakeVQ(tabs), inp, teacher, [1, 2, 3], soft=True)
    assert half["z_hat"].dtype == full["z_hat"].dtype and half["z_hat"].shape == full["z_hat"].shape
    assert bool(torch.isfinite(half["z_hat"].float()).all()) and sum(half["units"]) == 10
    assert all(torch.equal(c[~(inp["hole"][j] > 0)], teacher[j][~(inp["hole"][j] > 0)]) for j, c in enumerate(half["codes"]))


def test_the_soft_walk_stamps_its_hard_codes_into_a_table_of_another_precision():
    """A table kept in half precision: the lookup comes back in half, and the blend must be stamped in that kind."""
    m, tabs = tiny(seed=8)
    half = FakeVQ(tabs)
    half.embeddings.to(torch.bfloat16)
    inp, teacher = inputs_for((1, 2, 4))
    m.eval()
    out = PR.walk(m, half, inp, teacher, [1, 2, 3], soft=True)
    assert sum(out["units"]) == 10 and bool(torch.isfinite(out["z_hat"].float()).all())
    full = PR.walk(m, FakeVQ(tabs), inp, teacher, [1, 2, 3], soft=True)
    assert all(torch.equal(a, b) for a, b in zip(out["codes"], full["codes"], strict=True))   # the same walk: every hard code the same
    assert torch.allclose(out["z_hat"].float(), full["z_hat"].float(), atol=0.06)   # and the same latent, to half precision


def test_a_lesson_carried_on_from_the_walk_reads_what_the_walk_wrote():
    """The own lesson (the owner, 13 Dec): the levels a micro-batch is asked for read the walk's latent, which
    holds the generator's own codes in the hole, not the teacher's. The first asked level reads exactly the
    walk's last input; each level after it reads the shown codes over that latent. The frame, the holes, the
    levels below and the lesson's own inputs are left as they were."""
    m, tabs = tiny(seed=12)
    inp, teacher = inputs_for((1, 2, 4))
    before = inp["x"][2].clone()
    vq = FakeVQ(tabs)
    m.eval()
    two = PR.walk(m, vq, inp, teacher, [1, 2], soft=False)
    out = PR.carry_inputs(vq, inp, teacher, 3, two["z_hat"], two["x"])
    assert torch.equal(out["x"][2], two["x"]) and not torch.equal(out["x"][2], inp["x"][2])
    one = PR.walk(m, vq, inp, teacher, [1], soft=False)
    out2 = PR.carry_inputs(vq, inp, teacher, 2, one["z_hat"], one["x"])
    z, x2 = vq.get_next_autoregressive_input(1, one["z_hat"], vq.embeddings[1](teacher[1]))
    assert torch.equal(out2["x"][1], one["x"]) and torch.equal(out2["x"][2], x2)
    assert torch.equal(out["x"][0], inp["x"][0]) and torch.equal(out["x"][1], inp["x"][1])
    assert all(torch.equal(a, b) for a, b in zip(out["frame"] + out["hole"], inp["frame"] + inp["hole"], strict=True))
    assert inp["x"][2] is not out["x"][2] and torch.equal(inp["x"][2], before)
