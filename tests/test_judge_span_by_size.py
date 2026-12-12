"""The exam's hole by size: the judge's own hole must not move, and every other hole is centred and whole."""
from scripts.writer_exp import writer_train as WT


def test_the_judges_own_hole_is_unchanged():
    span = WT.hole_span(WT.HOLE_JUDGE)
    assert (span.a, span.b) == (384, 640)
    assert (WT.hole_span(256).a, WT.hole_span(256).b) == (384, 640)


def test_every_size_is_centred_and_whole():
    for size in (16, 32, 64, 128, 256):
        span = WT.hole_span(size)
        assert span.len == size
        assert 0 <= span.a and span.b <= WT.FRAME
        assert span.a == (WT.FRAME - size) // 2
    assert (WT.hole_span(16).a, WT.hole_span(16).b) == (504, 520)
