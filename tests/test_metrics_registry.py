"""A metric without a unit and a meaning is refused."""
import pytest

from scripts.writer_exp.metrics_registry import Registry


def test_the_needle_is_declared_with_its_words():
    r = Registry()
    assert "sketch_codes_right_percent" in r.names
    assert r.unit("sketch_codes_right_percent") == "percent of the hole's coarse codes"


def test_an_old_letter_name_is_refused():
    with pytest.raises(KeyError, match="not declared"):
        Registry().check("own_tokens_right")


def test_families_are_declared_by_pattern_and_nothing_else():
    r = Registry()
    r.check("level_32_codes_right_percent")
    r.check("beam_sketch_not_rising_fired")
    r.check("mix_our_pages_served_percent")
    with pytest.raises(KeyError):
        r.check("level_32_banana")


def test_logging_goes_through_the_guard():
    class Fake:
        logged = []

        def log_metrics(self, m, step=None):
            self.logged.append((m, step))

    r, fake = Registry(), Fake()
    r.log(fake, "gym_config_version", 3.0, 300)
    r.log(None, "gym_config_version", 3.0, 300)                  # MLflow off: nothing sent, nothing raised
    with pytest.raises(KeyError):
        r.log(fake, "ce", 1.0, 300)
    assert fake.logged == [({"gym_config_version": 3.0}, 300)]
