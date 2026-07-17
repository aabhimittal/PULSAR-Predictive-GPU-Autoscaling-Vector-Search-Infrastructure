import random

import numpy as np
import pytest

from pulsar.telemetry.metrics import EWMA, RateCounter, WindowedQuantile


class TestEWMA:
    def test_seeds_with_first_value(self):
        e = EWMA(half_life=10.0)
        assert e.update(50.0) == 50.0

    def test_half_life_semantics(self):
        # After exactly one half-life of steps, a step change should be
        # half absorbed.
        e = EWMA(half_life=20.0, dt=1.0)
        e.update(0.0)
        for _ in range(20):
            v = e.update(100.0)
        assert v == pytest.approx(50.0, rel=0.05)


class TestWindowedQuantile:
    def test_matches_numpy_on_random_data(self):
        rng = random.Random(0)
        wq = WindowedQuantile(window=256)
        xs = [rng.gauss(0, 1) for _ in range(256)]
        for x in xs:
            wq.update(x)
        # Nearest-rank (higher interpolation) comparison.
        assert wq.quantile(0.99) == pytest.approx(
            float(np.quantile(xs, 0.99, method="higher")), abs=1e-9
        )

    def test_eviction_respects_window(self):
        wq = WindowedQuantile(window=4)
        for x in [100.0, 100.0, 100.0, 100.0, 1.0, 1.0, 1.0, 1.0]:
            wq.update(x)
        # All the 100s have been evicted.
        assert wq.quantile(1.0) == 1.0

    def test_empty_returns_zero(self):
        assert WindowedQuantile().quantile(0.5) == 0.0


class TestRateCounter:
    def test_steady_rate(self):
        rc = RateCounter(window_seconds=10.0)
        for t in range(100):
            rc.record(float(t), count=5)
        # Last 10 seconds hold 10 ticks x 5 events.
        assert rc.rate(now=99.0) == pytest.approx(5.0, rel=0.11)

    def test_rate_decays_after_burst(self):
        rc = RateCounter(window_seconds=10.0)
        rc.record(0.0, count=100)
        assert rc.rate(now=1.0) == pytest.approx(10.0)
        assert rc.rate(now=11.0) == 0.0
