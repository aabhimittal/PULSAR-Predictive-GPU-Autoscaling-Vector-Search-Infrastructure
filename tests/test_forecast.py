import math
import random

import pytest

from pulsar.forecast.ensemble import DriftForecaster, ForecastEnsemble, NaiveForecaster
from pulsar.forecast.holt_winters import HoltWinters


def seasonal_series(n, period=48, level=100.0, amp=40.0, trend=0.0, noise=0.0, seed=1):
    rng = random.Random(seed)
    return [
        level
        + trend * t
        + amp * math.sin(2 * math.pi * t / period)
        + (rng.gauss(0, noise) if noise else 0.0)
        for t in range(n)
    ]


class TestHoltWinters:
    def test_learns_pure_seasonal_pattern(self):
        period = 48
        series = seasonal_series(period * 6, period=period)
        hw = HoltWinters(season_length=period)
        for y in series:
            hw.update(y)
        # After 6 seasons, 1-step forecasts should track the wave closely.
        future = seasonal_series(period * 7, period=period)[period * 6 :]
        errs = []
        for y in future[:period]:
            errs.append(abs(hw.forecast(1) - y))
            hw.update(y)
        assert sum(errs) / len(errs) < 3.0  # amplitude is 40

    def test_beats_naive_on_seasonal_data(self):
        period = 24
        series = seasonal_series(period * 8, period=period, noise=2.0)
        hw = HoltWinters(season_length=period)
        naive = NaiveForecaster()
        hw_err = naive_err = 0.0
        for y in series:
            if hw.ready:
                hw_err += abs(hw.forecast(1) - y)
                naive_err += abs(naive.forecast(1) - y)
            hw.update(y)
            naive.update(y)
        assert hw_err < naive_err * 0.5

    def test_tracks_trend(self):
        period = 24
        series = seasonal_series(period * 8, period=period, trend=0.5)
        hw = HoltWinters(season_length=period)
        for y in series:
            hw.update(y)
        # Long-horizon forecast must extrapolate growth, not flatline.
        assert hw.forecast(period) > series[-1] - 20

    def test_forecast_never_negative(self):
        hw = HoltWinters(season_length=4)
        for y in [5, 1, 5, 1, 5, 1, 0, 0, 0, 0, 0, 0]:
            hw.update(y)
        for h in range(1, 12):
            assert hw.forecast(h) >= 0.0

    def test_forecast_max_covers_window_peak(self):
        period = 24
        hw = HoltWinters(season_length=period)
        for y in seasonal_series(period * 6, period=period):
            hw.update(y)
        assert hw.forecast_max(period) >= max(
            hw.forecast(h) for h in range(1, period + 1)
        ) - 1e-9

    def test_sigma_reflects_noise(self):
        quiet = HoltWinters(season_length=24)
        noisy = HoltWinters(season_length=24)
        for y in seasonal_series(24 * 6, noise=0.0, period=24):
            quiet.update(y)
        for y in seasonal_series(24 * 6, noise=10.0, period=24):
            noisy.update(y)
        assert noisy.sigma > quiet.sigma

    def test_rejects_bad_params(self):
        with pytest.raises(ValueError):
            HoltWinters(season_length=1)
        with pytest.raises(ValueError):
            HoltWinters(season_length=24, alpha=1.5)


class TestDrift:
    def test_extrapolates_ramp(self):
        d = DriftForecaster(window=8)
        for t in range(20):
            d.update(10.0 * t)
        assert d.forecast(5) == pytest.approx(190.0 + 50.0, abs=1e-6)


class TestEnsemble:
    def test_weights_shift_to_better_member(self):
        period = 24
        ens = ForecastEnsemble(season_length=period)
        for y in seasonal_series(period * 8, period=period):
            ens.update(y)
        w = ens.weights()
        # On strongly seasonal data, HW (index 2) must dominate the blend.
        assert w[2] == max(w)

    def test_forecast_is_finite_and_nonnegative(self):
        ens = ForecastEnsemble(season_length=12)
        for y in [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3]:
            ens.update(y)
        for h in (1, 5, 20):
            f = ens.forecast(h)
            assert f >= 0.0 and math.isfinite(f)
