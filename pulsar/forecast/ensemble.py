"""Inverse-error weighted forecast ensemble.

No single forecaster dominates every regime:

- **Naive** (tomorrow == now) wins during flat overnight plateaus and is
  unbeatable in the first minutes after a regime change, when seasonal
  state is stale.
- **Drift** (extrapolate the recent slope) wins on ramps that have not yet
  been absorbed into Holt-Winters' trend term.
- **Holt-Winters** wins once a stable daily shape has been learned.

Rather than picking one, PULSAR blends them with weights proportional to
1 / (recent MAE + eps): a forecaster that has been accurate lately gets
more say. This is the classic "forecast combination" result (Bates &
Granger 1969): the combination is usually at least as good as the best
individual member, and it degrades gracefully when a member goes insane —
its error explodes, its weight collapses, and the blend routes around it
within one half-life. For an autoscaler that must never be catastrophically
wrong, robustness beats peak accuracy.
"""

from __future__ import annotations

from collections import deque
from typing import Protocol

from pulsar.forecast.holt_winters import HoltWinters


class Forecaster(Protocol):
    def update(self, y: float) -> None: ...
    def forecast(self, h: int) -> float: ...


class NaiveForecaster:
    """yhat_{t+h} = y_t. The floor every other model must beat."""

    def __init__(self) -> None:
        self._last = 0.0

    def update(self, y: float) -> None:
        self._last = y

    def forecast(self, h: int) -> float:
        return self._last


class DriftForecaster:
    """Extrapolate the average slope over a short trailing window.

    Slope is measured endpoint-to-endpoint over the window rather than by
    least squares: with noisy arrivals, endpoint slope over ~16 samples is
    within noise of the LS estimate and costs O(1).
    """

    def __init__(self, window: int = 16):
        if window < 2:
            raise ValueError("window must be >= 2")
        self._buf: deque[float] = deque(maxlen=window)

    def update(self, y: float) -> None:
        self._buf.append(y)

    def forecast(self, h: int) -> float:
        if len(self._buf) < 2:
            return self._buf[-1] if self._buf else 0.0
        slope = (self._buf[-1] - self._buf[0]) / (len(self._buf) - 1)
        return max(0.0, self._buf[-1] + slope * h)


class ForecastEnsemble:
    """Blend of naive, drift, and Holt-Winters with adaptive weights."""

    def __init__(
        self,
        season_length: int,
        error_half_life: int = 32,
        eps: float = 1e-3,
    ):
        self.members: list[Forecaster] = [
            NaiveForecaster(),
            DriftForecaster(),
            HoltWinters(season_length),
        ]
        # Per-member EWMA of absolute one-step error. Start all-equal.
        self._mae = [eps] * len(self.members)
        self._alpha = 1.0 - 0.5 ** (1.0 / error_half_life)
        self._eps = eps
        # Predictions each member made last tick for h=1, so this tick's
        # observation can score them. None until every member has predicted.
        self._pending: list[float] | None = None

    def update(self, y: float) -> None:
        if self._pending is not None:
            for i, pred in enumerate(self._pending):
                err = abs(y - pred)
                self._mae[i] += self._alpha * (err - self._mae[i])
        for m in self.members:
            m.update(y)
        self._pending = [m.forecast(1) for m in self.members]

    def weights(self) -> list[float]:
        inv = [1.0 / (mae + self._eps) for mae in self._mae]
        total = sum(inv)
        return [w / total for w in inv]

    def forecast(self, h: int) -> float:
        w = self.weights()
        return max(
            0.0, sum(wi * m.forecast(h) for wi, m in zip(w, self.members))
        )

    def forecast_max(self, horizon: int) -> float:
        """Max blended forecast over 1..horizon (provision for the peak)."""
        return max(self.forecast(h) for h in range(1, max(1, horizon) + 1))

    @property
    def sigma(self) -> float:
        """Uncertainty proxy: the *blended* recent MAE, scaled to a std.

        For roughly Gaussian residuals, sigma ~= 1.2533 * MAE
        (E|X| = sigma * sqrt(2/pi) for X ~ N(0, sigma^2)). Using the
        weighted MAE keeps the uncertainty estimate consistent with the
        point forecast actually being consumed downstream.
        """
        w = self.weights()
        blended_mae = sum(wi * mae for wi, mae in zip(w, self._mae))
        return 1.2533 * blended_mae
