"""Online additive Holt-Winters (triple exponential smoothing).

Why Holt-Winters and not an LSTM/transformer/Prophet:

1. **Online, O(1) per observation.** The autoscaler ticks every few seconds
   forever; the forecaster must update in constant time with constant
   memory. HW keeps exactly ``2 + season_length`` floats of state.
2. **Explainable failure modes.** When capacity planning goes wrong at 3am,
   "level + trend + seasonal[i]" can be printed and eyeballed. A learned
   model's residual cannot.
3. **Traffic is seasonal-plus-trend.** Production query traffic is dominated
   by a diurnal cycle with slow growth — precisely the structure HW encodes
   as inductive bias. Deep models buy accuracy on structure HW can't
   express (regime changes, exogenous features) at the cost of the two
   points above; a flash crowd is unpredictable for *both* (headroom, not
   forecasting, is the correct defense — see policy.py).

Additive (not multiplicative) seasonality is used because arrival-rate
series pass through low values at night; multiplicative seasonals divide by
the level and blow up as it approaches zero.
"""

from __future__ import annotations

import math


class HoltWinters:
    """Additive Holt-Winters with online updates and residual tracking.

    State after observing y_1..y_t:
      level    l_t : deseasonalized current magnitude
      trend    b_t : per-step drift of the level
      seasonal s_i : additive offset for each phase of the season

    Update equations (standard additive form):
      l_t = alpha * (y_t - s_{t-m}) + (1 - alpha) * (l_{t-1} + b_{t-1})
      b_t = beta  * (l_t - l_{t-1}) + (1 - beta)  * b_{t-1}
      s_t = gamma * (y_t - l_t)     + (1 - gamma) * s_{t-m}

    Forecast h steps ahead:
      yhat_{t+h} = l_t + h * b_t + s_{(t + h) mod m}
    """

    def __init__(
        self,
        season_length: int,
        alpha: float = 0.3,
        beta: float = 0.05,
        gamma: float = 0.15,
        residual_half_life: int = 64,
    ):
        if season_length < 2:
            raise ValueError("season_length must be >= 2")
        for name, v in (("alpha", alpha), ("beta", beta), ("gamma", gamma)):
            if not 0.0 < v < 1.0:
                raise ValueError(f"{name} must be in (0, 1)")
        self.m = season_length
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

        self.level = 0.0
        self.trend = 0.0
        self.seasonal = [0.0] * self.m

        # Warmup buffer: we cannot estimate a seasonal profile until we have
        # seen one full season, so the first m observations are buffered and
        # used to bootstrap (level = season mean, seasonal_i = y_i - mean).
        self._warmup: list[float] = []
        self._t = 0  # observations consumed post-warmup; indexes seasonal phase

        # EWMA of squared one-step-ahead forecast error -> residual variance.
        # The controller adds k*sigma of headroom on top of the forecast, so
        # the forecaster must report how wrong it has recently been.
        self._resid_alpha = 1.0 - 0.5 ** (1.0 / residual_half_life)
        self._resid_var = 0.0
        self._resid_seeded = False

    # ------------------------------------------------------------------ API

    @property
    def ready(self) -> bool:
        """True once the seasonal profile has been bootstrapped."""
        return len(self._warmup) >= self.m or self._t > 0

    def update(self, y: float) -> None:
        """Consume one observation of the (evenly spaced) series."""
        if self._t == 0 and len(self._warmup) < self.m:
            self._warmup.append(y)
            if len(self._warmup) == self.m:
                self._bootstrap()
            return

        # Measure forecast error BEFORE updating state: the honest residual
        # is against the prediction we would actually have acted on.
        err = y - self.forecast(1)
        self._observe_residual(err)

        phase = self._t % self.m
        prev_level = self.level
        self.level = (
            self.alpha * (y - self.seasonal[phase])
            + (1.0 - self.alpha) * (self.level + self.trend)
        )
        self.trend = (
            self.beta * (self.level - prev_level) + (1.0 - self.beta) * self.trend
        )
        self.seasonal[phase] = (
            self.gamma * (y - self.level) + (1.0 - self.gamma) * self.seasonal[phase]
        )
        self._t += 1

    def forecast(self, h: int) -> float:
        """Point forecast h >= 1 steps ahead. Never negative (it's a rate)."""
        if h < 1:
            raise ValueError("h must be >= 1")
        if not self.ready:
            # Before a full season exists, fall back to the running mean of
            # what we have — a defensible zero-information forecast.
            if not self._warmup:
                return 0.0
            return sum(self._warmup) / len(self._warmup)
        phase = (self._t + h - 1) % self.m
        return max(0.0, self.level + h * self.trend + self.seasonal[phase])

    def forecast_max(self, horizon: int) -> float:
        """Max point forecast over steps 1..horizon.

        The controller provisions for the *worst* moment inside the
        provisioning lead time, not the average: capacity ordered now must
        cover the peak that arrives before the next scaling decision can
        take effect.
        """
        return max(self.forecast(h) for h in range(1, max(1, horizon) + 1))

    @property
    def sigma(self) -> float:
        """Recent one-step-ahead residual standard deviation."""
        return math.sqrt(self._resid_var)

    # ------------------------------------------------------------ internals

    def _bootstrap(self) -> None:
        mean = sum(self._warmup) / self.m
        self.level = mean
        self.trend = 0.0
        self.seasonal = [y - mean for y in self._warmup]
        # Do not clear _warmup: `ready` and the pre-season fallback use it,
        # and the full buffer routes updates to the main path from now on.
        # The warmup consumed phases 0..m-1, so the next observation is
        # phase 0 again: the post-warmup counter starts at 0.
        self._t = 0

    def _observe_residual(self, err: float) -> None:
        sq = err * err
        if not self._resid_seeded:
            self._resid_var = sq
            self._resid_seeded = True
        else:
            self._resid_var += self._resid_alpha * (sq - self._resid_var)
