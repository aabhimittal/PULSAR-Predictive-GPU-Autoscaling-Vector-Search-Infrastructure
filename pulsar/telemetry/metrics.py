"""Streaming metric estimators used by the control loop.

Everything here is O(1) or O(log n) per observation and allocation-free in
steady state, because these run inside the autoscaler's tick path where a
pause (e.g. a big sort or a GC-triggering allocation burst) would show up
as control-loop jitter.
"""

from __future__ import annotations

import bisect
from collections import deque


class EWMA:
    """Exponentially weighted moving average.

    The half-life parameterization is deliberate: operators think in
    "how long until an old reading stops mattering", not in raw alpha.
    A half-life of H seconds with samples every dt seconds gives
    ``alpha = 1 - 0.5**(dt / H)``.
    """

    def __init__(self, half_life: float, dt: float = 1.0):
        if half_life <= 0:
            raise ValueError("half_life must be positive")
        self.alpha = 1.0 - 0.5 ** (dt / half_life)
        self._value: float | None = None

    def update(self, x: float) -> float:
        if self._value is None:
            # Seed with the first observation rather than 0: seeding with 0
            # biases the average low for ~one half-life, which would make the
            # controller under-provision right after startup.
            self._value = x
        else:
            self._value += self.alpha * (x - self._value)
        return self._value

    @property
    def value(self) -> float:
        return self._value if self._value is not None else 0.0


class WindowedQuantile:
    """Exact quantiles over a sliding window of the last ``window`` samples.

    A sorted list is maintained in parallel with an arrival-order deque:
    inserts are O(log n) via bisect, evictions O(n) via list.remove on the
    oldest element. For the window sizes the controller uses (<= 4096) this
    is faster in practice than a streaming sketch (P^2, t-digest) and — more
    importantly for an SLO gate — it is *exact*: a sketch that under-reports
    p99 by 5% quietly erodes the latency budget the whole control loop is
    built to protect.
    """

    def __init__(self, window: int = 1024):
        if window < 2:
            raise ValueError("window must be >= 2")
        self.window = window
        self._ordered: list[float] = []   # sorted values
        self._arrivals: deque[float] = deque()  # same values, arrival order

    def update(self, x: float) -> None:
        self._arrivals.append(x)
        bisect.insort(self._ordered, x)
        if len(self._arrivals) > self.window:
            oldest = self._arrivals.popleft()
            # list.remove is O(n) but n is bounded by `window`; using the
            # bisect position keeps it to a memmove with no scan.
            idx = bisect.bisect_left(self._ordered, oldest)
            self._ordered.pop(idx)

    def quantile(self, q: float) -> float:
        if not 0.0 <= q <= 1.0:
            raise ValueError("q must be in [0, 1]")
        if not self._ordered:
            return 0.0
        # Nearest-rank on the high side: ceil(q * n) - 1. For SLO checks we
        # want the conservative (higher) value at the boundary, never an
        # interpolated optimistic one.
        n = len(self._ordered)
        rank = min(n - 1, max(0, int(q * n + 0.999999) - 1))
        return self._ordered[rank]

    def __len__(self) -> int:
        return len(self._arrivals)


class RateCounter:
    """Arrival-rate estimator: events per second over a sliding time window.

    The controller needs the *current* arrival rate lambda as input to both
    the forecaster and the queueing model. Counting events over a window
    (rather than differentiating a cumulative counter) makes the estimate
    robust to irregular tick intervals.
    """

    def __init__(self, window_seconds: float = 30.0):
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        self.window = window_seconds
        self._events: deque[tuple[float, int]] = deque()  # (timestamp, count)
        self._total = 0

    def record(self, now: float, count: int = 1) -> None:
        self._events.append((now, count))
        self._total += count
        self._evict(now)

    def rate(self, now: float) -> float:
        self._evict(now)
        if not self._events:
            return 0.0
        # Divide by the fixed window, not the observed span: during a lull
        # the span between the two surviving events can be tiny, and dividing
        # by it would report a spuriously huge rate.
        return self._total / self.window

    def _evict(self, now: float) -> None:
        cutoff = now - self.window
        while self._events and self._events[0][0] < cutoff:
            _, count = self._events.popleft()
            self._total -= count
