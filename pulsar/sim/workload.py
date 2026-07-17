"""Synthetic traffic with the three structures real query traffic has.

1. **Diurnal cycle** — the predictable part. Modeled as a raised, sharpened
   sine: sin^4 concentrates load into a distinct peak with steep shoulders,
   which is the hard case for reactive scaling (demand moves fastest right
   when you are behind).
2. **Flash crowd** — the *unpredictable* part: a product launch, a viral
   link. Modeled as a sharp-onset, exponential-decay bump. No forecaster
   sees it coming; PULSAR's defense is headroom + fast replanning, and the
   simulator exists partly to show that honestly.
3. **Sampling noise** — arrivals are Poisson-drawn per tick from the
   underlying rate, so every consumer sees realistic shot noise rather
   than a smooth curve.

The day length is compressed (default 40 min) so a two-"day" closed-loop
run finishes in seconds of wall-clock while preserving the ratio between
provisioning lead time (~90 s) and ramp speed that makes the problem real.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field


@dataclass(frozen=True)
class FlashCrowd:
    start_s: float
    peak_extra_qps: float
    rise_s: float = 30.0      # sharp onset
    decay_s: float = 180.0    # exponential tail

    def rate(self, t: float) -> float:
        if t < self.start_s:
            return 0.0
        dt = t - self.start_s
        if dt < self.rise_s:
            return self.peak_extra_qps * (dt / self.rise_s)
        return self.peak_extra_qps * math.exp(-(dt - self.rise_s) / self.decay_s)


@dataclass
class WorkloadModel:
    base_qps: float = 100.0
    peak_qps: float = 800.0
    day_length_s: float = 2400.0
    flash_crowds: list[FlashCrowd] = field(default_factory=list)
    seed: int = 7

    _rng: random.Random = field(init=False)

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)

    def rate(self, t: float) -> float:
        """Deterministic underlying arrival rate lambda(t), in req/s."""
        # Phase-shift by a quarter day so t=0 starts at the overnight low —
        # the controller warms up during quiet hours, as deployments do.
        phase = 2.0 * math.pi * (t / self.day_length_s - 0.25)
        diurnal = max(0.0, math.sin(phase)) ** 4
        lam = self.base_qps + (self.peak_qps - self.base_qps) * diurnal
        for fc in self.flash_crowds:
            lam += fc.rate(t)
        return lam

    def arrivals(self, t: float, dt: float) -> int:
        """Poisson sample of arrivals in [t, t+dt).

        Knuth's product method is exact and fine for lambda*dt up to a few
        thousand; beyond ~700 expected events the running product
        underflows, so switch to the Gaussian limit (CLT) which is
        indistinguishable at that scale.
        """
        mean = self.rate(t) * dt
        if mean <= 0:
            return 0
        if mean > 500.0:
            return max(0, round(self._rng.gauss(mean, math.sqrt(mean))))
        threshold = math.exp(-mean)
        k, p = 0, 1.0
        while True:
            p *= self._rng.random()
            if p <= threshold:
                return k
            k += 1
