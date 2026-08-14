"""Graceful degradation: recall is a capacity reserve with zero cold start.

Every other actuator in PULSAR takes seconds to minutes to deliver
capacity. HNSW's `ef` parameter is the exception: lowering the beam width
cuts per-query work *on the next query*, at the price of recall. That
makes quality the only reserve that can bridge the gap between "surge
detected" and "replicas ready" — the window where reactive systems simply
burn their SLO.

The ladder (e.g. ef 128 -> 96 -> 64 -> 32) is governed by pressure =
current p99 estimate / SLO, with the same asymmetry philosophy as
ScalingPolicy, inverted for the quality domain:

- **Degrade fast**: one rung per tick, no cooldown, whenever pressure
  crosses `degrade_at` (>1 rung per tick is never needed — each rung
  roughly halves search work, and pressure re-evaluates next tick).
- **Recover slow**: one rung per `recover_cooldown_s`, and only while
  pressure sits below `recover_at`. Recovering eagerly at pressure 0.99
  would re-inflate latency and oscillate; the gap between degrade_at and
  recover_at is the hysteresis band that prevents rung-flapping.

Degradation is accounted, not hidden: `degraded_query_count` exists so the
operator can answer "what fraction of yesterday's queries got reduced
recall" — silently serving worse results is how quality regressions ship.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class AdaptiveEfController:
    ladder: tuple[int, ...] = (128, 96, 64, 32)
    degrade_at: float = 0.85     # pressure = p99_estimate / slo
    recover_at: float = 0.60
    recover_cooldown_s: float = 60.0

    _rung: int = field(default=0, init=False)          # index into ladder
    _last_recover: float = field(default=-1e18, init=False)
    degraded_query_count: int = field(default=0, init=False)
    transitions: list[tuple[float, int]] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        if len(self.ladder) < 2:
            raise ValueError("ladder needs at least two rungs")
        if any(a <= b for a, b in zip(self.ladder, self.ladder[1:])):
            raise ValueError("ladder must be strictly decreasing ef values")
        if not 0.0 < self.recover_at < self.degrade_at:
            raise ValueError("need 0 < recover_at < degrade_at")

    @property
    def ef(self) -> int:
        return self.ladder[self._rung]

    @property
    def fully_degraded(self) -> bool:
        return self._rung == len(self.ladder) - 1

    @property
    def at_full_quality(self) -> bool:
        return self._rung == 0

    def update(self, p99_estimate_s: float, slo_s: float, now: float) -> int:
        """One control tick; returns the ef to use for upcoming queries."""
        if slo_s <= 0:
            raise ValueError("slo must be positive")
        pressure = p99_estimate_s / slo_s

        if pressure >= self.degrade_at and not self.fully_degraded:
            self._rung += 1
            self.transitions.append((now, self.ef))
            # Degrading resets the recovery clock: a fresh degradation is
            # proof the system is not ready to start climbing back.
            self._last_recover = now
        elif (
            pressure < self.recover_at
            and not self.at_full_quality
            and now - self._last_recover >= self.recover_cooldown_s
        ):
            self._rung -= 1
            self._last_recover = now
            self.transitions.append((now, self.ef))
        return self.ef

    def note_query(self) -> None:
        """Call once per served query; counts the degraded ones."""
        if self._rung > 0:
            self.degraded_query_count += 1
