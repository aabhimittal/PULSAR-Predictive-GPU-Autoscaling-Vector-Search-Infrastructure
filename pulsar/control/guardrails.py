"""Input guardrails: the controller must survive its own sensors.

In production the demand signal is not a clean float. Real telemetry
pipelines deliver, with regularity:

- **NaN/inf** from a division in a metrics relay whose denominator window
  was empty;
- **negative rates** from cumulative-counter resets (process restart makes
  the delta negative);
- **absurd spikes** (1e9 qps for one tick) from the same counter reset in
  the other direction, or a scrape catching a half-written value;
- **frozen values** when an exporter hangs but keeps serving its last
  reading — the most dangerous failure, because every individual sample
  looks perfectly plausible.

An unguarded autoscaler wired to `required_workers(NaN)` will do one of
three things: crash the control loop (outage), order max_replicas (bill
shock), or order zero (outage again). The sanitizer's contract: whatever
arrives, what comes out is a finite, non-negative rate that changes no
faster than physics allows, plus an honest flag saying whether the output
is a measurement or a patch — because downstream logic (the regime
detector, scale-*down* decisions) must never act boldly on patched data.

The second guardrail is the opposite problem: the signal is *real* but the
model is wrong. A CUSUM detector on normalized forecast residuals notices
"reality has been consistently above forecast for a while" far earlier
than any single-sample threshold, and flips the controller into PANIC:
plan on observed demand with inflated headroom, refuse to scale down.
CUSUM rather than a z-score-per-tick because regime changes announce
themselves as *many small* one-sided errors, not one large one — the
cumulative sum integrates exactly that evidence while random noise cancels
itself out.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass(frozen=True)
class SanitizedSignal:
    value: float          # safe to feed to capacity models
    trusted: bool         # False -> value is patched/held, not measured
    reason: str           # audit trail ("ok", "nan-held", "spike-clamped", ...)


@dataclass
class SignalSanitizer:
    """Stateful validator for the arrival-rate signal.

    ``max_step_ratio`` bounds tick-over-tick growth of the *accepted*
    signal. It must be generous — flash crowds are real (a legitimate 3x
    tick-over-tick jump exists) — so the default (8x per tick, plus an
    absolute allowance for starting near zero) only catches physically
    impossible jumps like counter-reset artifacts, not aggressive-but-real
    surges. Clamped values are still *used* (capacity follows, fast), just
    marked untrusted so nothing latches onto them.

    ``freeze_ticks``: identical consecutive readings beyond this count mark
    the signal frozen. Real Poisson traffic virtually never produces long
    runs of bit-identical rate estimates; a hung exporter produces nothing
    else. A frozen signal keeps its value (it is the best guess available)
    but drops trust, which freezes scale-*down* decisions upstream — the
    conservative direction when blind.
    """

    max_step_ratio: float = 8.0
    absolute_step_floor: float = 50.0   # allow 0 -> 50 qps even though ratio = inf
    freeze_ticks: int = 30

    _last_good: float = field(default=0.0, init=False)
    _seen_any: bool = field(default=False, init=False)
    _repeat_count: int = field(default=0, init=False)
    _last_raw: float = field(default=float("nan"), init=False)

    def sanitize(self, raw: float) -> SanitizedSignal:
        # Order matters: garbage checks first (NaN compares false to
        # everything, so it must not reach the comparison logic), then
        # physics checks, then liveness checks on values that passed both.
        if raw is None or not math.isfinite(raw):
            return SanitizedSignal(self._last_good, False, "nan-held")
        if raw < 0.0:
            # Counter reset: the true rate is unknown but non-negative.
            # Holding the last good value beats clamping to 0, which would
            # tell the policy "demand vanished" and start the down-streak.
            return SanitizedSignal(self._last_good, False, "negative-held")

        if not self._seen_any:
            self._seen_any = True
            self._last_good = raw
            self._last_raw = raw
            return SanitizedSignal(raw, True, "ok")

        ceiling = max(
            self._last_good * self.max_step_ratio,
            self._last_good + self.absolute_step_floor,
        )
        if raw > ceiling:
            # Accept the *direction* (demand is up — act on it) but bound
            # the magnitude to the fastest change we believe is physical.
            # A real flash crowd will keep pushing the ceiling up 8x per
            # tick and reach any level within a few ticks; a one-tick
            # counter artifact will vanish and cost us nothing permanent.
            self._last_good = ceiling
            self._note_repeat(raw)
            return SanitizedSignal(ceiling, False, "spike-clamped")

        self._note_repeat(raw)
        if self._repeat_count >= self.freeze_ticks:
            return SanitizedSignal(raw, False, "frozen-signal")

        self._last_good = raw
        return SanitizedSignal(raw, True, "ok")

    def _note_repeat(self, raw: float) -> None:
        # Exact float equality is the *point*: real rate estimates jitter
        # in the low bits every tick; only a hung exporter replays the
        # same bit pattern.
        if raw == self._last_raw:
            self._repeat_count += 1
        else:
            self._repeat_count = 0
            self._last_raw = raw


@dataclass
class RegimeDetector:
    """One-sided CUSUM on normalized forecast residuals -> PANIC mode.

    Feed it (observed - forecast) / sigma each tick. State:

        S = max(0, S + (z - drift_allowance))

    - ``drift_allowance`` (k, in sigmas) is the slack given to ordinary
      forecast error; only the excess accumulates. Without it, S random-
      walks upward on zero-mean noise and eventually false-alarms.
    - ``threshold`` (h): S > h declares a regime change. The (k, h) pair
      trades detection delay against false alarms; defaults (0.5, 5.0) are
      the classic SPC choice: detects a sustained 1-sigma shift in ~10
      ticks while tolerating white noise indefinitely.
    - Only the *positive* side is armed. Demand collapsing below forecast
      is handled fine by ordinary (slow, hysteretic) scale-down; it needs
      no emergency response, and arming both sides would double the false
      alarm rate for zero benefit.

    While in panic, every additional over-forecast tick re-arms the timer;
    panic ends only after ``calm_ticks`` consecutive ticks of the residual
    back inside the drift allowance. Exiting on wall-clock alone would
    release scale-down in the middle of a still-running surge.
    """

    drift_allowance: float = 0.5
    threshold: float = 5.0
    calm_ticks: int = 24

    _cusum: float = field(default=0.0, init=False)
    _panic: bool = field(default=False, init=False)
    _calm_streak: int = field(default=0, init=False)

    @property
    def in_panic(self) -> bool:
        return self._panic

    @property
    def statistic(self) -> float:
        return self._cusum

    def observe(self, residual_sigmas: float, trusted: bool = True) -> bool:
        """Update with this tick's normalized residual; returns in_panic.

        Untrusted samples (patched telemetry) contribute *nothing*: a
        sanitizer hold reads as residual 0 rather than as evidence in
        either direction. Panicking because the exporter hung would scale
        up on a sensor failure; calming down because held values happen to
        match the forecast would end a real panic blind.
        """
        if not trusted:
            return self._panic

        z = residual_sigmas
        self._cusum = max(0.0, self._cusum + (z - self.drift_allowance))

        if not self._panic:
            if self._cusum > self.threshold:
                self._panic = True
                self._calm_streak = 0
        else:
            if z <= self.drift_allowance:
                self._calm_streak += 1
                if self._calm_streak >= self.calm_ticks:
                    self._panic = False
                    self._cusum = 0.0
            else:
                self._calm_streak = 0
        return self._panic
