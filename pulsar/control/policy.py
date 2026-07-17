"""Scaling policy: turns a raw capacity target into a safe actuation.

The queueing model answers "how many replicas does this load need?" — a
memoryless function. The policy layer adds the *stateful* safety logic
that separates a production autoscaler from a formula:

- **Asymmetric response.** Scaling up too late costs SLO violations and
  user-visible latency; scaling down too late costs money. These are not
  symmetric harms, so the policy is not symmetric: scale-up applies
  immediately, scale-down requires the lower target to persist.
- **Hysteresis via a stability window.** A target that dips for one tick
  (noise, a measurement gap) must not release capacity that a burst two
  ticks later will need again — especially when re-acquiring it costs a
  GPU cold-start. We only scale down after `down_stability_ticks`
  consecutive ticks in which the target stayed below current capacity.
- **Cooldowns.** A minimum spacing between actuations prevents limit-cycle
  oscillation between the controller and the (laggy) plant it controls.
- **Step limits.** Scale-down is rate-limited (at most `max_down_step`
  replicas per actuation) so a forecaster wobble can never mass-terminate
  a warm pool. Scale-up is deliberately *not* rate-limited: when the model
  says the load is coming, capping the response just converts forecast
  accuracy into an outage.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ScalingDecision:
    """What the policy decided this tick, with the reason kept for audit."""

    target: int          # replica count to actuate
    changed: bool        # did we actually move?
    reason: str          # human-readable justification


@dataclass
class ScalingPolicy:
    min_replicas: int = 1
    max_replicas: int = 64
    up_cooldown_s: float = 15.0
    down_cooldown_s: float = 120.0
    down_stability_ticks: int = 6
    max_down_step: int = 2

    _current: int = field(default=0, init=False)
    _last_up: float = field(default=-1e18, init=False)
    _last_down: float = field(default=-1e18, init=False)
    _below_streak: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if self.min_replicas < 0 or self.max_replicas < self.min_replicas:
            raise ValueError("need 0 <= min_replicas <= max_replicas")
        self._current = self.min_replicas

    @property
    def current(self) -> int:
        return self._current

    def decide(self, raw_target: int, now: float) -> ScalingDecision:
        """Apply bounds, hysteresis, cooldowns and step limits to a target."""
        target = min(self.max_replicas, max(self.min_replicas, raw_target))

        if target > self._current:
            # Any demand for more capacity resets the scale-down evidence:
            # the pool is clearly not oversized.
            self._below_streak = 0
            if now - self._last_up < self.up_cooldown_s:
                return ScalingDecision(self._current, False, "up-cooldown")
            prev = self._current
            self._current = target
            self._last_up = now
            return ScalingDecision(target, True, f"scale-up {prev}->{target}")

        if target < self._current:
            self._below_streak += 1
            if self._below_streak < self.down_stability_ticks:
                return ScalingDecision(
                    self._current,
                    False,
                    f"down-pending {self._below_streak}/{self.down_stability_ticks}",
                )
            if now - self._last_down < self.down_cooldown_s:
                return ScalingDecision(self._current, False, "down-cooldown")
            prev = self._current
            # Release capacity gradually; the streak is NOT reset on a
            # partial step, so the next tick may take the next step once
            # the cooldown allows.
            self._current = max(target, self._current - self.max_down_step)
            self._last_down = now
            return ScalingDecision(
                self._current, True, f"scale-down {prev}->{self._current}"
            )

        self._below_streak = 0
        return ScalingDecision(self._current, False, "steady")
