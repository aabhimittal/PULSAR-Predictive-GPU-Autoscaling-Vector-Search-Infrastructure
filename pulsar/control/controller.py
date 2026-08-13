"""The predictive autoscaler: one control loop, two planes.

This is the module the whole project exists for. The core claim:

    The embedding plane (GPU-bound, batch-served, minutes of cold-start)
    and the search plane (memory-bound, per-query service, seconds of
    warm-up) have different capacity models AND different provisioning
    lead times — so they need different forecast horizons and different
    sizing math, but should be driven by the same demand signal.

Per tick, for each plane:

  1. Feed the observed arrival rate into the shared forecast ensemble.
  2. Look ahead exactly that plane's provisioning lead time (plus one
     control period): capacity ordered now becomes useful only after the
     lead time, so the relevant demand is the *peak over that window* —
     not current demand (reactive autoscaling's mistake) and not demand at
     a fixed horizon (which under-provisions mid-window peaks).
  3. Inflate by k * sigma of recent forecast error — the headroom that
     absorbs what forecasting cannot predict (flash crowds).
  4. Convert demand -> replicas with the plane's own capacity model
     (GpuBatchModel for embedding, Erlang-C for search).
  5. Pass the raw target through the plane's ScalingPolicy for hysteresis,
     cooldowns and step limits.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

from pulsar.control.budget import ErrorBudget
from pulsar.control.guardrails import RegimeDetector, SignalSanitizer
from pulsar.control.policy import ScalingDecision, ScalingPolicy
from pulsar.control.queueing import GpuBatchModel, required_replicas_for_slo
from pulsar.forecast.ensemble import ForecastEnsemble


@dataclass
class PlaneSpec:
    """Everything the controller needs to know about one scaling plane."""

    name: str
    # demand (req/s) -> minimum replicas, ignoring policy. Injected so the
    # controller logic is identical for both planes and unit-testable with
    # trivial models.
    capacity_model: Callable[[float], int]
    policy: ScalingPolicy
    provision_lead_s: float   # cold-start: order now, useful this much later
    headroom_sigmas: float = 2.0

    decision: ScalingDecision | None = field(default=None, init=False)
    planned_demand: float = field(default=0.0, init=False)


class PredictiveAutoscaler:
    """Drives N planes from one demand forecast.

    ``tick_period_s`` is the control interval; forecaster steps are in units
    of ticks, so a plane's lookahead in steps is ceil(lead_time / period)+1.
    """

    #: extra headroom multiplier applied while the regime detector is in
    #: panic — the forecast is known-wrong, so sigma (which lags by its
    #: half-life) gets a fixed boost until the world becomes explainable.
    PANIC_HEADROOM_BOOST = 1.5

    def __init__(
        self,
        planes: list[PlaneSpec],
        season_length_ticks: int,
        tick_period_s: float = 5.0,
        *,
        sanitizer: SignalSanitizer | None = None,
        regime_detector: RegimeDetector | None = None,
        error_budget: ErrorBudget | None = None,
        harden: bool = True,
    ):
        if tick_period_s <= 0:
            raise ValueError("tick_period_s must be positive")
        self.planes = planes
        self.tick_period_s = tick_period_s
        self.forecaster = ForecastEnsemble(season_length=season_length_ticks)
        # Guardrails default ON (harden=True): a controller that crashes or
        # orders max fleet on one NaN is not a smaller controller, it is a
        # broken one. `harden=False` gives the un-guarded loop for study.
        self.sanitizer = sanitizer if sanitizer is not None else (
            SignalSanitizer() if harden else None
        )
        self.regime_detector = regime_detector if regime_detector is not None else (
            RegimeDetector() if harden else None
        )
        # The budget needs per-tick SLO outcomes the controller cannot
        # observe itself; it stays None unless the operator wires one in
        # and feeds it via `error_budget.record(violated)`.
        self.error_budget = error_budget
        self._pending_forecast1: float | None = None
        self.last_signal_reason = "ok"

    def tick(self, now: float, arrival_rate: float) -> dict[str, ScalingDecision]:
        """One control step. Returns each plane's decision by name."""
        # --- guardrail 1: never let raw telemetry touch the models.
        trusted = True
        if self.sanitizer is not None:
            sig = self.sanitizer.sanitize(arrival_rate)
            arrival_rate = sig.value
            trusted = sig.trusted
            self.last_signal_reason = sig.reason

        # --- guardrail 2: score the forecast the controller ACTED on last
        # tick, in sigmas, and integrate the one-sided evidence (CUSUM).
        # This must read sigma BEFORE forecaster.update() absorbs y, for the
        # same honesty reason HoltWinters measures its residual pre-update.
        in_panic = False
        if self.regime_detector is not None:
            if self._pending_forecast1 is not None:
                sigma_prev = max(self.forecaster.sigma, 1e-9)
                z = (arrival_rate - self._pending_forecast1) / sigma_prev
                in_panic = self.regime_detector.observe(z, trusted=trusted)
            else:
                in_panic = self.regime_detector.in_panic

        self.forecaster.update(arrival_rate)
        self._pending_forecast1 = self.forecaster.forecast(1)
        sigma = self.forecaster.sigma

        # --- headroom economics: burn the error budget -> buy insurance.
        budget_mult = (
            self.error_budget.headroom_multiplier()
            if self.error_budget is not None
            else 1.0
        )
        panic_mult = self.PANIC_HEADROOM_BOOST if in_panic else 1.0

        out: dict[str, ScalingDecision] = {}
        for plane in self.planes:
            # +1 tick: capacity must cover the window until the *next*
            # decision can also have taken effect, not just until now+lead.
            horizon = math.ceil(plane.provision_lead_s / self.tick_period_s) + 1
            peak = self.forecaster.forecast_max(horizon)
            # Never plan below what is arriving right now: forecasts can lag
            # reality at the start of an unforeseen surge, and the current
            # rate is the one demand number that is not a guess.
            k = plane.headroom_sigmas * budget_mult * panic_mult
            demand = max(arrival_rate, peak) + k * sigma
            plane.planned_demand = demand

            raw_target = plane.capacity_model(demand)
            if in_panic or not trusted:
                # Panic: the forecast is provably behind reality — releasing
                # capacity on its say-so is indefensible. Untrusted signal:
                # scale-down on patched data is equally indefensible. Both
                # cases pin the target at no-lower-than-current; scale-UP
                # remains fully armed.
                raw_target = max(raw_target, plane.policy.current)
            decision = plane.policy.decide(raw_target, now)
            plane.decision = decision
            out[plane.name] = decision
        return out

    @property
    def in_panic(self) -> bool:
        return self.regime_detector.in_panic if self.regime_detector else False


def make_default_planes(
    gpu_model: GpuBatchModel,
    search_mu: float,
    search_wait_slo_s: float,
    search_percentile: float = 0.99,
    gpu_lead_s: float = 90.0,
    search_lead_s: float = 20.0,
    max_gpus: int = 32,
    max_search_replicas: int = 64,
) -> list[PlaneSpec]:
    """The canonical two-plane setup.

    Note the built-in asymmetry: the GPU plane's lead time (~90 s: node
    allocation + image pull + weights load + CUDA init) is several times the
    search plane's (~20 s: process start + mmap an index shard). The GPU
    plane therefore plans further into the future — where the forecast is
    less certain — which is exactly why it also carries the headroom and the
    conservative scale-down policy.
    """
    embed_policy = ScalingPolicy(
        min_replicas=1,
        max_replicas=max_gpus,
        up_cooldown_s=10.0,
        down_cooldown_s=180.0,     # GPUs are expensive to *reacquire*, not
        down_stability_ticks=12,   # to hold for 3 more minutes
        max_down_step=1,
    )
    search_policy = ScalingPolicy(
        min_replicas=2,            # never one search replica: restart = outage
        max_replicas=max_search_replicas,
        up_cooldown_s=5.0,
        down_cooldown_s=60.0,
        down_stability_ticks=6,
        max_down_step=2,
    )
    return [
        PlaneSpec(
            name="embed-gpu",
            capacity_model=lambda lam: gpu_model.required_workers(lam),
            policy=embed_policy,
            provision_lead_s=gpu_lead_s,
            headroom_sigmas=2.0,
        ),
        PlaneSpec(
            name="search-ann",
            capacity_model=lambda lam: required_replicas_for_slo(
                lam, search_mu, search_wait_slo_s, search_percentile
            ),
            policy=search_policy,
            provision_lead_s=search_lead_s,
            headroom_sigmas=1.5,
        ),
    ]
