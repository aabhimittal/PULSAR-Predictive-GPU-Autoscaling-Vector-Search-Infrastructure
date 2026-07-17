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

    def __init__(
        self,
        planes: list[PlaneSpec],
        season_length_ticks: int,
        tick_period_s: float = 5.0,
    ):
        if tick_period_s <= 0:
            raise ValueError("tick_period_s must be positive")
        self.planes = planes
        self.tick_period_s = tick_period_s
        self.forecaster = ForecastEnsemble(season_length=season_length_ticks)

    def tick(self, now: float, arrival_rate: float) -> dict[str, ScalingDecision]:
        """One control step. Returns each plane's decision by name."""
        self.forecaster.update(arrival_rate)
        sigma = self.forecaster.sigma

        out: dict[str, ScalingDecision] = {}
        for plane in self.planes:
            # +1 tick: capacity must cover the window until the *next*
            # decision can also have taken effect, not just until now+lead.
            horizon = math.ceil(plane.provision_lead_s / self.tick_period_s) + 1
            peak = self.forecaster.forecast_max(horizon)
            # Never plan below what is arriving right now: forecasts can lag
            # reality at the start of an unforeseen surge, and the current
            # rate is the one demand number that is not a guess.
            demand = max(arrival_rate, peak) + plane.headroom_sigmas * sigma
            plane.planned_demand = demand

            raw_target = plane.capacity_model(demand)
            decision = plane.policy.decide(raw_target, now)
            plane.decision = decision
            out[plane.name] = decision
        return out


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
