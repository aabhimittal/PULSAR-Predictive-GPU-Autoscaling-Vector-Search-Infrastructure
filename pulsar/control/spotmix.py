"""Spot/on-demand GPU mix: cheap capacity that can vanish, priced honestly.

Cloud GPUs come in two flavors: on-demand (reliable, expensive) and spot/
preemptible (60-90% cheaper, revocable with ~120 s notice, and revocations
are *correlated* — a capacity crunch in the zone takes a big slice of your
spot fleet at once, usually at peak, because that's when the zone is
short). Running embeddings entirely on-demand wastes most of the bill;
entirely on spot converts every zonal crunch into an outage.

``SpotMixPlanner`` splits the controller's replica target under one hard
invariant:

    on-demand capacity alone must cover the survivable-loss scenario —
    if a fraction `spot_loss_budget` of the spot fleet is preempted
    simultaneously, remaining capacity still serves the *baseline*
    (non-headroom) demand.

which yields (see plan()):  od >= target - od surviving spare, i.e. the
planner works backwards from "what must still be true after the worst
preemption we choose to defend against."

``PreemptiblePool`` composes two ElasticGpuPools and models the revocation
protocol: preempted workers get `preemption_notice_s` of drain (finish
in-flight batches, stop accepting), then vanish; replacements are ordered
immediately but pay the full cold start — which is exactly why the
planner, not the pool, must hold the safety invariant.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from pulsar.control.queueing import GpuBatchModel
from pulsar.embed.pool import ElasticGpuPool, WorkerState


@dataclass(frozen=True)
class MixDecision:
    on_demand: int
    spot: int
    reason: str

    @property
    def total(self) -> int:
        return self.on_demand + self.spot


@dataclass
class SpotMixPlanner:
    """Split a replica target between on-demand and spot.

    ``spot_loss_budget``: fraction of the spot fleet whose *simultaneous*
    loss the system must absorb without dropping baseline service. 0.5 is
    a defensible industrial default: full-zone spot wipeouts happen, but
    defending against 100% loss forfeits most of spot's savings — at that
    point you are paying for a full on-demand shadow fleet.

    ``min_on_demand``: an absolute floor (>= 1) so the plane always has
    revocation-proof capacity to serve trickle traffic and to bootstrap
    from, even when the target is tiny.
    """

    spot_loss_budget: float = 0.5
    min_on_demand: int = 1
    on_demand_hourly: float = 4.00    # L4/A10-class list price
    spot_hourly: float = 1.20

    def __post_init__(self) -> None:
        if not 0.0 <= self.spot_loss_budget <= 1.0:
            raise ValueError("spot_loss_budget must be in [0, 1]")
        if self.min_on_demand < 1:
            raise ValueError("min_on_demand must be >= 1")
        if self.spot_hourly > self.on_demand_hourly:
            raise ValueError("spot pricier than on-demand: just buy on-demand")

    def plan(self, target: int, baseline_target: int) -> MixDecision:
        """Split `target` replicas; `baseline_target` is how many replicas
        the *un-headroomed* demand needs (capacity model applied to the
        forecast without sigma padding).

        The invariant: after losing `loss_budget` of spot,

            od + (1 - loss_budget) * spot >= baseline_target

        Maximize spot subject to that (spot is cheaper), given
        od + spot = target:

            od >= (baseline_target - (1 - L) * target) / L
        """
        target = max(0, target)
        baseline = min(max(0, baseline_target), target)
        if target == 0:
            return MixDecision(0, 0, "zero-target")

        L = self.spot_loss_budget
        if L <= 0.0:
            # Nothing can be lost -> everything may ride spot except the floor.
            od = min(target, self.min_on_demand)
            return MixDecision(od, target - od, "no-loss-budgeted")
        if L >= 1.0:
            # Spot may vanish entirely -> on-demand alone carries baseline.
            od = min(target, max(self.min_on_demand, baseline))
            return MixDecision(od, target - od, "full-loss-defended")

        needed_od = math.ceil((baseline - (1.0 - L) * target) / L)
        od = min(target, max(self.min_on_demand, needed_od, 0))
        return MixDecision(od, target - od, "survivable-loss")

    def hourly_cost(self, mix: MixDecision) -> float:
        return mix.on_demand * self.on_demand_hourly + mix.spot * self.spot_hourly

    def savings_vs_all_on_demand(self, mix: MixDecision) -> float:
        full = mix.total * self.on_demand_hourly
        if full <= 0:
            return 0.0
        return 1.0 - self.hourly_cost(mix) / full


@dataclass
class PreemptiblePool:
    """Two ElasticGpuPools under one capacity view, with revocations.

    The composition (not inheritance) is deliberate: preemption is a
    property of the *procurement class*, not of the worker lifecycle, and
    both sub-pools reuse the existing PROVISIONING/READY/DRAINING machinery
    unchanged — a preemption IS a forced scale-down with a deadline.
    """

    model: GpuBatchModel
    startup_delay_s: float = 90.0
    preemption_notice_s: float = 120.0
    seed: int = 0

    on_demand: ElasticGpuPool = field(init=False)
    spot: ElasticGpuPool = field(init=False)
    _rng: random.Random = field(init=False)
    preemptions_total: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self.on_demand = ElasticGpuPool(self.model, self.startup_delay_s)
        self.spot = ElasticGpuPool(self.model, self.startup_delay_s)
        self._rng = random.Random(self.seed)

    def scale_to(self, mix: MixDecision, now: float) -> None:
        self.on_demand.scale_to(mix.on_demand, now)
        self.spot.scale_to(mix.spot, now)

    def advance(self, now: float) -> None:
        self.on_demand.advance(now)
        self.spot.advance(now)

    def preempt_spot(self, fraction: float, now: float) -> int:
        """Zone reclaims `fraction` of live spot workers. Returns count.

        Modeled as scale_to on the spot pool: pending orders are cancelled
        first and ready victims DRAIN — mirroring the real protocol, where
        the notice window lets in-flight batches finish. The pool does not
        auto-replace; replacement is the *controller's* next-tick decision,
        because in a real crunch immediately re-ordering spot in the same
        zone just buys another preemption.
        """
        live = self.spot.ready_count + self.spot.provisioning_count
        victims = int(math.ceil(live * min(1.0, max(0.0, fraction))))
        if victims <= 0:
            return 0
        self.spot.scale_to(live - victims, now)
        self.preemptions_total += victims
        return victims

    # ---------------------------------------------------------- read side

    @property
    def ready_count(self) -> int:
        return self.on_demand.ready_count + self.spot.ready_count

    def capacity(self, now: float) -> float:
        return self.on_demand.capacity(now) + self.spot.capacity(now)

    def try_dispatch(self, batch_size: int, now: float) -> float | None:
        """Prefer spot for work placement: preemption drains are graceful,
        so filling spot first costs nothing in reliability, while keeping
        on-demand workers at lower duty cycle preserves the pool that
        must absorb a revocation spike."""
        done = self.spot.try_dispatch(batch_size, now)
        if done is not None:
            return done
        return self.on_demand.try_dispatch(batch_size, now)
