"""Closed-loop fluid simulation: reactive vs predictive scaling.

Modeling choice — fluid queues, not discrete events. Each plane is a
backlog integrator:

    backlog += arrivals - min(backlog + arrivals, capacity * dt)

A discrete-event simulation of every request would be more granular but
adds nothing to the question under study (does capacity arrive before
demand does?), and the fluid model makes the two controllers exactly
comparable: same plant equations, same seeds, same workload trace — the
*only* varied factor is the scaling logic.

Latency is derived from the backlog: the newest item in a FIFO fluid queue
waits backlog/capacity seconds. That figure plus deterministic service
time (batch latency, ANN traversal) plus the search plane's Erlang-C p99
wait gives a per-tick end-to-end p99 estimate, which is scored against the
SLO to produce violation-seconds — the headline metric.

The plant applies the real-world constraint that motivates the project:
capacity ordered now becomes usable ``startup_delay`` seconds later
(90 s for a GPU worker, 20 s for a search replica). During that window a
reactive controller is already drowning; a predictive one ordered early.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from pulsar.control.controller import PredictiveAutoscaler, make_default_planes
from pulsar.control.queueing import GpuBatchModel, erlang_c
from pulsar.sim.workload import WorkloadModel


# --------------------------------------------------------------------- plant


class LaggedPool:
    """Replica pool where scale-up takes `startup_delay` seconds.

    The fluid-model counterpart of embed.pool.ElasticGpuPool: it keeps the
    lifecycle (ordered -> ready after delay; scale-down cancels pending
    before releasing ready) without per-batch dispatch, which the fluid
    plant doesn't need.
    """

    def __init__(self, initial: int, startup_delay_s: float):
        self.ready = initial
        self.pending: list[float] = []   # ready_at timestamps
        self.delay = startup_delay_s

    @property
    def live(self) -> int:
        """Replicas being paid for: ready + still provisioning."""
        return self.ready + len(self.pending)

    def scale_to(self, target: int, now: float) -> None:
        if target > self.live:
            self.pending.extend(now + self.delay for _ in range(target - self.live))
        elif target < self.live:
            shed = self.live - target
            # Cancel undelivered capacity first — it is free to cancel and
            # was ordered most recently (LIFO), so cancel the latest orders.
            cancel = min(shed, len(self.pending))
            if cancel:
                self.pending.sort()
                del self.pending[-cancel:]
            self.ready -= shed - cancel

    def advance(self, now: float) -> None:
        arrived = sum(1 for t in self.pending if t <= now)
        if arrived:
            self.pending = [t for t in self.pending if t > now]
            self.ready += arrived


@dataclass
class PlaneState:
    pool: LaggedPool
    backlog: float = 0.0                 # requests waiting, fluid
    replica_seconds: float = 0.0         # cost integral (live replicas)

    def step(self, arrivals: float, capacity_per_replica: float, dt: float) -> float:
        """Advance one tick; returns requests completed this tick."""
        capacity = self.pool.ready * capacity_per_replica * dt
        work = self.backlog + arrivals
        done = min(work, capacity)
        self.backlog = work - done
        self.replica_seconds += self.pool.live * dt
        return done

    def wait_estimate(self, capacity_per_replica: float) -> float:
        """Seconds the newest arrival will wait: backlog / drain rate."""
        rate = self.pool.ready * capacity_per_replica
        if rate <= 0:
            # No ready capacity and work waiting = unbounded wait; return a
            # large sentinel rather than inf so downstream sums stay finite.
            return 600.0 if self.backlog > 0 else 0.0
        return self.backlog / rate


# ---------------------------------------------------------------- controllers


class ReactiveScaler:
    """Kubernetes-HPA-style utilization tracker — the baseline.

    desired = ceil(current_ready * observed_utilization / target_utilization)

    with HPA's standard guards: a scale-down stabilization window (use the
    max desired over the window) and a tolerance band around 1.0 to avoid
    flapping. The structural weaknesses this baseline exhibits are the ones
    HPA really has for GPU workloads:

    1. It reacts to *measured* utilization, so it cannot act before load
       exists (no lead-time compensation), and
    2. utilization saturates at 1.0 — once the pool is drowning, the
       signal cannot say *how much* extra capacity is needed, so scale-up
       proceeds in multiplicative steps of at most 1/target_util per
       sync period, each paying the full cold-start.
    """

    def __init__(
        self,
        target_utilization: float = 0.7,
        sync_period_s: float = 15.0,
        down_window_s: float = 120.0,
        min_replicas: int = 1,
        max_replicas: int = 64,
        tolerance: float = 0.1,
    ):
        self.target_util = target_utilization
        self.sync_period = sync_period_s
        self.down_window = down_window_s
        self.min_replicas = min_replicas
        self.max_replicas = max_replicas
        self.tolerance = tolerance
        self._last_sync = -1e18
        self._desired_history: list[tuple[float, int]] = []
        self.current = min_replicas

    def tick(self, now: float, demand: float, capacity_per_replica: float) -> int:
        if now - self._last_sync < self.sync_period:
            return self.current
        self._last_sync = now

        ready_capacity = max(1e-9, self.current * capacity_per_replica)
        # Real HPA reads busy-fraction metrics, which cannot exceed 1 no
        # matter how deep the queue is. min(...) reproduces that saturation.
        utilization = min(1.0, demand / ready_capacity)
        ratio = utilization / self.target_util
        if abs(ratio - 1.0) <= self.tolerance:
            desired = self.current
        else:
            desired = math.ceil(self.current * ratio)
        desired = min(self.max_replicas, max(self.min_replicas, desired))

        # Scale-down stabilization: only fall to the max desired seen over
        # the trailing window (HPA's --downscale-stabilization).
        self._desired_history.append((now, desired))
        cutoff = now - self.down_window
        self._desired_history = [(t, d) for t, d in self._desired_history if t >= cutoff]
        floor = max(d for _, d in self._desired_history)
        self.current = max(desired, min(self.current, floor)) if desired < self.current else desired
        self.current = min(self.max_replicas, max(self.min_replicas, self.current))
        return self.current


# ------------------------------------------------------------------- harness


@dataclass
class SimConfig:
    duration_s: float = 4800.0            # two compressed "days"
    dt: float = 1.0
    control_period_s: float = 5.0

    gpu_model: GpuBatchModel = field(
        default_factory=lambda: GpuBatchModel(alpha=0.012, beta=0.002, max_batch=32)
    )
    gpu_startup_s: float = 90.0
    search_startup_s: float = 20.0
    search_mu: float = 125.0              # queries/s per replica (8 ms service)
    search_service_s: float = 0.008
    slo_end_to_end_s: float = 0.300       # p99 budget, embed + search
    search_wait_slo_s: float = 0.050
    max_gpus: int = 32
    max_search: int = 64


@dataclass
class SimResult:
    name: str
    violation_seconds: float = 0.0
    gpu_seconds: float = 0.0
    search_replica_seconds: float = 0.0
    peak_backlog: float = 0.0
    p99_series: list[float] = field(default_factory=list)
    gpu_series: list[int] = field(default_factory=list)
    search_series: list[int] = field(default_factory=list)
    demand_series: list[float] = field(default_factory=list)

    @property
    def gpu_hours(self) -> float:
        return self.gpu_seconds / 3600.0


def _search_p99_wait(replicas: int, lam: float, mu: float) -> float:
    """Erlang-C p99 queueing wait for the search plane at current sizing.

    Inverts P(W > t) = C * exp(-(c*mu - lam) t) at the 99th percentile:
    t99 = ln(C / 0.01) / (c*mu - lam), zero when even waiting at all is
    rarer than 1%.
    """
    if replicas <= 0:
        return 600.0
    a = lam / mu
    if a >= replicas:
        return 600.0
    c_prob = erlang_c(replicas, a)
    if c_prob <= 0.01:
        return 0.0
    return math.log(c_prob / 0.01) / (replicas * mu - lam)


def simulate(
    controller_name: str,
    workload: WorkloadModel,
    cfg: SimConfig,
) -> SimResult:
    """Run one controller against the two-plane plant. Same plant, same
    workload trace (same seed) for every controller — only the brain varies.
    """
    gpu_mu = cfg.gpu_model.max_throughput
    embed = PlaneState(LaggedPool(1, cfg.gpu_startup_s))
    search = PlaneState(LaggedPool(2, cfg.search_startup_s))

    season_ticks = int(workload.day_length_s / cfg.control_period_s)
    if controller_name == "predictive":
        planes = make_default_planes(
            gpu_model=cfg.gpu_model,
            search_mu=cfg.search_mu,
            search_wait_slo_s=cfg.search_wait_slo_s,
            gpu_lead_s=cfg.gpu_startup_s,
            search_lead_s=cfg.search_startup_s,
            max_gpus=cfg.max_gpus,
            max_search_replicas=cfg.max_search,
        )
        brain = PredictiveAutoscaler(
            planes, season_length_ticks=season_ticks, tick_period_s=cfg.control_period_s
        )
    elif controller_name == "reactive":
        gpu_hpa = ReactiveScaler(max_replicas=cfg.max_gpus)
        search_hpa = ReactiveScaler(min_replicas=2, max_replicas=cfg.max_search)
    else:
        raise ValueError(f"unknown controller: {controller_name}")

    result = SimResult(name=controller_name)
    rate_window: list[float] = []   # arrivals of recent ticks -> lambda estimate
    window_ticks = max(1, int(10.0 / cfg.dt))

    next_control = 0.0
    t = 0.0
    while t < cfg.duration_s:
        arrivals = workload.arrivals(t, cfg.dt)
        rate_window.append(arrivals / cfg.dt)
        if len(rate_window) > window_ticks:
            rate_window.pop(0)
        observed_rate = sum(rate_window) / len(rate_window)

        # ---- control (every control_period, on observed rate only: both
        # controllers see identical, causally available information)
        if t >= next_control:
            next_control = t + cfg.control_period_s
            if controller_name == "predictive":
                decisions = brain.tick(t, observed_rate)
                embed.pool.scale_to(decisions["embed-gpu"].target, t)
                search.pool.scale_to(decisions["search-ann"].target, t)
            else:
                embed.pool.scale_to(
                    gpu_hpa.tick(t, observed_rate, gpu_mu), t
                )
                search.pool.scale_to(
                    search_hpa.tick(t, observed_rate, cfg.search_mu), t
                )

        # ---- plant
        embed.pool.advance(t)
        search.pool.advance(t)
        embedded = embed.step(arrivals, gpu_mu, cfg.dt)
        search.step(embedded, cfg.search_mu, cfg.dt)

        # ---- score
        embed_wait = embed.wait_estimate(gpu_mu)
        search_wait = max(
            search.wait_estimate(cfg.search_mu),
            _search_p99_wait(search.pool.ready, observed_rate, cfg.search_mu),
        )
        p99 = (
            embed_wait
            + cfg.gpu_model.batch_latency(cfg.gpu_model.max_batch)
            + search_wait
            + cfg.search_service_s
        )
        if p99 > cfg.slo_end_to_end_s:
            result.violation_seconds += cfg.dt
        result.peak_backlog = max(result.peak_backlog, embed.backlog + search.backlog)
        result.p99_series.append(p99)
        result.gpu_series.append(embed.pool.ready)
        result.search_series.append(search.pool.ready)
        result.demand_series.append(observed_rate)

        t += cfg.dt

    result.gpu_seconds = embed.replica_seconds
    result.search_replica_seconds = search.replica_seconds
    return result
