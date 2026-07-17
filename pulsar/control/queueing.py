"""Capacity models: Erlang-C for the search plane, a batching throughput
model for the GPU embedding plane.

The point of using queueing theory instead of a utilization threshold
("scale up at 70% CPU") is that utilization thresholds encode the wrong
invariant. The SLO is about *latency*, and the relationship between
utilization and queueing delay is violently nonlinear: an M/M/c system at
70% utilization with c=2 has a completely different wait distribution than
one at 70% with c=40 (big pools tolerate much higher utilization at the
same latency — the statistical economy of scale). Erlang-C computes the
replica count from the latency target directly, so the controller scales
to what the SLO actually requires at every pool size.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


def erlang_b(c: int, a: float) -> float:
    """Erlang-B blocking probability for c servers at offered load a=lambda/mu.

    Computed with the standard numerically-stable recurrence

        B(0, a) = 1
        B(c, a) = a * B(c-1, a) / (c + a * B(c-1, a))

    rather than the closed form (a^c / c!) / sum(a^k / k!), whose factorials
    overflow float64 around c ~ 170. The recurrence is exact, O(c), and every
    intermediate stays in [0, 1].
    """
    if c < 0:
        raise ValueError("c must be >= 0")
    if a < 0:
        raise ValueError("offered load must be >= 0")
    b = 1.0
    for k in range(1, c + 1):
        b = a * b / (k + a * b)
    return b


def erlang_c(c: int, a: float) -> float:
    """Erlang-C: probability an arrival must queue in an M/M/c system.

    Derived from Erlang-B via  C = B / (1 - rho * (1 - B)),  rho = a / c.
    Only defined for a stable system (a < c); an unstable system queues
    with probability 1, which is what we return so callers can treat the
    output uniformly as "P(wait > 0)".
    """
    if c <= 0:
        return 1.0
    if a <= 0:
        return 0.0
    if a >= c:
        return 1.0
    b = erlang_b(c, a)
    rho = a / c
    return b / (1.0 - rho * (1.0 - b))


def wait_probability(c: int, lam: float, mu: float, t: float) -> float:
    """P(queueing wait > t) for M/M/c: ErlangC * exp(-(c*mu - lambda) * t).

    The conditional wait (given you wait) is exponential with rate
    c*mu - lambda — the pool's spare service capacity. This is the tail
    formula the SLO check inverts.
    """
    if lam <= 0:
        return 0.0
    a = lam / mu
    if a >= c:
        return 1.0
    return erlang_c(c, a) * math.exp(-(c * mu - lam) * t)


def required_replicas_for_slo(
    lam: float,
    mu: float,
    slo_seconds: float,
    percentile: float = 0.99,
    max_replicas: int = 4096,
) -> int:
    """Smallest c such that P(wait > slo_seconds) <= 1 - percentile.

    Linear scan upward from the stability floor ceil(a). A binary search is
    tempting but pointless: the answer is almost always within a few servers
    of the floor (Erlang-C falls off a cliff once c exceeds a), so the scan
    terminates in a handful of iterations.

    Note this budgets the SLO against *queueing wait*; the caller must
    subtract expected service time from its end-to-end latency budget before
    passing slo_seconds here.
    """
    if lam <= 0:
        return 1
    if mu <= 0:
        raise ValueError("mu must be positive")
    if not 0.0 < percentile < 1.0:
        raise ValueError("percentile must be in (0, 1)")
    tail_budget = 1.0 - percentile
    a = lam / mu
    c = max(1, math.ceil(a + 1e-9))
    # ceil(a) can still mean rho == 1 when a is an exact integer -> unstable.
    if c <= a:
        c += 1
    while c <= max_replicas:
        if wait_probability(c, lam, mu, slo_seconds) <= tail_budget:
            return c
        c += 1
    return max_replicas


@dataclass(frozen=True)
class GpuBatchModel:
    """Throughput/latency model for one GPU worker doing dynamic batching.

    A batch of b items takes  alpha + beta * b  seconds:

    - ``alpha`` is the fixed per-batch cost: kernel launches, host<->device
      transfer setup, attention over padding. Empirically 5-20 ms for
      transformer encoders.
    - ``beta`` is the marginal per-item cost once the GPU is saturated with
      work.

    This linear model is the standard first-order fit for inference batching
    and it produces the defining economics of the GPU plane: per-item cost
    (alpha + beta*b)/b *falls* with batch size, so throughput rises steeply
    then saturates at 1/beta. Batching is why the embedding plane must be
    scaled on a throughput model rather than Erlang-C — service time is not
    i.i.d. exponential per item; items are served in correlated groups.
    """

    alpha: float = 0.012   # 12 ms fixed batch overhead
    beta: float = 0.0011   # ~1.1 ms marginal per item
    max_batch: int = 64    # memory-bound ceiling for the model + card

    def batch_latency(self, b: int) -> float:
        if b < 1:
            raise ValueError("batch size must be >= 1")
        return self.alpha + self.beta * b

    def throughput(self, b: int) -> float:
        """Items/second for one worker running back-to-back batches of b."""
        return b / self.batch_latency(b)

    @property
    def max_throughput(self) -> float:
        return self.throughput(self.max_batch)

    def required_workers(self, lam: float, target_utilization: float = 0.75) -> int:
        """Workers needed to serve lam items/s at bounded utilization.

        ``target_utilization`` is the knob that trades cost for latency
        headroom: at rho -> 1 the queue in front of the batcher grows
        without bound, and unlike the search plane there is no Erlang-C
        closed form for batch service, so we hold utilization at a level
        where the batcher's own wait (bounded by max_wait) dominates.
        """
        if not 0.0 < target_utilization <= 1.0:
            raise ValueError("target_utilization must be in (0, 1]")
        if lam <= 0:
            return 1
        return max(1, math.ceil(lam / (self.max_throughput * target_utilization)))
