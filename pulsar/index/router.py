"""Query routing across search replicas: power-of-two-choices.

When the autoscaler adds search replicas, something must actually spread
queries across them. Uniform random routing leaves stragglers: with n
replicas and m in-flight queries, the most loaded replica holds
Theta(log n / log log n) extra work. Sampling *two* replicas and picking
the less loaded one collapses that gap to Theta(log log n) — an
exponential improvement for one extra RTT-free comparison (Mitzenmacher's
"power of two choices"). Full least-loaded routing would need a global
view that goes stale under exactly the burst conditions that matter;
two random probes need only each candidate's own counter.

Tail latency is the whole game here: p99 search latency is set by the
unluckiest replica, so the router and the autoscaler are two halves of the
same SLO defense — the autoscaler sizes the pool, the router keeps the
load even enough that the Erlang-C model's "identical servers" assumption
stays approximately true.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field


@dataclass
class SearchReplica:
    replica_id: int
    inflight: int = 0        # queries currently executing here
    served: int = 0

    def begin(self) -> None:
        self.inflight += 1

    def finish(self) -> None:
        if self.inflight <= 0:
            raise RuntimeError("finish() without matching begin()")
        self.inflight -= 1
        self.served += 1


@dataclass
class QueryRouter:
    seed: int = 0
    _replicas: dict[int, SearchReplica] = field(default_factory=dict, init=False)
    _next_id: int = field(default=0, init=False)
    _rng: random.Random = field(init=False)

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)

    def add_replica(self) -> SearchReplica:
        r = SearchReplica(self._next_id)
        self._replicas[self._next_id] = r
        self._next_id += 1
        return r

    def remove_replica(self, replica_id: int) -> None:
        # The caller is responsible for draining; the router just stops
        # sending new work (removal here == removed from candidate set).
        self._replicas.pop(replica_id, None)

    def __len__(self) -> int:
        return len(self._replicas)

    def route(self) -> SearchReplica:
        """Pick a replica for one query and mark it in-flight."""
        if not self._replicas:
            raise RuntimeError("no replicas registered")
        replicas = list(self._replicas.values())
        if len(replicas) == 1:
            choice = replicas[0]
        else:
            # Sample two *distinct* replicas; ties break uniformly at
            # random (breaking ties by id would systematically pile early
            # ids with work when the pool is idle).
            a, b = self._rng.sample(replicas, 2)
            if a.inflight == b.inflight:
                choice = a if self._rng.random() < 0.5 else b
            else:
                choice = a if a.inflight < b.inflight else b
        choice.begin()
        return choice
