"""Elastic pool of (simulated) GPU embedding workers.

The single most important number in this file is ``startup_delay_s``. A GPU
replica is not capacity the moment you ask for it: the node must be
allocated, the container image pulled, model weights loaded to VRAM, the
CUDA context and graphs initialized. That 60-180 s gap is the entire
argument for predictive scaling — a reactive autoscaler discovers demand,
orders capacity, and then eats the whole cold-start at maximum queue depth.

The pool models each worker's lifecycle explicitly:

    PROVISIONING --(startup_delay elapses)--> READY --(scale down)--> DRAINING
    DRAINING --(in-flight batch finishes)--> gone

Scale-down drains instead of killing: a worker mid-batch holds user
requests, and terminating it would turn a cost optimization into errors.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field

from pulsar.control.queueing import GpuBatchModel


class WorkerState(enum.Enum):
    PROVISIONING = "provisioning"
    READY = "ready"
    DRAINING = "draining"


@dataclass
class _Worker:
    worker_id: int
    state: WorkerState
    ready_at: float               # when PROVISIONING completes
    busy_until: float = 0.0       # end of the batch currently on the GPU

    def is_available(self, now: float) -> bool:
        return self.state is WorkerState.READY and now >= self.busy_until


@dataclass
class ElasticGpuPool:
    model: GpuBatchModel
    startup_delay_s: float = 90.0

    _workers: dict[int, _Worker] = field(default_factory=dict, init=False)
    _next_id: int = field(default=0, init=False)
    _items_processed: int = field(default=0, init=False)
    _busy_time: float = field(default=0.0, init=False)

    # ------------------------------------------------------------- scaling

    def scale_to(self, target: int, now: float) -> None:
        """Reconcile pool size toward `target` ready-or-provisioning workers.

        Counting PROVISIONING workers toward the target is essential:
        otherwise every tick during a cold-start would order yet another
        replica ("I asked for 4, only 1 is ready, order 3 more") and the
        pool would overshoot by the ratio lead_time / tick_period.
        """
        live = [
            w for w in self._workers.values() if w.state is not WorkerState.DRAINING
        ]
        delta = target - len(live)
        if delta > 0:
            for _ in range(delta):
                w = _Worker(
                    worker_id=self._next_id,
                    state=WorkerState.PROVISIONING,
                    ready_at=now + self.startup_delay_s,
                )
                self._workers[self._next_id] = w
                self._next_id += 1
        elif delta < 0:
            # Shed provisioning workers first (they hold no cache, no
            # in-flight work — cancelling them is free), then the most
            # recently added ready workers (LIFO keeps the longest-warm
            # caches alive).
            live.sort(
                key=lambda w: (w.state is WorkerState.READY, -w.worker_id)
            )
            for w in live[: -delta]:
                if w.state is WorkerState.PROVISIONING:
                    del self._workers[w.worker_id]
                else:
                    w.state = WorkerState.DRAINING

    # ------------------------------------------------------------ dispatch

    def advance(self, now: float) -> None:
        """Promote provisioned workers; reap drained ones."""
        done_draining = []
        for w in self._workers.values():
            if w.state is WorkerState.PROVISIONING and now >= w.ready_at:
                w.state = WorkerState.READY
            elif w.state is WorkerState.DRAINING and now >= w.busy_until:
                done_draining.append(w.worker_id)
        for wid in done_draining:
            del self._workers[wid]

    def try_dispatch(self, batch_size: int, now: float) -> float | None:
        """Assign a batch to an idle READY worker.

        Returns the batch completion time, or None if no worker is free.
        Picks the *least* recently used available worker (lowest busy_until)
        to spread thermal load — and, more importantly for the sim, to make
        capacity accounting independent of dict iteration order.
        """
        candidates = [w for w in self._workers.values() if w.is_available(now)]
        if not candidates:
            return None
        worker = min(candidates, key=lambda w: (w.busy_until, w.worker_id))
        latency = self.model.batch_latency(batch_size)
        worker.busy_until = now + latency
        self._items_processed += batch_size
        self._busy_time += latency
        return worker.busy_until

    # ------------------------------------------------------------- metrics

    def count(self, state: WorkerState) -> int:
        return sum(1 for w in self._workers.values() if w.state is state)

    @property
    def ready_count(self) -> int:
        return self.count(WorkerState.READY)

    @property
    def provisioning_count(self) -> int:
        return self.count(WorkerState.PROVISIONING)

    def capacity(self, now: float) -> float:
        """Items/s the pool can absorb right now (READY workers only)."""
        return self.ready_count * self.model.max_throughput

    @property
    def items_processed(self) -> int:
        return self._items_processed
