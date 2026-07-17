"""Dynamic batcher: the component that makes GPUs worth scaling.

A GPU running batch size 1 wastes almost all of its arithmetic on the fixed
per-batch overhead (see GpuBatchModel: latency alpha + beta*b means a
1-item batch pays all of alpha for one item's beta of useful work). The
batcher aggregates concurrent requests into one kernel launch, trading a
bounded amount of queueing delay for an order of magnitude of throughput.

Two triggers close a batch, whichever fires first:

- **size trigger**: `max_batch` requests are waiting -> dispatch now; the
  batch cannot get any better, only older.
- **time trigger**: the oldest waiting request has been queued for
  `max_wait_s` -> dispatch whatever we have. This bounds the latency cost
  of batching at exactly max_wait_s regardless of traffic level, which is
  what lets us promise a latency budget decomposition
  (batch wait <= max_wait_s) + (batch service = alpha + beta*b).

The tension: bigger max_wait -> fuller batches -> cheaper per item, but a
hard latency floor at low traffic. Production systems pick max_wait as a
small fraction (10-20%) of the end-to-end latency budget.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


@dataclass(frozen=True)
class EmbedRequest:
    request_id: int
    arrival_time: float
    n_tokens: int = 32   # payload size; a real system batches by token budget


@dataclass
class DynamicBatcher:
    max_batch: int = 64
    max_wait_s: float = 0.010

    _queue: deque[EmbedRequest] = field(default_factory=deque, init=False)

    def submit(self, req: EmbedRequest) -> None:
        self._queue.append(req)

    def __len__(self) -> int:
        return len(self._queue)

    @property
    def oldest_wait(self) -> float | None:
        """Age callback: how long has the head request been waiting?

        Returned as a closure over `now` at call sites via next_deadline();
        exposed for monitoring.
        """
        return self._queue[0].arrival_time if self._queue else None

    def ready(self, now: float) -> bool:
        """Should a batch be dispatched right now?"""
        if not self._queue:
            return False
        if len(self._queue) >= self.max_batch:
            return True
        return (now - self._queue[0].arrival_time) >= self.max_wait_s

    def next_deadline(self) -> float | None:
        """Absolute time at which the time trigger will fire, or None.

        An event-driven host uses this to sleep precisely instead of
        polling: sleep until min(next_deadline, next arrival).
        """
        if not self._queue:
            return None
        return self._queue[0].arrival_time + self.max_wait_s

    def drain(self, now: float) -> list[EmbedRequest]:
        """Remove and return one batch if a trigger has fired, else [].

        FIFO order is load-bearing: the time trigger's guarantee ("no
        request waits more than max_wait_s in the batcher") only holds if
        the oldest request is always in the next batch out.
        """
        if not self.ready(now):
            return []
        batch = []
        while self._queue and len(batch) < self.max_batch:
            batch.append(self._queue.popleft())
        return batch
