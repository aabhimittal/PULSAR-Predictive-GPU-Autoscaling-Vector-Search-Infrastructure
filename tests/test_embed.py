from pulsar.control.queueing import GpuBatchModel
from pulsar.embed.batcher import DynamicBatcher, EmbedRequest
from pulsar.embed.pool import ElasticGpuPool, WorkerState


class TestDynamicBatcher:
    def test_size_trigger(self):
        b = DynamicBatcher(max_batch=4, max_wait_s=10.0)
        for i in range(4):
            b.submit(EmbedRequest(i, arrival_time=0.0))
        assert b.ready(now=0.001)  # long max_wait, but batch is full
        assert len(b.drain(now=0.001)) == 4

    def test_time_trigger(self):
        b = DynamicBatcher(max_batch=64, max_wait_s=0.010)
        b.submit(EmbedRequest(0, arrival_time=0.0))
        assert not b.ready(now=0.005)
        assert b.ready(now=0.011)
        assert len(b.drain(now=0.011)) == 1

    def test_fifo_order(self):
        b = DynamicBatcher(max_batch=2, max_wait_s=1.0)
        for i in range(5):
            b.submit(EmbedRequest(i, arrival_time=float(i)))
        batch = b.drain(now=10.0)
        assert [r.request_id for r in batch] == [0, 1]

    def test_no_spurious_dispatch(self):
        b = DynamicBatcher()
        assert b.drain(now=100.0) == []


class TestElasticGpuPool:
    def make(self):
        return ElasticGpuPool(
            GpuBatchModel(alpha=0.01, beta=0.001, max_batch=8), startup_delay_s=90.0
        )

    def test_cold_start_delay_is_respected(self):
        pool = self.make()
        pool.scale_to(2, now=0.0)
        pool.advance(now=0.0)
        assert pool.ready_count == 0 and pool.provisioning_count == 2
        pool.advance(now=89.0)
        assert pool.ready_count == 0
        pool.advance(now=90.0)
        assert pool.ready_count == 2

    def test_no_dispatch_before_ready(self):
        pool = self.make()
        pool.scale_to(1, now=0.0)
        pool.advance(now=10.0)
        assert pool.try_dispatch(4, now=10.0) is None
        pool.advance(now=91.0)
        done_at = pool.try_dispatch(4, now=91.0)
        assert done_at is not None and done_at > 91.0

    def test_scale_to_counts_provisioning(self):
        # The anti-overshoot property: repeated scale_to(4) during cold
        # start must not keep ordering more workers.
        pool = self.make()
        for t in (0.0, 5.0, 10.0, 15.0):
            pool.scale_to(4, now=t)
            pool.advance(now=t)
        assert pool.provisioning_count == 4

    def test_scale_down_cancels_provisioning_first(self):
        pool = self.make()
        pool.scale_to(3, now=0.0)
        pool.advance(now=90.0)          # 3 ready
        pool.scale_to(5, now=100.0)     # +2 provisioning
        pool.scale_to(3, now=101.0)     # should cancel the 2 pending
        pool.advance(now=101.0)
        assert pool.provisioning_count == 0
        assert pool.ready_count == 3

    def test_drain_finishes_inflight_work(self):
        pool = self.make()
        pool.scale_to(1, now=0.0)
        pool.advance(now=90.0)
        pool.try_dispatch(8, now=90.0)   # busy until 90 + 0.018
        pool.scale_to(0, now=90.001)
        assert pool.count(WorkerState.DRAINING) == 1
        pool.advance(now=90.005)         # still mid-batch
        assert pool.count(WorkerState.DRAINING) == 1
        pool.advance(now=91.0)           # batch done -> reaped
        assert pool.count(WorkerState.DRAINING) == 0
