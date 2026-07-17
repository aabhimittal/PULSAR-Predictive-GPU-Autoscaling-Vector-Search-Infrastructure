"""Queueing math is the safety-critical core: test it against first
principles (closed forms for special cases, brute-force monotonicity),
not against itself."""

import math

import pytest

from pulsar.control.queueing import (
    GpuBatchModel,
    erlang_b,
    erlang_c,
    required_replicas_for_slo,
    wait_probability,
)


class TestErlangB:
    def test_single_server_closed_form(self):
        # B(1, a) = a / (1 + a) — textbook special case.
        for a in (0.1, 0.5, 1.0, 3.0):
            assert erlang_b(1, a) == pytest.approx(a / (1 + a))

    def test_zero_servers_blocks_everything(self):
        assert erlang_b(0, 1.0) == 1.0

    def test_monotone_decreasing_in_servers(self):
        vals = [erlang_b(c, 5.0) for c in range(1, 30)]
        assert all(x > y for x, y in zip(vals, vals[1:]))

    def test_stable_at_large_c(self):
        # The factorial closed form dies near c=170; the recurrence must not.
        assert 0.0 <= erlang_b(1000, 900.0) <= 1.0


class TestErlangC:
    def test_single_server_equals_rho(self):
        # M/M/1: P(wait) = rho. Sharp special case of the C formula.
        for rho in (0.2, 0.5, 0.9):
            assert erlang_c(1, rho) == pytest.approx(rho)

    def test_unstable_always_queues(self):
        assert erlang_c(4, 4.0) == 1.0
        assert erlang_c(4, 10.0) == 1.0

    def test_no_load_never_queues(self):
        assert erlang_c(4, 0.0) == 0.0

    def test_pooling_economy_of_scale(self):
        # Same 80% utilization: a bigger pool queues less. This property is
        # the whole reason Erlang-C beats a fixed utilization threshold.
        p_small = erlang_c(2, 1.6)
        p_large = erlang_c(20, 16.0)
        assert p_large < p_small


class TestWaitProbability:
    def test_matches_erlang_c_at_t_zero(self):
        assert wait_probability(3, 2.0, 1.0, 0.0) == pytest.approx(erlang_c(3, 2.0))

    def test_decays_exponentially(self):
        p1 = wait_probability(3, 2.0, 1.0, 0.5)
        p2 = wait_probability(3, 2.0, 1.0, 1.0)
        # log-linear: p2/p1 == exp(-(c*mu - lam) * 0.5)
        assert p2 / p1 == pytest.approx(math.exp(-(3 - 2) * 0.5))


class TestRequiredReplicas:
    def test_meets_slo_and_is_minimal(self):
        lam, mu, slo, pct = 100.0, 12.0, 0.05, 0.99
        c = required_replicas_for_slo(lam, mu, slo, pct)
        assert wait_probability(c, lam, mu, slo) <= 1 - pct
        assert wait_probability(c - 1, lam, mu, slo) > 1 - pct

    def test_stability_floor(self):
        # Even a lax SLO can never be met by an unstable system.
        c = required_replicas_for_slo(100.0, 10.0, slo_seconds=100.0)
        assert c >= 11  # a = 10 exactly -> need at least 11

    def test_zero_load_needs_one(self):
        assert required_replicas_for_slo(0.0, 10.0, 0.1) == 1


class TestGpuBatchModel:
    def test_throughput_increases_then_saturates(self):
        m = GpuBatchModel(alpha=0.010, beta=0.001, max_batch=128)
        t = [m.throughput(b) for b in (1, 8, 32, 128)]
        assert all(x < y for x, y in zip(t, t[1:]))
        # Asymptote: throughput can never exceed 1/beta.
        assert m.throughput(128) < 1.0 / m.beta

    def test_batch_1_pays_full_overhead(self):
        m = GpuBatchModel(alpha=0.010, beta=0.001)
        assert m.batch_latency(1) == pytest.approx(0.011)
        # Per-item cost at b=1 is ~10x the marginal cost — the batching win.
        assert (m.batch_latency(1) / 1) / m.beta > 10

    def test_required_workers_covers_demand(self):
        m = GpuBatchModel(alpha=0.012, beta=0.002, max_batch=32)
        lam = 900.0
        w = m.required_workers(lam, target_utilization=0.75)
        assert w * m.max_throughput * 0.75 >= lam
        assert (w - 1) * m.max_throughput * 0.75 < lam
