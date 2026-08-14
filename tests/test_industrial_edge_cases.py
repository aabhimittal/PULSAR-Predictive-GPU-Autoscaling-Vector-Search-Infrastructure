"""Industrial edge cases: the failure modes that page people at 3am.

Each test encodes one production incident pattern and pins the behavior
PULSAR must exhibit under it. These are deliberately end-to-end-ish —
they exercise the wired controller, not just the leaf component — because
incidents live in the seams.
"""

import math

import numpy as np
import pytest

from pulsar.control.controller import PlaneSpec, PredictiveAutoscaler
from pulsar.control.guardrails import RegimeDetector, SignalSanitizer
from pulsar.control.policy import ScalingPolicy
from pulsar.control.queueing import (
    GpuBatchModel,
    erlang_c,
    required_replicas_for_slo,
)
from pulsar.embed.batcher import DynamicBatcher, EmbedRequest
from pulsar.forecast.ensemble import ForecastEnsemble
from pulsar.index.hnsw import HNSWIndex
from pulsar.sim.simulator import SimConfig, simulate
from pulsar.sim.workload import WorkloadModel


def make_controller(per_replica=100.0, max_replicas=32, **ctl_kw):
    plane = PlaneSpec(
        name="p",
        capacity_model=lambda lam: max(1, math.ceil(lam / per_replica)),
        policy=ScalingPolicy(
            min_replicas=1, max_replicas=max_replicas,
            up_cooldown_s=0.0, down_cooldown_s=30.0,
            down_stability_ticks=3, max_down_step=4,
        ),
        provision_lead_s=45.0,
        headroom_sigmas=1.0,
    )
    ctl = PredictiveAutoscaler([plane], season_length_ticks=48,
                               tick_period_s=5.0, **ctl_kw)
    return plane, ctl


# ---------------------------------------------------------------- telemetry


class TestTelemetryFailures:
    def test_nan_telemetry_does_not_crash_or_explode_fleet(self):
        """Incident: metrics relay divides by an empty window -> NaN qps."""
        plane, ctl = make_controller()
        for t in range(20):
            ctl.tick(t * 5.0, 200.0)
        before = plane.policy.current
        for t in range(20, 40):
            ctl.tick(t * 5.0, float("nan"))
        # Fleet is held, not zeroed (outage) and not maxed (bill shock).
        assert plane.policy.current == before
        assert ctl.last_signal_reason == "nan-held"

    def test_counter_reset_negative_rate_does_not_trigger_scale_down(self):
        """Incident: exporter restart makes the rate delta negative."""
        plane, ctl = make_controller()
        for t in range(20):
            ctl.tick(t * 5.0, 500.0)
        before = plane.policy.current
        for t in range(20, 30):
            ctl.tick(t * 5.0, -1e6)
        assert plane.policy.current >= before   # no down-move on garbage

    def test_scrape_artifact_spike_bounded(self):
        """Incident: one tick reads 1e9 qps (half-written counter)."""
        plane, ctl = make_controller(max_replicas=1000)
        for t in range(10):
            ctl.tick(t * 5.0, 100.0)
        ctl.tick(50.0, 1e9)
        # Clamped to ~8x last-good -> at most ~800 qps of planning + noise,
        # nowhere near the 1e7 replicas the raw value implies.
        assert plane.policy.current <= 50
        for t in range(11, 20):
            ctl.tick(t * 5.0, 100.0)   # artifact gone, system recovers

    def test_unhardened_controller_is_available_for_study(self):
        plane, ctl = make_controller(harden=False)
        assert ctl.sanitizer is None and ctl.regime_detector is None


# ------------------------------------------------------------ regime change


class TestRegimeChange:
    def test_panic_freezes_scale_down_during_unmodeled_surge(self):
        plane, ctl = make_controller()
        rng_load = [100.0] * 60 + [1500.0] * 40   # step change, no season
        panicked = False
        for i, lam in enumerate(rng_load):
            ctl.tick(i * 5.0, lam)
            if ctl.in_panic:
                panicked = True
                high_water = plane.policy.current
                break
        assert panicked, "sustained 15x step must trip CUSUM"
        # While panicking, a transient dip in the *forecasted* target must
        # not shrink the fleet.
        i0 = i + 1
        for j in range(i0, i0 + 10):
            ctl.tick(j * 5.0, 1500.0)
        assert plane.policy.current >= high_water

    def test_panic_ends_and_scale_down_resumes(self):
        plane, ctl = make_controller()
        t = 0.0
        for _ in range(40):
            ctl.tick(t, 1200.0); t += 5.0
        assert ctl.in_panic or plane.policy.current >= 12
        # Long calm at low rate: panic must clear and fleet must shrink.
        for _ in range(400):
            ctl.tick(t, 50.0); t += 5.0
        assert not ctl.in_panic
        assert plane.policy.current <= 3


# ------------------------------------------------------- capacity extremes


class TestCapacityExtremes:
    def test_sustained_overload_beyond_max_replicas(self):
        """Demand permanently exceeds the fleet cap: the controller must
        pin at max and stay numerically sane — not oscillate, not overflow."""
        plane, ctl = make_controller(per_replica=100.0, max_replicas=8)
        for t in range(500):
            out = ctl.tick(t * 5.0, 5000.0)   # needs 50, cap is 8
            assert out["p"].target == 8 or t < 3
        assert plane.policy.current == 8

    def test_weeks_of_zero_traffic(self):
        """Dev/staging pattern: literal zero for thousands of ticks."""
        plane, ctl = make_controller()
        for t in range(5000):
            ctl.tick(t * 5.0, 0.0)
        assert plane.policy.current == 1          # floor, not crash
        f = ctl.forecaster.forecast(10)
        assert math.isfinite(f) and f >= 0.0

    def test_erlang_at_industrial_scale(self):
        """A 2000-replica tier: the math must neither overflow nor stall."""
        c = required_replicas_for_slo(
            lam=150_000.0, mu=80.0, slo_seconds=0.02, percentile=0.999
        )
        assert 1875 < c < 2000        # floor is 1875; p99.9 adds a few
        assert 0.0 <= erlang_c(c, 150_000.0 / 80.0) <= 1.0

    def test_erlang_percentile_extremes(self):
        lo = required_replicas_for_slo(100.0, 10.0, 0.1, percentile=0.5)
        hi = required_replicas_for_slo(100.0, 10.0, 0.1, percentile=0.9999)
        assert lo <= hi
        with pytest.raises(ValueError):
            required_replicas_for_slo(100.0, 10.0, 0.1, percentile=1.0)

    def test_gpu_model_degenerate_batch_of_one(self):
        """max_batch=1 (e.g. huge sequence lengths): model must stay sane."""
        m = GpuBatchModel(alpha=0.05, beta=0.05, max_batch=1)
        assert m.max_throughput == pytest.approx(10.0)
        assert m.required_workers(95.0, target_utilization=1.0) == 10


# ------------------------------------------------------------- clock chaos


class TestClockAnomalies:
    def test_batcher_survives_backwards_clock(self):
        """NTP step: `now` moves backwards mid-flight."""
        b = DynamicBatcher(max_batch=4, max_wait_s=0.010)
        b.submit(EmbedRequest(0, arrival_time=100.0))
        assert not b.ready(now=99.0)      # negative age: just not ready
        assert b.drain(now=99.0) == []
        assert b.ready(now=100.011)       # clock recovers, deadline fires
        assert len(b.drain(now=100.011)) == 1

    def test_policy_survives_backwards_clock(self):
        """Cooldown arithmetic with time going backwards must not wedge
        the policy permanently."""
        p = ScalingPolicy(min_replicas=1, max_replicas=10,
                          up_cooldown_s=10.0, down_cooldown_s=10.0,
                          down_stability_ticks=2, max_down_step=5)
        p.decide(5, now=1000.0)
        p.decide(8, now=500.0)            # backwards jump: blocked by cooldown
        d = p.decide(8, now=1011.0)       # forward again: recovers
        assert d.changed and p.current == 8


# ------------------------------------------------------ index adversaries


class TestIndexAdversaries:
    def test_all_identical_vectors(self):
        """Dedup failure upstream: 500 copies of the same embedding.
        Every distance ties at 0; heaps must not corrupt, k results return."""
        index = HNSWIndex(8, M=4, ef_construction=16, seed=1)
        v = np.ones(8, dtype=np.float32)
        for i in range(500):
            index.add(i, v)
        res = index.search(v, k=10, ef=32)
        assert len(res) == 10
        assert all(d == pytest.approx(0.0, abs=1e-6) for _, d in res)

    def test_nan_vector_rejected_at_insert(self):
        index = HNSWIndex(4)
        bad = np.array([1.0, float("nan"), 0.0, 0.0], dtype=np.float32)
        with pytest.raises(ValueError, match="NaN"):
            index.add("bad", bad)
        assert len(index) == 0            # nothing half-inserted

    def test_nan_query_rejected(self):
        index = HNSWIndex(4)
        index.add(0, np.zeros(4))
        with pytest.raises(ValueError, match="NaN"):
            index.search(np.array([np.inf, 0, 0, 0]), k=1)

    def test_huge_magnitude_vectors(self):
        """Distances near float32 max: squared-L2 overflows to inf in
        float32; einsum accumulates and must still rank correctly because
        arithmetic happens after the subtraction. Pin: no crash, right id."""
        index = HNSWIndex(4, seed=2)
        index.add("far", np.full(4, 1e18, dtype=np.float64))
        index.add("near", np.ones(4))
        res = index.search(np.ones(4), k=1)
        assert res[0][0] == "near"

    def test_k_larger_than_index(self):
        index = HNSWIndex(4, seed=0)
        for i in range(3):
            index.add(i, np.random.default_rng(i).standard_normal(4))
        res = index.search(np.zeros(4), k=50)
        assert len(res) == 3              # returns what exists, no error


# --------------------------------------------------- model misspecification


class TestModelMisspecification:
    def test_wrong_season_length_degrades_gracefully(self):
        """Operator configures a 48-tick season; real period is 40. The
        ensemble must not do worse than ~naive: weights shift away from
        the misspecified Holt-Winters."""
        wrong = ForecastEnsemble(season_length=48)
        y = lambda t: 100.0 + 50.0 * math.sin(2 * math.pi * t / 40.0)
        errs_wrong = 0.0
        errs_naive = 0.0
        last = y(0)
        for t in range(1, 400):
            errs_wrong += abs(wrong.forecast(1) - y(t)) if t > 48 else 0.0
            errs_naive += abs(last - y(t)) if t > 48 else 0.0
            wrong.update(y(t))
            last = y(t)
        assert errs_wrong <= errs_naive * 1.25
        # And HW must NOT be dominating the blend on data it cannot model.
        assert wrong.weights()[2] < 0.6

    def test_dst_style_phase_jump(self):
        """A one-hour phase shift in the pattern (DST, region failover):
        forecasts must recover within a couple of seasons, not diverge."""
        ens = ForecastEnsemble(season_length=48)
        y = lambda t, phase: 100.0 + 50.0 * math.sin(2 * math.pi * (t + phase) / 48.0)
        for t in range(48 * 6):
            ens.update(y(t, 0.0))
        for t in range(48 * 6, 48 * 9):
            ens.update(y(t, 12.0))        # quarter-period jump
        errs = []
        for t in range(48 * 9, 48 * 10):
            errs.append(abs(ens.forecast(1) - y(t, 12.0)))
            ens.update(y(t, 12.0))
        assert sum(errs) / len(errs) < 15.0   # amplitude 50: re-locked


# -------------------------------------------------------- closed-loop chaos


class TestClosedLoopChaos:
    def test_hardened_sim_still_beats_reactive(self):
        """The headline claim must survive with guardrails active (the
        sim's predictive brain now includes sanitizer + regime detector)."""
        cfg = SimConfig(duration_s=3600.0)

        def wl():
            return WorkloadModel(base_qps=80.0, peak_qps=700.0,
                                 day_length_s=1800.0, seed=23)

        reactive = simulate("reactive", wl(), cfg)
        predictive = simulate("predictive", wl(), cfg)
        assert predictive.violation_seconds <= reactive.violation_seconds
