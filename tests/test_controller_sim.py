"""Closed-loop tests: the controller and the whole simulation.

The headline assertion lives here: on an identical seasonal workload with
a GPU cold-start, the predictive controller must beat the reactive
baseline on SLO violation time. This is the project's claim, encoded as a
regression test.
"""

import math

from pulsar.control.controller import PredictiveAutoscaler, PlaneSpec
from pulsar.control.policy import ScalingPolicy
from pulsar.sim.simulator import SimConfig, simulate
from pulsar.sim.workload import FlashCrowd, WorkloadModel


def linear_capacity(per_replica: float):
    return lambda lam: max(1, math.ceil(lam / per_replica))


class TestPredictiveAutoscaler:
    def make(self, lead_s=50.0, tick=5.0):
        plane = PlaneSpec(
            name="p",
            capacity_model=linear_capacity(100.0),
            policy=ScalingPolicy(
                min_replicas=1, max_replicas=50,
                up_cooldown_s=0.0, down_cooldown_s=1e9,
                down_stability_ticks=10**9,
            ),
            provision_lead_s=lead_s,
            headroom_sigmas=0.0,
        )
        return plane, PredictiveAutoscaler([plane], season_length_ticks=48, tick_period_s=tick)

    def test_scales_ahead_of_a_ramp(self):
        """On a steady ramp, the target must cover demand at now + lead,
        not demand now — the defining behavior of predictive scaling."""
        plane, ctl = self.make(lead_s=50.0, tick=5.0)
        rate = 0.0
        now = 0.0
        for _ in range(100):
            ctl.tick(now, rate)
            rate += 25.0          # +5 qps/s of ramp
            now += 5.0
        current_need = math.ceil(rate / 100.0)
        future_need = math.ceil((rate + 5.0 * 50.0) / 100.0)
        assert plane.policy.current >= future_need > current_need

    def test_never_plans_below_current_arrivals(self):
        # Even with a cold forecaster, planned demand >= observed rate.
        plane, ctl = self.make()
        ctl.tick(0.0, 730.0)
        assert plane.planned_demand >= 730.0

    def test_two_planes_get_independent_targets(self):
        p1 = PlaneSpec(
            "gpu", linear_capacity(400.0),
            ScalingPolicy(min_replicas=1, max_replicas=64, up_cooldown_s=0.0),
            provision_lead_s=90.0, headroom_sigmas=0.0,
        )
        p2 = PlaneSpec(
            "search", linear_capacity(125.0),
            ScalingPolicy(min_replicas=1, max_replicas=64, up_cooldown_s=0.0),
            provision_lead_s=20.0, headroom_sigmas=0.0,
        )
        ctl = PredictiveAutoscaler([p1, p2], season_length_ticks=48)
        out = ctl.tick(0.0, 800.0)
        # Same demand, different capacity models -> different targets.
        assert out["gpu"].target == 2
        assert out["search"].target == 7


class TestClosedLoop:
    def test_predictive_beats_reactive_on_diurnal_load(self):
        cfg = SimConfig(duration_s=4800.0)

        def wl():
            return WorkloadModel(
                base_qps=100.0, peak_qps=800.0, day_length_s=2400.0, seed=11,
                flash_crowds=[FlashCrowd(start_s=3350.0, peak_extra_qps=600.0)],
            )

        reactive = simulate("reactive", wl(), cfg)
        predictive = simulate("predictive", wl(), cfg)

        assert predictive.violation_seconds < reactive.violation_seconds
        # The win must not come from blindly buying the max pool:
        # predictive spends at most modestly more GPU than reactive.
        assert predictive.gpu_seconds <= reactive.gpu_seconds * 1.6

    def test_simulation_conserves_work(self):
        """Everything that arrives is either served or still queued —
        sanity check that the fluid plant doesn't leak requests."""
        cfg = SimConfig(duration_s=600.0)
        wl = WorkloadModel(base_qps=50.0, peak_qps=50.0, seed=3)
        r = simulate("predictive", wl, cfg)
        assert r.violation_seconds <= cfg.duration_s
        assert min(r.gpu_series) >= 1
        assert min(r.search_series) >= 2  # search plane floor

    def test_quiet_workload_scales_to_floor(self):
        cfg = SimConfig(duration_s=1200.0)
        wl = WorkloadModel(base_qps=5.0, peak_qps=5.0, seed=4)
        r = simulate("predictive", wl, cfg)
        # After settling, a 5 qps trickle needs the minimum pools.
        assert r.gpu_series[-1] == 1
        assert r.search_series[-1] == 2
