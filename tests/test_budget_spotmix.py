import pytest

from pulsar.control.budget import ErrorBudget
from pulsar.control.queueing import GpuBatchModel
from pulsar.control.spotmix import PreemptiblePool, SpotMixPlanner


class TestErrorBudget:
    def make(self):
        return ErrorBudget(
            slo_target=0.99,            # 1% violation budget: easy arithmetic
            fast_window_ticks=100,
            slow_window_ticks=1000,
        )

    def test_burn_rate_of_one_at_exactly_sustainable(self):
        b = self.make()
        for i in range(100):
            b.record(i % 100 == 0)      # 1 violation per 100 ticks = 1%
        assert b.burn_rate("fast") == pytest.approx(1.0)

    def test_clean_history_gives_discounted_headroom(self):
        b = self.make()
        for _ in range(1000):
            b.record(False)
        assert b.burn_rate("fast") == 0.0
        # Perfect budget -> multiplier eases toward min, never below it.
        assert b.min_multiplier <= b.headroom_multiplier() < 1.0

    def test_crisis_pins_multiplier_at_max(self):
        b = self.make()
        for _ in range(100):
            b.record(True)              # burn rate 100x
        assert b.headroom_multiplier() == b.max_multiplier

    def test_multiplier_monotone_in_burn(self):
        results = []
        for bad_per_100 in (0, 1, 3, 6, 10, 25):
            b = self.make()
            for i in range(100):
                b.record(i < bad_per_100)
            results.append(b.headroom_multiplier())
        assert results == sorted(results)

    def test_slow_window_remembers_after_fast_forgets(self):
        b = self.make()
        for _ in range(50):
            b.record(True)              # a very bad hour
        for _ in range(200):
            b.record(False)             # fast window (100) fully recovers
        assert b.burn_rate("fast") == 0.0
        assert b.burn_rate("slow") > 1.0     # slow window still bleeding
        assert b.headroom_multiplier() > 1.0  # max(fast, slow) governs

    def test_partial_window_still_reports(self):
        b = self.make()
        b.record(True)
        assert b.burn_rate("fast") > 0.0     # no "insufficient data" mode


class TestSpotMixPlanner:
    def test_invariant_survives_budgeted_loss(self):
        p = SpotMixPlanner(spot_loss_budget=0.5)
        for target, baseline in [(10, 7), (20, 20), (3, 1), (40, 25), (5, 5)]:
            mix = p.plan(target, baseline)
            assert mix.total == target
            surviving = mix.on_demand + (1 - p.spot_loss_budget) * mix.spot
            assert surviving >= baseline - 1e-9, (target, baseline, mix)

    def test_spot_maximized_within_invariant(self):
        # One fewer on-demand replica must break the invariant (minimality).
        p = SpotMixPlanner(spot_loss_budget=0.5, min_on_demand=1)
        mix = p.plan(20, 16)
        if mix.on_demand > p.min_on_demand:
            worse = mix.on_demand - 1 + (1 - p.spot_loss_budget) * (mix.spot + 1)
            assert worse < 16

    def test_headroom_rides_spot(self):
        # Pure headroom (baseline 0) should be almost all spot.
        p = SpotMixPlanner(spot_loss_budget=0.5, min_on_demand=1)
        mix = p.plan(10, 0)
        assert mix.on_demand == 1 and mix.spot == 9

    def test_full_loss_budget_means_on_demand_baseline(self):
        p = SpotMixPlanner(spot_loss_budget=1.0)
        mix = p.plan(12, 8)
        assert mix.on_demand >= 8

    def test_savings_reported(self):
        p = SpotMixPlanner(on_demand_hourly=4.0, spot_hourly=1.2)
        mix = p.plan(10, 0)
        assert p.savings_vs_all_on_demand(mix) > 0.5

    def test_rejects_nonsense_config(self):
        with pytest.raises(ValueError):
            SpotMixPlanner(spot_loss_budget=1.5)
        with pytest.raises(ValueError):
            SpotMixPlanner(on_demand_hourly=1.0, spot_hourly=2.0)


class TestPreemptiblePool:
    def make(self):
        return PreemptiblePool(
            GpuBatchModel(alpha=0.01, beta=0.001, max_batch=8),
            startup_delay_s=90.0,
        )

    def test_preemption_drains_instead_of_killing(self):
        pool = self.make()
        planner = SpotMixPlanner()          # loss budget 0.5
        mix = planner.plan(6, 5)            # -> od=4, spot=2
        pool.scale_to(mix, now=0.0)
        pool.advance(now=90.0)
        assert pool.ready_count == 6
        # Occupy a spot worker, then preempt everything spot.
        pool.spot.try_dispatch(8, now=90.0)
        victims = pool.preempt_spot(1.0, now=90.0)
        assert victims == pool.preemptions_total == mix.spot
        pool.advance(now=90.001)
        # On-demand capacity is untouched and, per the planner invariant
        # with L=0.5 spot fully lost... od=4 which exceeds (1-L)*baseline;
        # spot survivors: busy worker DRAINS (not READY), idle one reaped.
        assert pool.on_demand.ready_count == 4
        assert pool.spot.ready_count == 0

    def test_preempt_fraction_rounds_up(self):
        # "Reclaim 10% of 5 workers" must take 1, not 0 — the cloud always
        # rounds against you.
        pool = self.make()
        pool.spot.scale_to(5, now=0.0)
        pool.advance(now=90.0)
        assert pool.preempt_spot(0.10, now=91.0) == 1

    def test_dispatch_prefers_spot(self):
        pool = self.make()
        pool.on_demand.scale_to(1, now=0.0)
        pool.spot.scale_to(1, now=0.0)
        pool.advance(now=90.0)
        pool.try_dispatch(4, now=90.0)
        assert pool.spot.items_processed == 4
        assert pool.on_demand.items_processed == 0
