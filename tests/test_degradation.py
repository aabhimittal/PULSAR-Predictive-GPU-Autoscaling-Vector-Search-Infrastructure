import pytest

from pulsar.control.degradation import AdaptiveEfController


def make(**kw):
    defaults = dict(
        ladder=(128, 96, 64, 32),
        degrade_at=0.85,
        recover_at=0.60,
        recover_cooldown_s=60.0,
    )
    defaults.update(kw)
    return AdaptiveEfController(**defaults)


class TestDegrade:
    def test_starts_at_full_quality(self):
        assert make().ef == 128

    def test_steps_down_one_rung_per_tick_under_pressure(self):
        c = make()
        slo = 0.300
        assert c.update(0.290, slo, now=0.0) == 96     # pressure ~0.97
        assert c.update(0.290, slo, now=1.0) == 64
        assert c.update(0.290, slo, now=2.0) == 32
        assert c.update(0.290, slo, now=3.0) == 32     # floor holds
        assert c.fully_degraded

    def test_no_degradation_below_threshold(self):
        c = make()
        for t in range(100):
            assert c.update(0.200, 0.300, now=float(t)) == 128  # pressure 0.67


class TestRecover:
    def degraded(self):
        c = make()
        c.update(1.0, 0.3, now=0.0)
        c.update(1.0, 0.3, now=1.0)
        c.update(1.0, 0.3, now=2.0)   # now at 32
        return c

    def test_recovery_needs_low_pressure_and_cooldown(self):
        c = self.degraded()
        # Low pressure but inside cooldown: no recovery.
        assert c.update(0.10, 0.3, now=30.0) == 32
        # Past cooldown: one rung per cooldown period.
        assert c.update(0.10, 0.3, now=62.0) == 64
        assert c.update(0.10, 0.3, now=63.0) == 64     # cooldown re-armed
        assert c.update(0.10, 0.3, now=122.0) == 96
        assert c.update(0.10, 0.3, now=182.0) == 128
        assert c.at_full_quality

    def test_hysteresis_band_prevents_flapping(self):
        c = self.degraded()
        # Pressure parked between recover_at and degrade_at: hold rung.
        for t in range(300, 1000, 10):
            assert c.update(0.220, 0.3, now=float(t)) == 32  # pressure 0.73

    def test_fresh_degradation_resets_recovery_clock(self):
        c = make(recover_cooldown_s=60.0)
        c.update(1.0, 0.3, now=0.0)          # -> 96, recovery clock = 0
        c.update(0.1, 0.3, now=61.0)         # recovered -> 128
        c.update(1.0, 0.3, now=62.0)         # degrade again -> 96, clock=62
        assert c.update(0.1, 0.3, now=100.0) == 96   # 38s < 60s cooldown
        assert c.update(0.1, 0.3, now=123.0) == 128


class TestAccounting:
    def test_degraded_queries_counted(self):
        c = make()
        c.note_query()                # at full quality: not degraded
        c.update(1.0, 0.3, now=0.0)
        c.note_query()
        c.note_query()
        assert c.degraded_query_count == 2

    def test_transitions_logged(self):
        c = make()
        c.update(1.0, 0.3, now=5.0)
        assert c.transitions == [(5.0, 96)]


class TestValidation:
    def test_bad_ladder_rejected(self):
        with pytest.raises(ValueError):
            make(ladder=(64,))
        with pytest.raises(ValueError):
            make(ladder=(64, 96))     # must be decreasing
        with pytest.raises(ValueError):
            make(degrade_at=0.5, recover_at=0.6)
