import math

from pulsar.control.guardrails import RegimeDetector, SignalSanitizer


class TestSignalSanitizer:
    def test_nan_and_inf_held_at_last_good(self):
        s = SignalSanitizer()
        assert s.sanitize(120.0).trusted
        for bad in (float("nan"), float("inf"), float("-inf")):
            out = s.sanitize(bad)
            assert out.value == 120.0
            assert not out.trusted
            assert out.reason == "nan-held"

    def test_negative_counter_reset_held(self):
        s = SignalSanitizer()
        s.sanitize(200.0)
        out = s.sanitize(-5000.0)   # cumulative counter wrapped
        assert out.value == 200.0 and not out.trusted

    def test_spike_clamped_but_direction_kept(self):
        s = SignalSanitizer(max_step_ratio=8.0)
        s.sanitize(100.0)
        out = s.sanitize(1e9)       # scrape artifact
        assert out.value == 800.0   # 8x ceiling: up, but bounded
        assert not out.trusted and out.reason == "spike-clamped"

    def test_real_flash_crowd_passes_within_ticks(self):
        # A genuine 100 -> 3000 surge must be fully accepted quickly:
        # the ceiling compounds 8x per tick.
        s = SignalSanitizer(max_step_ratio=8.0)
        s.sanitize(100.0)
        values = [s.sanitize(3000.0).value for _ in range(3)]
        assert values[0] == 800.0
        assert values[-1] == 3000.0   # accepted as real by tick 3

    def test_startup_from_zero_not_strangled(self):
        # 0 * ratio = 0; the absolute floor must let traffic begin.
        s = SignalSanitizer(absolute_step_floor=50.0)
        s.sanitize(0.0)
        out = s.sanitize(40.0)
        assert out.value == 40.0 and out.trusted

    def test_frozen_exporter_detected(self):
        s = SignalSanitizer(freeze_ticks=5)
        s.sanitize(123.456)
        for _ in range(4):
            assert s.sanitize(123.456).trusted
        out = s.sanitize(123.456)     # 5th identical repeat
        assert not out.trusted and out.reason == "frozen-signal"

    def test_jittering_signal_never_flagged_frozen(self):
        s = SignalSanitizer(freeze_ticks=5)
        for i in range(100):
            out = s.sanitize(100.0 + (i % 7) * 1e-6)
            assert out.reason != "frozen-signal"


class TestRegimeDetector:
    def test_white_noise_never_panics(self):
        d = RegimeDetector()
        # Alternating +-0.4 sigma residuals: inside the drift allowance.
        for i in range(5000):
            d.observe(0.4 if i % 2 else -0.4)
        assert not d.in_panic

    def test_sustained_shift_detected(self):
        d = RegimeDetector(drift_allowance=0.5, threshold=5.0)
        ticks = 0
        # Persistent 1.5-sigma over-forecast: S grows 1.0/tick -> ~5 ticks.
        while not d.observe(1.5):
            ticks += 1
            assert ticks < 20
        assert d.in_panic and ticks <= 6

    def test_single_huge_spike_alone_can_trip_but_noise_cannot(self):
        # A 6-sigma single sample exceeds threshold immediately — that is
        # intended (it IS strong evidence). The false-positive guard is
        # about small residuals, verified above.
        d = RegimeDetector(threshold=5.0)
        d.observe(6.0)
        assert d.in_panic

    def test_calm_exit_requires_consecutive_quiet(self):
        d = RegimeDetector(calm_ticks=10)
        while not d.observe(2.0):
            pass
        # 9 quiet ticks then one hot tick: streak must reset.
        for _ in range(9):
            d.observe(0.0)
        d.observe(2.0)
        for _ in range(9):
            d.observe(0.0)
        assert d.in_panic          # never reached 10 consecutive
        d.observe(0.0)
        assert not d.in_panic      # 10th consecutive quiet tick

    def test_untrusted_samples_are_inert(self):
        d = RegimeDetector()
        for _ in range(100):
            d.observe(10.0, trusted=False)   # sensor failure, not demand
        assert not d.in_panic and d.statistic == 0.0
