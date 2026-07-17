from pulsar.control.policy import ScalingPolicy


def make_policy(**kw):
    defaults = dict(
        min_replicas=1,
        max_replicas=10,
        up_cooldown_s=10.0,
        down_cooldown_s=60.0,
        down_stability_ticks=3,
        max_down_step=2,
    )
    defaults.update(kw)
    return ScalingPolicy(**defaults)


class TestScaleUp:
    def test_immediate(self):
        p = make_policy()
        d = p.decide(5, now=100.0)
        assert d.changed and p.current == 5

    def test_unbounded_step(self):
        # Scale-up is deliberately not rate-limited.
        p = make_policy()
        p.decide(2, now=0.0)
        d = p.decide(10, now=50.0)
        assert d.changed and p.current == 10

    def test_cooldown_blocks_rapid_up(self):
        p = make_policy()
        p.decide(3, now=100.0)
        d = p.decide(5, now=105.0)  # 5s later, cooldown is 10s
        assert not d.changed and p.current == 3
        d = p.decide(5, now=111.0)
        assert d.changed and p.current == 5

    def test_clamped_to_max(self):
        p = make_policy(max_replicas=4)
        p.decide(100, now=0.0)
        assert p.current == 4


class TestScaleDown:
    def test_requires_stability(self):
        p = make_policy()
        p.decide(8, now=0.0)
        # Two ticks below current: not enough evidence (need 3).
        assert not p.decide(2, now=100.0).changed
        assert not p.decide(2, now=105.0).changed
        d = p.decide(2, now=110.0)
        assert d.changed

    def test_step_limited(self):
        p = make_policy(max_down_step=2)
        p.decide(9, now=0.0)
        for t in (100.0, 105.0, 110.0):
            d = p.decide(1, now=t)
        # Third tick actuates, but only by max_down_step.
        assert p.current == 7

    def test_streak_resets_on_demand(self):
        # A single tick needing more capacity must erase scale-down evidence.
        p = make_policy()
        p.decide(8, now=0.0)
        p.decide(2, now=100.0)
        p.decide(2, now=105.0)
        p.decide(9, now=111.0)          # demand spike -> streak reset
        assert not p.decide(2, now=200.0).changed
        assert not p.decide(2, now=205.0).changed  # streak rebuilt from zero
        assert p.decide(2, now=210.0).changed

    def test_cooldown_spaces_down_steps(self):
        p = make_policy()
        p.decide(9, now=0.0)
        for i, t in enumerate((100.0, 105.0, 110.0)):
            p.decide(1, now=t)
        assert p.current == 7
        d = p.decide(1, now=115.0)      # inside 60s down-cooldown
        assert not d.changed
        d = p.decide(1, now=171.0)      # past cooldown
        assert d.changed and p.current == 5

    def test_never_below_min(self):
        p = make_policy(min_replicas=2)
        for t in range(0, 10_000, 61):
            p.decide(0, now=float(t))
        assert p.current == 2


def test_steady_state_no_flapping():
    """A target that dips for one tick and recovers must never actuate:
    the dip never accumulates enough stability evidence to scale down."""
    p = make_policy()
    p.decide(5, now=0.0)
    changed = 0
    for i in range(20):
        target = 4 if i % 2 == 0 else 5
        changed += p.decide(target, now=100.0 + i * 5.0).changed
    assert changed == 0 and p.current == 5
