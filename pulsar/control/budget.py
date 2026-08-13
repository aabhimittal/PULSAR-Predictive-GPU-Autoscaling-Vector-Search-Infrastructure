"""SLO error budgets drive how much headroom is worth buying.

The k in "forecast + k·sigma" is usually a hand-tuned constant, which
means it is wrong in both directions at once: too timid during a bad week
(SLO burns down), too generous during a calm month (money burns down).
SRE practice already has the instrument that says which regime you are in
— the **error budget** and its **burn rate** — so PULSAR closes that loop:

    budget healthy  -> shave headroom (violations are affordable)
    budget burning  -> buy headroom   (violations are not)

Burn rate is measured over two windows (Google SRE workbook style):

- a **fast** window (~1 h of ticks) catches "we are on fire right now";
- a **slow** window (~6 h) catches "we are slowly bleeding".

Two windows because each alone fails: the fast window forgets a bad hour
as soon as it scrolls past (bleeding resumes), the slow window reacts to a
sudden fire only after most of an hour of damage. The final multiplier
takes the max severity of the two.

Output is a bounded multiplier on headroom sigmas, NOT a replica count:
the budget signal knows nothing about capacity models and must compose
with panic mode, per-plane sigmas, and the policy layer rather than fight
them. Bounds [min_multiplier, max_multiplier] keep a pathological input
(e.g. SLO misconfigured to 100%) from either zeroing safety margin or
requesting infinite fleet.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


@dataclass
class ErrorBudget:
    """Rolling SLO compliance accounting over tick-grained good/bad events.

    ``slo_target`` is the compliance objective (0.999 = at most 0.1% of
    ticks may violate). A *burn rate* of 1.0 means violating at exactly
    the sustainable rate (budget exhausts precisely at window's end);
    burn 10 means burning ten times faster than sustainable.
    """

    slo_target: float = 0.999
    fast_window_ticks: int = 720     # ~1 h at 5 s ticks
    slow_window_ticks: int = 4320    # ~6 h at 5 s ticks
    min_multiplier: float = 0.5
    max_multiplier: float = 3.0
    # Burn-rate breakpoints -> severity in [0, 1]. Below `calm_burn` the
    # budget is considered healthy; above `crisis_burn`, fully on fire.
    calm_burn: float = 1.0
    crisis_burn: float = 10.0

    _fast: deque[bool] = field(init=False)   # True = violation that tick
    _slow: deque[bool] = field(init=False)
    _fast_bad: int = field(default=0, init=False)
    _slow_bad: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if not 0.0 < self.slo_target < 1.0:
            raise ValueError("slo_target must be in (0, 1)")
        if self.fast_window_ticks >= self.slow_window_ticks:
            raise ValueError("fast window must be shorter than slow window")
        if not 0.0 < self.calm_burn < self.crisis_burn:
            raise ValueError("need 0 < calm_burn < crisis_burn")
        self._fast = deque(maxlen=self.fast_window_ticks)
        self._slow = deque(maxlen=self.slow_window_ticks)

    # ------------------------------------------------------------- intake

    def record(self, violated: bool) -> None:
        # Deques with maxlen evict automatically; the counters must mirror
        # that eviction, so peek at what falls off *before* appending.
        if len(self._fast) == self.fast_window_ticks and self._fast[0]:
            self._fast_bad -= 1
        if len(self._slow) == self.slow_window_ticks and self._slow[0]:
            self._slow_bad -= 1
        self._fast.append(violated)
        self._slow.append(violated)
        if violated:
            self._fast_bad += 1
            self._slow_bad += 1

    # ------------------------------------------------------------ outputs

    def burn_rate(self, window: str = "fast") -> float:
        """Observed violation rate / sustainable violation rate.

        Computed over however much of the window has filled: a controller
        that treats the first hours after deploy as "no data, burn = 0"
        would run minimum headroom exactly when it knows least. Partial
        windows are noisy but honest.
        """
        buf, bad = (
            (self._fast, self._fast_bad)
            if window == "fast"
            else (self._slow, self._slow_bad)
        )
        if not buf:
            return 0.0
        observed = bad / len(buf)
        sustainable = 1.0 - self.slo_target
        return observed / sustainable

    def headroom_multiplier(self) -> float:
        """Map worst-window burn severity onto [min_mult, max_mult].

        Piecewise linear, deliberately: monotone, bounded, and every
        segment is explainable in a postmortem ("burn was 4.2, so the
        multiplier was 1.9"). A learned mapping here would make the
        *safety valve itself* unauditable.

        Below calm_burn the multiplier eases toward min_multiplier — but
        via a half-strength slope, because the reward for a healthy budget
        (saving money) should be claimed more timidly than the response to
        a burning one (saving the SLO). Asymmetric stakes, asymmetric slope.
        """
        burn = max(self.burn_rate("fast"), self.burn_rate("slow"))
        if burn >= self.crisis_burn:
            return self.max_multiplier
        if burn >= self.calm_burn:
            frac = (burn - self.calm_burn) / (self.crisis_burn - self.calm_burn)
            return 1.0 + frac * (self.max_multiplier - 1.0)
        # Healthy: interpolate from neutral toward the floor, half-speed.
        frac = burn / self.calm_burn          # 0 (perfect) .. 1 (at limit)
        eased = self.min_multiplier + frac * (1.0 - self.min_multiplier)
        return 1.0 - 0.5 * (1.0 - eased)
