# PULSAR Code Walkthrough — Line-by-Line Reasoning

Companion to [ARCHITECTURE.md](ARCHITECTURE.md). Every excerpt below is real
code from the repo; the commentary explains *why each line is the way it is*,
including the bugs that the obvious alternatives would have caused.

Contents:
1. [Holt-Winters](#1-forecastholt_winterspy) ·
2. [Ensemble](#2-forecastensemblepy) ·
3. [Erlang-B/C & SLO inversion](#3-controlqueueingpy) ·
4. [GPU batch model](#4-gpubatchmodel) ·
5. [Scaling policy](#5-controlpolicypy) ·
6. [Controller tick](#6-controlcontrollerpy) ·
7. [Dynamic batcher](#7-embedbatcherpy) ·
8. [Elastic GPU pool](#8-embedpoolpy) ·
9. [HNSW](#9-indexhnswpy) ·
10. [Router](#10-indexrouterpy) ·
11. [Simulator](#11-simsimulatorpy)

---

## 1. `forecast/holt_winters.py`

### The update — order of operations is everything

```python
def update(self, y: float) -> None:
    if self._t == 0 and len(self._warmup) < self.m:      # (1)
        self._warmup.append(y)
        if len(self._warmup) == self.m:
            self._bootstrap()
        return

    err = y - self.forecast(1)                            # (2)
    self._observe_residual(err)

    phase = self._t % self.m                              # (3)
    prev_level = self.level                               # (4)
    self.level = (
        self.alpha * (y - self.seasonal[phase])           # (5)
        + (1.0 - self.alpha) * (self.level + self.trend)  # (6)
    )
    self.trend = (
        self.beta * (self.level - prev_level) + (1.0 - self.beta) * self.trend  # (7)
    )
    self.seasonal[phase] = (
        self.gamma * (y - self.level) + (1.0 - self.gamma) * self.seasonal[phase]  # (8)
    )
    self._t += 1                                          # (9)
```

- **(1)** You cannot decompose a point into level+season until you've seen one
  full season, so the first `m` points only accumulate. The guard is
  `_t == 0 AND warmup not full`: after `_bootstrap()` sets `_t = 0` *with a
  full buffer*, this condition is false and updates flow to the main path —
  the two conditions together encode the state machine without a separate flag.
- **(2)** The residual is measured **before** the state update, against
  `forecast(1)` — the prediction the controller *actually acted on* last tick.
  Measuring after the update (`y - level`) would score the model on a forecast
  it never made, systematically underestimating σ, which downstream means
  under-provisioned headroom. This ordering is the difference between honest
  and flattering uncertainty.
- **(3)** `phase` selects which seasonal slot this observation teaches.
  `_t % m` works because `_bootstrap` set `_t = 0` after warmup consumed
  phases `0..m-1` — the next observation is phase `0` again. (Setting `_t = 1`
  here was the first bug found in development: every seasonal update would be
  off by one slot forever, and the forecaster would *almost* work — the worst
  kind of wrong.)
- **(4)** The trend update needs the level *delta*, so the old level must be
  saved before line (5) overwrites it.
- **(5)** `y - seasonal[phase]` deseasonalizes the observation: "what is this
  reading, net of what today's shape says this time-of-day adds?" Blending
  toward that (weight α) rather than toward raw `y` is what keeps the level a
  season-free quantity.
- **(6)** The complementary weight goes to the *dead-reckoned* level
  `level + trend` — where we expected the level to be — not to the stale
  level alone. Omitting `+ trend` (a classic transcription error) makes the
  filter systematically lag every ramp by `(1-α)/α` steps.
- **(7)** The trend is itself an EWMA, of level deltas. β is deliberately the
  smallest smoothing constant (0.05): trend is a *second difference* of the
  data and amplifies noise; a jumpy trend term is the classic cause of
  exponential-smoothing forecasts that oscillate.
- **(8)** The seasonal slot absorbs what the level didn't: `y - level` is the
  leftover after deseasonalized smoothing. Note it uses the *new* level —
  level and season split the observation between them exactly once.
- **(9)** Advance phase only on the real path — warmup returns early at (1).

### The forecast — and why `forecast_max` exists

```python
def forecast(self, h: int) -> float:
    ...
    phase = (self._t + h - 1) % self.m                   # (10)
    return max(0.0, self.level + h * self.trend + self.seasonal[phase])  # (11)

def forecast_max(self, horizon: int) -> float:
    return max(self.forecast(h) for h in range(1, max(1, horizon) + 1))  # (12)
```

- **(10)** Off-by-one trap: the *next* observation (h=1) has phase `_t % m`
  (that's the slot `update` would use), hence `_t + h - 1`, not `_t + h`.
- **(11)** `max(0, ·)` because the caller feeds this to a queueing model as an
  arrival rate; a negative λ is not a forecast, it's an exception waiting to
  happen in `erlang_c`. Clamping at the source keeps every consumer simple.
- **(12)** The controller plans capacity for the *whole* window until its next
  order can land (see §6). On the rising edge of a peak, `forecast(H)` alone
  (the endpoint) is *below* `forecast(h)` for some `h < H`; provisioning to
  the endpoint would under-provision mid-window. Max over the window is the
  order-quantity that covers every moment in it.

## 2. `forecast/ensemble.py`

```python
def update(self, y: float) -> None:
    if self._pending is not None:                        # (1)
        for i, pred in enumerate(self._pending):
            err = abs(y - pred)
            self._mae[i] += self._alpha * (err - self._mae[i])   # (2)
    for m in self.members:
        m.update(y)
    self._pending = [m.forecast(1) for m in self.members]        # (3)

def weights(self) -> list[float]:
    inv = [1.0 / (mae + self._eps) for mae in self._mae]         # (4)
    total = sum(inv)
    return [w / total for w in inv]
```

- **(1)+(3)** The score-then-update dance: predictions are stored at the *end*
  of tick t (`_pending`), scored at the *start* of tick t+1 against the value
  that actually arrived. Each member is judged on exactly the forecast it
  publicly committed to — the same honesty rule as HW's residual (§1.2).
- **(2)** MAE, not MSE: an autoscaler's workload contains legitimate spikes,
  and squaring lets one spike destroy a member's credibility for many
  half-lives. MAE keeps the skill estimate robust to exactly the events the
  system is designed to survive.
- **(4)** `1/(mae+ε)` — inverse-error weighting (Bates & Granger). ε does two
  jobs: prevents division by zero for a member that's been perfect, and caps
  any member's weight so no forecaster ever fully silences the others — the
  blend must stay recoverable when the regime changes.

`sigma` scales the *blended* MAE by `√(π/2) ≈ 1.2533` (the E|X|→σ factor for
Gaussians) so the headroom term `k·σ` in the controller is calibrated in the
same units as the point forecast it pads.

## 3. `control/queueing.py`

### Erlang-B by recurrence — the numerically boring (= correct) way

```python
def erlang_b(c: int, a: float) -> float:
    b = 1.0                                  # B(0, a) = 1
    for k in range(1, c + 1):
        b = a * b / (k + a * b)              # (1)
    return b
```

- **(1)** The textbook closed form `(a^c/c!) / Σ a^k/k!` overflows float64 at
  `c ≈ 170` (factorials) and loses precision long before. The recurrence is
  algebraically identical, O(c), and every intermediate lives in [0,1] — a
  16-GPU pool or a 600-replica search tier are the same code path. One line,
  no `math.factorial`, no `lgamma` gymnastics.

### Erlang-C and the tail

```python
def erlang_c(c: int, a: float) -> float:
    ...
    if a >= c:
        return 1.0                           # (2)
    b = erlang_b(c, a)
    rho = a / c
    return b / (1.0 - rho * (1.0 - b))       # (3)

def wait_probability(c, lam, mu, t):
    ...
    return erlang_c(c, a) * math.exp(-(c * mu - lam) * t)   # (4)
```

- **(2)** An overloaded M/M/c queues with probability 1 in the limit.
  Returning 1.0 (not raising) lets `required_replicas_for_slo` treat "unstable"
  as just "insufficient" and keep scanning — the caller has one code path.
- **(3)** The standard B→C lift: C ≥ B always (queueing defers work instead of
  dropping it, so *someone* always feels the congestion).
- **(4)** Given that you wait at all, the M/M/c wait is exponential with rate
  `cμ − λ` — the pool's *spare* capacity. This factorization (probability of
  waiting × tail of the conditional wait) is what makes the SLO check a
  one-liner, and its log-linear tail is verified against the closed form in
  `tests/test_queueing.py`.

### Inverting for replicas

```python
tail_budget = 1.0 - percentile
a = lam / mu
c = max(1, math.ceil(a + 1e-9))              # (5)
if c <= a:                                   # (6)
    c += 1
while c <= max_replicas:
    if wait_probability(c, lam, mu, slo_seconds) <= tail_budget:
        return c                             # (7)
    c += 1
```

- **(5)** Start at the stability floor `⌈a⌉` — below it the answer is
  impossible, so scanning there is wasted work. The `1e-9` guards against
  `ceil(6.000000001)`-style float dust when λ/μ is "exactly" an integer.
- **(6)** `⌈a⌉` can still equal `a` when the load is an exact integer (a=6,
  c=6 ⇒ ρ=1: null recurrent, unbounded wait). Strict inequality `c > a` is the
  real stability condition; this line enforces it.
- **(7)** Linear scan, not binary search — deliberately. `wait_probability`
  falls off a cliff once `c` exceeds `a` (both factors shrink multiplicatively),
  so the answer is nearly always within a handful of the floor; a binary
  search over [⌈a⌉, 4096] would evaluate *more* points on typical inputs and
  the monotonicity precondition is subtler to state than it looks. The first
  `c` that passes is provably minimal because the scan is ascending — the
  "minimality" test asserts both sides (`c` passes, `c−1` fails).

## 4. `GpuBatchModel`

```python
def batch_latency(self, b): return self.alpha + self.beta * b       # (1)
def throughput(self, b):    return b / self.batch_latency(b)        # (2)

def required_workers(self, lam, target_utilization=0.75):
    return max(1, math.ceil(lam / (self.max_throughput * target_utilization)))  # (3)
```

- **(1)** Two coefficients describe a GPU for capacity purposes: α (kernel
  launch, transfer setup — paid per batch) and β (marginal item). Fitting them
  to a real encoder is a two-column linear regression on profiler output —
  which is exactly why this abstraction survives contact with real hardware.
- **(2)** Per-item cost `(α+βb)/b` falls monotonically toward β: the entire
  economic argument for batching in one expression. At b=1 you pay `α+β` per
  item; at b=32, `α/32+β`. The demo table (5.9× → 1.0×) is this line evaluated.
- **(3)** Why not Erlang-C here? Because service isn't per-item Markovian —
  items ride in correlated batches (one slow batch delays 32 requests at
  once), so M/M/c's independence assumptions are structurally wrong. Instead:
  cover throughput with a utilization ceiling. Below saturation the batcher's
  deadline bounds queueing (§7), so bounding ρ *is* the latency control.
  `ceil` because GPUs come in integers; `max(1,...)` because a plane with zero
  capacity can't even serve the first request that would trigger scale-up.

## 5. `control/policy.py`

```python
def decide(self, raw_target: int, now: float) -> ScalingDecision:
    target = min(self.max_replicas, max(self.min_replicas, raw_target))  # (1)

    if target > self._current:
        self._below_streak = 0                                           # (2)
        if now - self._last_up < self.up_cooldown_s:
            return ScalingDecision(self._current, False, "up-cooldown")
        self._current = target                                           # (3)
        ...

    if target < self._current:
        self._below_streak += 1
        if self._below_streak < self.down_stability_ticks:               # (4)
            return ScalingDecision(..., "down-pending ...")
        if now - self._last_down < self.down_cooldown_s:                 # (5)
            return ScalingDecision(self._current, False, "down-cooldown")
        self._current = max(target, self._current - self.max_down_step)  # (6)
        ...

    self._below_streak = 0                                               # (7)
    return ScalingDecision(self._current, False, "steady")
```

- **(1)** Clamp first so every later comparison sees a *feasible* target;
  otherwise a `raw_target` of 10⁶ from a divide-by-tiny-μ bug upstream would
  poison the streak logic instead of being contained here.
- **(2)** The asymmetry's hinge: *one* tick of higher demand erases all
  accumulated scale-down evidence. Cheap to be wrong upward, expensive
  downward. Without this reset, a sawtooth workload could interleave "9 ticks
  low, 1 tick high" and still drift the pool downward into the spikes.
- **(3)** Full jump to target — scale-up is un-capped by design. The
  down-path's `max_down_step` has no mirror image: capping up-steps converts
  forecast accuracy into outage (see ARCHITECTURE §5).
- **(4)** Hysteresis as *evidence counting*: the lower target must persist for
  N consecutive decisions. Persistence, not magnitude — a huge one-tick dip is
  still one tick of evidence.
- **(5)** Streak and cooldown are independent gates on purpose: streak =
  "is the demand really lower?", cooldown = "did we act recently?". A long
  streak must not steamroll the cooldown, or a slow decline would release the
  whole pool in consecutive ticks.
- **(6)** `max(target, current − step)`: step down, but never *through* the
  target. Note the streak is **not** reset after a partial step — the demand
  is still below current, the evidence still stands, and the next allowed step
  may proceed after the next cooldown. Resetting it would make large
  scale-downs take `streak × cooldown` per step instead of `cooldown`.
- **(7)** `target == current` is *agreement*, and agreement is not evidence
  for shrinking — reset. Without this, oscillation between "at target" and
  "one below" would eventually accumulate a phantom streak.

## 6. `control/controller.py`

```python
def tick(self, now, arrival_rate):
    self.forecaster.update(arrival_rate)                                  # (1)
    sigma = self.forecaster.sigma
    for plane in self.planes:
        horizon = math.ceil(plane.provision_lead_s / self.tick_period_s) + 1   # (2)
        peak = self.forecaster.forecast_max(horizon)                      # (3)
        demand = max(arrival_rate, peak) + plane.headroom_sigmas * sigma  # (4)
        raw_target = plane.capacity_model(demand)                         # (5)
        decision = plane.policy.decide(raw_target, now)                   # (6)
```

- **(1)** One forecaster, N planes: demand is a property of the *workload*,
  not of a plane. Duplicating forecasters per plane would double the state and
  let the two planes disagree about reality.
- **(2)** The line that makes PULSAR PULSAR. Lookahead = *this plane's* lead
  time in ticks, `+1` because capacity ordered now must cover the window until
  the **next** order can also have landed (order at t, next effective order at
  t+Δt+lead — the gap is lead+Δt, hence horizon ⌈lead/Δt⌉+1). The GPU plane
  (90 s) plans ~19 ticks out; the search plane (20 s) ~5. Same forecast curve,
  different windows — the two-lead-time asymmetry falls out of one line.
- **(3)** Peak-over-window, not endpoint (rationale at §1(12)).
- **(4)** Three defenses in one expression, each with its own failure mode it
  guards: `max(now, peak)` (forecast lag at surge onset), `peak` (predictable
  structure), `k·σ` (honest budget for the unpredictable). See ARCHITECTURE §2.
- **(5)** The plane's injected physics — Erlang-C or batch-throughput — turned
  into an integer. The controller never knows which; that's what makes it
  plane-generic and the capacity models unit-testable in isolation.
- **(6)** Policy last: it must see the *final* raw target, after all demand
  adjustments, or its hysteresis would debounce a different signal than the
  one being actuated.

## 7. `embed/batcher.py`

```python
def ready(self, now: float) -> bool:
    if not self._queue:
        return False
    if len(self._queue) >= self.max_batch:                       # (1)
        return True
    return (now - self._queue[0].arrival_time) >= self.max_wait_s  # (2)

def drain(self, now: float) -> list[EmbedRequest]:
    if not self.ready(now):
        return []
    batch = []
    while self._queue and len(batch) < self.max_batch:           # (3)
        batch.append(self._queue.popleft())
    return batch
```

- **(1)** Size trigger: a full batch cannot get better, only older. Fire.
- **(2)** Deadline trigger, measured on the **oldest** request (`_queue[0]` —
  valid *because* the queue is FIFO): it bounds the worst-case batching delay
  at exactly `max_wait_s` for every request, which is the term the latency
  budget decomposition relies on. Measuring the *newest* would bound nothing.
- **(3)** Drain up to `max_batch` even if more are waiting — the surplus seeds
  the next batch, which (under load) will hit the size trigger immediately.
  FIFO pop order is load-bearing, not stylistic: it's what makes the (2)
  guarantee transitive across batches.

## 8. `embed/pool.py`

```python
def scale_to(self, target: int, now: float) -> None:
    live = [w for w in self._workers.values() if w.state is not WorkerState.DRAINING]  # (1)
    delta = target - len(live)
    if delta > 0:
        ...  ready_at=now + self.startup_delay_s                  # (2)
    elif delta < 0:
        live.sort(key=lambda w: (w.state is WorkerState.READY, -w.worker_id))  # (3)
        for w in live[: -delta]:
            if w.state is WorkerState.PROVISIONING:
                del self._workers[w.worker_id]                    # (4)
            else:
                w.state = WorkerState.DRAINING                    # (5)
```

- **(1)** *The* anti-overshoot line: the target is compared against
  READY **plus PROVISIONING**. Compare against READY alone and every tick of
  a 90 s cold start re-orders the same deficit — 18 ticks × deficit ≈ an
  order-of-magnitude overshoot that arrives all at once, then must be torn
  down. (DRAINING is excluded: it's exiting capacity, spoken for.)
- **(2)** The cold start is a *promise with a timestamp*, not a sleep — the
  simulator and any real reconciler advance it by polling `advance(now)`.
- **(3)** Victim ordering encoded as a sort key: PROVISIONING first (False <
  True), then youngest READY first (`-worker_id`). Cancelling an undelivered
  order is free; the oldest READY workers have the warmest caches and the
  longest uptime credibility — LIFO shedding preserves them.
- **(4)** A cancelled PROVISIONING worker simply vanishes — no drain needed,
  it never held work.
- **(5)** A READY victim is never deleted: it stops *accepting* (state check
  in `is_available`) and is reaped by `advance()` only after `busy_until` —
  in-flight user requests always finish. Scale-down must never manufacture
  errors.

## 9. `index/hnsw.py`

### Level assignment

```python
def _random_level(self) -> int:
    u = self._rng.random() or 1e-12               # (1)
    return int(-math.log(u) * self._mL)           # (2)
```

- **(1)** `random()` ∈ [0,1): the 0 endpoint is real and `log(0)` is −∞. The
  `or` clamps it. (Probability ~2⁻⁵³, i.e. "your test suite will find it
  eventually.")
- **(2)** Inverse-CDF sampling of `P(level ≥ l) = e^{−l/mL}` with
  `mL = 1/ln M`: expected layer populations form a geometric series with
  ratio 1/M, which is the balance point where greedy descent does O(1) work
  per layer across O(log N) layers. Bigger mL → taller towers → more hops
  saved but more links stored; `1/ln M` is the paper's optimum.

### `_search_layer` — the beam search everything else calls

```python
entry_d = self._dist_many(q, entries)
visited = set(entries)
cand = sorted(zip(entry_d.tolist(), entries))     # min-heap by distance   (3)
best = [(-d, i) for d, i in cand]                 # max-heap via negation  (4)
heapq.heapify(best)

while cand:
    d, node = heapq.heappop(cand)
    if d > -best[0][0]:                           # (5)
        break
    ...
    fresh = [nb for nb in links if nb not in visited]     # (6)
    visited.update(fresh)
    for dn, nb in zip(self._dist_many(q, fresh).tolist(), fresh):  # (7)
        if len(best) < ef or dn < -best[0][0]:            # (8)
            heapq.heappush(cand, (dn, nb))
            heapq.heappush(best, (-dn, nb))
            if len(best) > ef:
                heapq.heappop(best)                       # (9)
```

- **(3)+(4)** Two heaps, mirror images: `cand` pops the *closest* unexpanded
  node (min-heap); `best` must evict the *worst* kept result, so it's a
  max-heap — Python only has min-heaps, hence the negated distances. The pair
  `(best[0]` = worst-kept, `cand[0]` = closest-frontier) drives everything.
- **(5)** The termination inequality: if the closest thing left to explore is
  already worse than the worst thing we're keeping, expansion cannot improve
  the result set — stop. This single comparison is what makes `ef` the
  effective work bound and hence the recall/latency dial.
- **(6)** Dedup *before* computing distances: in a well-linked graph most
  neighbors of your neighbors are already visited; filtering first saves the
  distance arithmetic, not just heap pushes.
- **(7)** All of a node's unvisited neighbors go through **one** vectorized
  distance call (`einsum` over a sliced matrix) — one interpreter round-trip
  per *expansion* instead of per *edge*. This is the pure-Python stand-in for
  the SIMD kernels in faiss, and the reason this HNSW is usable at demo scale.
- **(8)** Admission: while under capacity, take everything (early candidates
  can be bad; the beam needs breadth to escape local minima); at capacity,
  only strict improvements.
- **(9)** Push-then-pop keeps `best` at exactly `ef` — and note the evicted
  node stays in `visited` and possibly in `cand`: it can still be *expanded*
  usefully even though it won't be *returned*.

### Insert — descend, then wire in

```python
for layer in range(self._max_level, level, -1):
    ep = [self._search_layer(vec, ep, ef=1, layer=layer)[0][1]]     # (10)

for layer in range(min(level, self._max_level), -1, -1):
    found = self._search_layer(vec, ep, self.ef_construction, layer)
    selected = [i for _, i in found[: self.M]]                      # (11)
    self._neighbors[idx][layer] = selected
    for nb in selected:
        nb_links.append(idx)                                        # (12)
        if len(nb_links) > m_max:
            d = self._dist_many(self._vectors[nb], nb_links)
            keep = np.argsort(d)[:m_max]                            # (13)
            ...
    ep = [i for _, i in found]                                      # (14)
```

- **(10)** Above the node's level we only need to *arrive* near the right
  neighborhood, so the beam is width 1 — the cheapest sufficient search.
- **(11)** Below it, a real `ef_construction`-wide search finds candidates;
  keep the M closest as the new node's out-links. (The paper's diversity
  heuristic — prefer neighbors that aren't near each other — is omitted for
  clarity; on the isotropic data in the tests, closest-M costs a point or two
  of recall, which the recall test's 0.90 floor absorbs. Noted as a limitation.)
- **(12)+(13)** Links are bidirectional, so the neighbor's list grows too and
  must be pruned back to `m_max` (2M at layer 0, where connectivity decides
  recall; M above, where layers only route). Unpruned, hub nodes accrete
  unbounded degree — memory *and* per-hop cost drift up as the index ages.
- **(14)** The whole beam — not just the best hit — seeds the next layer down:
  multiple entry points are the insurance against a single bad local minimum.

## 10. `index/router.py`

```python
a, b = self._rng.sample(replicas, 2)              # (1)
if a.inflight == b.inflight:
    choice = a if self._rng.random() < 0.5 else b # (2)
else:
    choice = a if a.inflight < b.inflight else b
choice.begin()                                    # (3)
```

- **(1)** `sample` (without replacement) not two `choice()` calls: comparing a
  replica against itself wastes the probe and biases toward the uniform-random
  regime exactly when the pool is small and needs the balancing most.
- **(2)** Explicit random tie-break. Breaking ties positionally ("first
  sampled wins") looks harmless but interacts with sampling order to bias
  load toward low ids from an idle start — visible in the balance test as a
  persistent skew.
- **(3)** The router increments `inflight` at route time (not when the query
  begins executing): the counter must reflect *committed* work, or two
  concurrent route() calls both see the same "idle" replica and pile on — the
  herd effect two-choices exists to prevent.

## 11. `sim/simulator.py`

```python
def step(self, arrivals, capacity_per_replica, dt):
    capacity = self.pool.ready * capacity_per_replica * dt     # (1)
    work = self.backlog + arrivals
    done = min(work, capacity)                                 # (2)
    self.backlog = work - done
    self.replica_seconds += self.pool.live * dt                # (3)
    return done
```

- **(1)** Only READY replicas serve. PROVISIONING capacity is precisely what a
  cold start denies you — the plant would prove nothing if ordered capacity
  worked immediately.
- **(2)** The entire fluid-queue model is this `min`: serve what you can,
  queue the rest. No per-request events — the question under study (does
  capacity arrive before demand?) lives at the backlog level, and the fluid
  plant makes the two controllers *exactly* comparable (same equations, same
  Poisson trace, only the brain differs).
- **(3)** Cost integrates `live = ready + provisioning`: you pay for a GPU
  from the moment you order it. Charging only for READY would make
  over-ordering look free and bias the comparison toward trigger-happy
  controllers.

```python
embed_wait = embed.wait_estimate(gpu_mu)                        # backlog/drain-rate
search_wait = max(search.wait_estimate(...),
                  _search_p99_wait(search.pool.ready, observed_rate, mu))  # (4)
p99 = embed_wait + batch_latency + search_wait + service        # (5)
```

- **(4)** The fluid backlog captures *overload* delay but reports ~0 for any
  stable pool — it has no variance. The Erlang-C p99 term
  (`ln(C/0.01)/(cμ−λ)`, the tail formula inverted at the 99th percentile)
  restores stochastic queueing. `max` of the two: each covers the regime where
  the other is blind — overload (fluid) and stable-but-tight (Erlang).
- **(5)** The scored latency is the *decomposition the SLO budget was written
  in* (ARCHITECTURE §4.2): batcher wait + batch service + search wait + search
  service. Violation-seconds — the headline metric — is just "how long was
  this sum above 300 ms," integrated.

And the baseline it beats, reproduced faithfully rather than strawmanned —
including HPA's tolerance band, downscale stabilization window, and, crucially:

```python
utilization = min(1.0, demand / ready_capacity)    # signal saturates at 1.0
desired = math.ceil(self.current * (utilization / self.target_util))
```

the `min(1.0, ·)` is HPA's structural ceiling: once drowning, the metric
cannot say *how much* extra is needed, so scale-up crawls in ×1/ρ steps —
each paying the full 90 s cold start. PULSAR's queueing inversion has no such
ceiling, which is half the reason it wins; the other half is ordering before
the wave, not after it.

---

# Hardening modules (added with the industrial edge-case suite)

## 12. `control/guardrails.py`

### `SignalSanitizer.sanitize` — check ordering is the algorithm

```python
if raw is None or not math.isfinite(raw):
    return SanitizedSignal(self._last_good, False, "nan-held")       # (1)
if raw < 0.0:
    return SanitizedSignal(self._last_good, False, "negative-held")  # (2)
...
ceiling = max(self._last_good * self.max_step_ratio,
              self._last_good + self.absolute_step_floor)            # (3)
if raw > ceiling:
    self._last_good = ceiling                                        # (4)
    return SanitizedSignal(ceiling, False, "spike-clamped")
...
if self._repeat_count >= self.freeze_ticks:
    return SanitizedSignal(raw, False, "frozen-signal")              # (5)
```

- **(1)** Garbage checks run first because NaN compares false to
  *everything* — if it reached the `raw > ceiling` comparison it would
  silently pass as "not a spike" and poison `_last_good`. Held value, not
  zero: reporting 0 tells the policy demand vanished and arms scale-down.
- **(2)** A negative rate is a counter reset, and the honest statement is
  "true rate unknown, non-negative" — the last good value is the best
  unbiased stand-in. Same anti-zero reasoning as (1).
- **(3)** Two-part ceiling: the ratio term handles normal levels; the
  absolute floor handles startup, where last_good=0 makes any ratio
  ceiling zero and would strangle the first real traffic forever.
- **(4)** The clamp *advances* `_last_good` to the ceiling — this is what
  lets a genuine flash crowd win an argument with the sanitizer: 8× per
  tick compounds through any real magnitude in a few ticks, while a
  one-tick artifact leaves behind only one tick of 8× over-planning.
- **(5)** Frozen detection uses *exact float repeats* — real rate
  estimates jitter in the low bits; only a hung exporter replays bit-
  identical values. The value is still returned (best available guess);
  only the trust bit drops.

### `RegimeDetector.observe` — CUSUM plus two guard rules

```python
if not trusted:
    return self._panic                                    # (6)
self._cusum = max(0.0, self._cusum + (z - self.drift_allowance))   # (7)
...
if z <= self.drift_allowance:
    self._calm_streak += 1                                # (8)
    if self._calm_streak >= self.calm_ticks:
        self._panic = False
        self._cusum = 0.0
else:
    self._calm_streak = 0
```

- **(6)** Patched telemetry contributes nothing in either direction:
  panicking on a sensor failure scales up on fiction; calming down because
  held values happen to match the forecast ends a real panic blind.
- **(7)** The `max(0, ·)` is what makes CUSUM one-sided: under-forecast
  ticks can pay down accumulated evidence to zero but never build a
  negative reserve — so a surge preceded by a lull is detected just as
  fast as one from steady state.
- **(8)** Exit requires `calm_ticks` *consecutive* quiet ticks; one hot
  tick resets the streak. Exiting on wall-clock (or on S dropping, which
  the one-sidedness makes slow anyway) would release scale-down mid-surge.

## 13. `control/budget.py` — the eviction-mirror and the two windows

```python
if len(self._fast) == self.fast_window_ticks and self._fast[0]:
    self._fast_bad -= 1                                   # (1)
self._fast.append(violated)
...
burn = max(self.burn_rate("fast"), self.burn_rate("slow"))  # (2)
```

- **(1)** The deque evicts automatically at maxlen; the violation counter
  must mirror that eviction *before* the append, by peeking at what is
  about to fall off. Recounting the deque instead would be O(window) per
  tick — this is O(1) and the reason windows can be hours long.
- **(2)** Worst window governs. Fast window = "on fire now"; slow window =
  "slowly bleeding"; each covers the other's blind spot (a bad hour that
  scrolled off fast; a fresh fire the slow window hasn't felt yet).

The multiplier map is three explicit linear segments (healthy / elevated /
crisis) with the healthy segment at *half slope* — savings are claimed
timidly, safety is bought boldly — and hard bounds at both ends so a
misconfigured SLO cannot zero the safety margin or request infinite fleet.

## 14. `control/spotmix.py` — one inequality, solved for od

```python
needed_od = math.ceil((baseline - (1.0 - L) * target) / L)   # (1)
od = min(target, max(self.min_on_demand, needed_od, 0))      # (2)
```

- **(1)** Derivation: require od + (1−L)·spot ≥ baseline with
  spot = target − od. Substitute, collect od terms:
  od·L ≥ baseline − (1−L)·target — one division later, the minimum
  on-demand count that survives losing fraction L of spot *simultaneously*
  (the correlated-revocation case, which is the case that happens).
  `ceil` rounds against optimism.
- **(2)** Clamps in the right order: never below the absolute floor (a
  fully-spot fleet can reach ready_count 0 in one revocation wave), never
  above target. When baseline is small relative to target — i.e. most of
  the target is σ-headroom — needed_od goes *negative* and the whole
  surplus rides spot: losing insurance capacity is survivable by
  definition, so it should be bought at the cheap price.

`PreemptiblePool.preempt_spot` reuses `scale_to` for the revocation —
preemption *is* a forced scale-down with a deadline, so pending orders
cancel free and busy workers DRAIN through the notice window. It
deliberately does **not** auto-replace: re-ordering spot into a zone that
just reclaimed capacity buys the next preemption; replacement belongs to
the controller's next tick, with fresh information.

## 15. `control/degradation.py` — the ladder's two clocks

```python
if pressure >= self.degrade_at and not self.fully_degraded:
    self._rung += 1                                       # (1)
    self._last_recover = now                              # (2)
elif (pressure < self.recover_at                          # (3)
      and not self.at_full_quality
      and now - self._last_recover >= self.recover_cooldown_s):
    self._rung -= 1
    self._last_recover = now                              # (4)
```

- **(1)** Down: one rung per tick, no cooldown. Each rung roughly halves
  beam work, so consecutive ticks can shed 8× work in three ticks — fast
  enough for any surge, without a special "emergency drop to floor" path.
- **(2)** Degrading resets the *recovery* clock: fresh degradation is
  proof the system is not ready to climb, so the next recovery attempt
  starts its waiting period from now.
- **(3)** Recovery needs all three: low pressure (below `recover_at`, not
  merely below `degrade_at` — the gap is the hysteresis band that prevents
  rung-flapping at the boundary), somewhere to climb to, and an elapsed
  cooldown.
- **(4)** Re-arm on every recovered rung: climbing the whole ladder takes
  `rungs × cooldown` of *sustained* health, so a brief lull inside a storm
  restores one rung at most, not full quality.

### Controller integration (`controller.tick`, hardened path)

```python
z = (arrival_rate - self._pending_forecast1) / sigma_prev    # (1)
in_panic = self.regime_detector.observe(z, trusted=trusted)
self.forecaster.update(arrival_rate)
...
k = plane.headroom_sigmas * budget_mult * panic_mult         # (2)
...
if in_panic or not trusted:
    raw_target = max(raw_target, plane.policy.current)       # (3)
```

- **(1)** The residual is normalized by sigma *read before*
  `forecaster.update()` absorbs the observation — the same pre-update
  honesty rule as Holt-Winters' own residual: score the forecast that was
  acted on, with the uncertainty that was believed at the time.
- **(2)** The three headroom factors are orthogonal and multiplicative:
  per-plane risk appetite (constant, from lead time), budget state (slow,
  hours), panic (binary, now). Each answers a different question, so none
  can be folded into another without losing its audit trail.
- **(3)** Panic/distrust pins the raw target at no-lower-than-current
  *before* the policy sees it, rather than bypassing the policy: scale-up
  still flows through the same cooldown machinery, the decision log stays
  in one place, and the freeze composes with (rather than fights) the
  policy's own hysteresis.
