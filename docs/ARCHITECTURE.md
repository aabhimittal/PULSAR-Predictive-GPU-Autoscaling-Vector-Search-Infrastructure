# PULSAR Architecture — Conceptual Analysis in Depth

This document is the *why* behind every load-bearing decision. The
line-by-line *how* lives in [CODE_WALKTHROUGH.md](CODE_WALKTHROUGH.md).

---

## 1. The two-plane thesis

A production vector search pipeline does two jobs per query:

1. **Embed** the query text/image into a vector — a forward pass through a
   transformer encoder on a GPU.
2. **Search** an ANN index for that vector's nearest neighbors — a graph
   traversal in RAM.

These jobs live in the same request path but in different physical regimes:

**The embedding plane is a throughput machine.** A GPU's arithmetic units are
only profitable when saturated, and a single embedding request cannot saturate
them: the fixed cost of a kernel launch + host↔device transfer (call it α,
~10–20 ms) dwarfs the marginal cost of one more item in the batch (β, ~1–4 ms).
So the plane's fundamental operation is the *batch*, its throughput per worker
is `μ(b) = b/(α+βb)` (saturating at 1/β), and its capacity comes in indivisible,
expensive units that take **minutes** to provision: allocate a GPU node, pull a
multi-GB container, load weights into VRAM, initialize CUDA. Latency of scaling
is the defining constraint.

**The search plane is a memory machine.** HNSW search does almost no
arithmetic — a few hundred distance computations — but each graph hop is a
dependent random memory access with no locality. Throughput is bounded by
memory latency/bandwidth, not FLOPs; adding a replica means having the index
bytes available (mmap a shard, seconds), not acquiring scarce silicon. Its
constraint is *capacity floor* (the index must fit in RAM somewhere) and *tail
latency*, not provisioning lag.

The consequence: **any single scaling policy is wrong for at least one plane.**
A policy conservative enough for GPU scale-down (losing a warm GPU costs a 90 s
cold start to undo) wastes money on search replicas; a policy fast enough for
search would thrash the GPU pool. A utilization target tuned for batch-served
GPUs misreads an M/M/c search tier, and vice versa. PULSAR therefore runs one
demand signal through **two capacity models and two policies** — the
controller (`control/controller.py`) is plane-generic; the physics live in the
injected `capacity_model` and `ScalingPolicy`.

## 2. Why *predictive* — the lead-time argument

Classical autoscaling (Kubernetes HPA, ECS target tracking) is a feedback
controller on measured utilization: `desired = current · observed/target`. It
has a structural flaw for GPU workloads that no tuning can remove — it is
**causal**. It can only respond to load that already exists. The timeline of a
reactive scale-up during a ramp:

```
t=0     λ crosses capacity·ρ_target       (queue starts growing)
t=15    next HPA sync observes util>ρ     (sync period)
t=15    orders ceil(c·util/ρ) replicas    (util saturates at 1.0 → step capped!)
t=105   replicas actually READY           (90 s GPU cold start)
        ...during those 105 s the queue integrated (λ - μc) dt
t=105   often STILL insufficient → repeat, each round paying full cold start
```

Two compounding failures:

1. **Lead-time blindness.** The information "you will need 6 GPUs in 90
   seconds" exists in the diurnal pattern, but a feedback controller cannot use
   it. The queue must *hurt first*.
2. **Signal saturation.** Utilization ≤ 1.0 by definition. Once the pool
   drowns, the metric can't express *how much* extra is needed, so HPA climbs
   in multiplicative steps of at most `1/ρ_target` per sync, each paying the
   full cold start. (PULSAR's queueing models don't saturate: demand → replicas
   directly.)

PULSAR replaces "react to utilization" with **plan against forecast demand over
the provisioning lead time**:

```
demand_plan = max(λ_now, max_{h ∈ [1, lead/Δt + 1]} forecast(h)) + k·σ
```

Each term is a distinct defense:
- `max over the window` — capacity ordered now serves the *whole* window until
  the next order can land, so plan for the window's **peak**, not its endpoint
  (an endpoint forecast under-provisions mid-window peaks on concave ramps).
- `max(λ_now, ·)` — the forecast is never trusted *below* observed reality;
  during a surge onset, forecasts lag and the current rate is the one number
  that isn't a guess.
- `k·σ` — σ is the EWMA of recent one-step forecast errors. When traffic is
  calm, σ shrinks and headroom is nearly free; when the world stops being
  predictable (flash crowd, regime change), σ inflates *within a few ticks* and
  buys insurance exactly when it's needed. This is the honest budget for the
  unforecastable.

This is feed-forward control layered on feedback — in process-control terms, a
Smith-predictor-flavored answer to dead time in the actuator path: the plant
(GPU pool) has a 90 s pure delay, and pure feedback around a pure delay is
always either slow or oscillatory.

## 3. Forecasting: why Holt-Winters + an ensemble

Requirements for a forecaster embedded in a control loop that runs forever:
O(1) update, bounded memory, no training pipeline, explainable state, graceful
degradation. That eliminates most of the deep menu immediately and leaves
exponential-smoothing families.

**Additive Holt-Winters** encodes exactly the structure production traffic has
— level + slow trend + strong daily season — in `2 + season_length` floats.
Additive rather than multiplicative because arrival rates pass near zero at
night, where multiplicative seasonals (which divide by level) explode.

But HW has known failure modes: cold start (needs a full season), regime
changes (stale seasonals mislead), and pure ramps (trend term lags). So PULSAR
runs a 3-member **ensemble** — naive (last value), drift (recent slope
extrapolated), HW — blended by inverse recent MAE (Bates & Granger 1969). The
weighting is the interesting part: it is *itself a feedback loop on forecast
skill*. Whichever model has been right lately dominates; a member that goes
insane sees its weight collapse within one error half-life. On day 1 the
ensemble leans on naive+drift (HW isn't ready); by day 2 HW carries ~all the
weight on the ramps. Robustness > peak accuracy, because the downstream
consumer converts forecast error directly into either dollars or SLO burn.

**What forecasting cannot do:** flash crowds. This deserves to be said plainly
because it is where "predictive autoscaling" marketing usually lies. A flash
crowd is definitionally the event with no precursor in the series. PULSAR's
answer is layered: σ-headroom absorbs the first seconds, `max(λ_now, ·)`
switches planning to observed reality immediately, drift extrapolates the surge
while it grows, and the un-capped scale-up policy orders the full deficit in
one shot. The simulator shows the honest result: violations still occur during
the cold-start window; they are bounded, not abolished (peak backlog 15k vs
41k for reactive).

## 4. Sizing: queueing theory instead of thresholds

### 4.1 Search plane — Erlang-C

Model each search replica as a server with exponential service rate μ; the
tier is M/M/c. Erlang-C gives the probability an arrival queues:

```
C(c, a) = ErlangC,  a = λ/μ,  P(wait > t) = C(c,a) · e^{-(cμ-λ)t}
```

Invert for the smallest `c` with `P(wait > SLO) ≤ 1 - percentile` — replicas
from the p99 latency target *directly*. Two properties matter:

- **Nonlinearity.** Near saturation, one replica is the difference between
  50 ms and 5 s of queueing; far from it, one replica is noise. A linear
  utilization rule can't represent this cliff; Erlang-C *is* the cliff.
- **Pooling economies.** At fixed utilization, larger pools queue less
  (statistical multiplexing). Erlang-C lets big pools run hotter at the same
  SLO — a fixed 70 %-util rule over-provisions large tiers and *under*-
  provisions small ones, invisibly.

Assumptions and their honesty: Poisson arrivals are reasonable for large
independent user populations (and the plant's arrivals *are* Poisson-sampled);
exponential service is wrong-ish for ANN (latency is closer to lognormal), but
M/M/c is used as a conservative sizing bound with the fluid backlog term
layered on top — and the router (power-of-two-choices) exists precisely to
keep the "identical servers" assumption approximately true.

### 4.2 Embedding plane — batching throughput model

Erlang-C is *invalid* for the GPU plane: service is not per-item i.i.d. —
items are served in correlated batches, and per-item service time *depends on
the batch you ride in*. Instead: a worker at full batch sustains
`μ_max = B/(α+βB)` items/s; required workers is a direct throughput cover:

```
workers = ceil( λ_plan / (μ_max · ρ_target) )
```

with `ρ_target ≈ 0.75` doing the tail-latency work that Erlang-C did for
search: below saturation, an arriving item's delay is bounded by the batcher's
deadline (`max_wait`) plus one batch service — both constants — so keeping
utilization bounded *is* the latency guarantee, in a way it never is for
unbatched M/M/c service.

The batcher itself (`embed/batcher.py`) closes a batch on
`size ≥ max_batch` **or** `oldest wait ≥ max_wait`, giving a clean latency
decomposition: `batching cost ≤ max_wait` always, regardless of traffic. At
high λ the size trigger dominates (full batches, best economics); at low λ the
deadline dominates (latency protected, efficiency sacrificed) — the correct
direction of that trade at both ends, automatically.

## 5. The policy layer: asymmetric loss, explicitly encoded

The capacity models are memoryless functions; `ScalingPolicy` adds the state
that keeps a formula from thrashing a real fleet. Every rule is an encoding of
one asymmetry — *scaling up late costs SLO; scaling down late costs only
money*:

- **Scale-up: immediate and un-capped.** Rate-limiting scale-up converts
  forecast accuracy into outage. (Contrast HPA's multiplicative climb.)
- **Scale-down: evidence + cooldown + step limit.** Requires the lower target
  to persist `down_stability_ticks` consecutive ticks (hysteresis — one noisy
  dip must not release a GPU that costs 90 s to reacquire), spaced by a long
  cooldown, at most `max_down_step` at a time.
- **Demand resets the down-streak** — a single tick needing more capacity is
  proof the pool isn't oversized.
- Per-plane tuning: the GPU plane gets the long cooldown (180 s) and step 1;
  the search plane can afford to be twitchier. Same machine, different loss
  ratios.

The pool (`embed/pool.py`) completes the story with lifecycle correctness:
**PROVISIONING counts toward the target** (otherwise every tick during a cold
start re-orders capacity and the pool overshoots by `lead/Δt`); scale-down
**cancels PROVISIONING before touching READY** (undelivered capacity is free
to cancel); READY workers **drain** (finish the in-flight batch) rather than
die, so cost optimization never manufactures errors.

## 6. The search side: HNSW, sharding, routing

HNSW is implemented from scratch (~200 lines) because the memory-bound claim
should be *visible in code*: `_search_layer` is a beam search whose inner loop
is "fetch neighbor list → compute a few distances → follow pointers." No
arithmetic intensity, no reuse — a memory-latency benchmark wearing an
algorithm costume. Query-time `ef` is the knob that trades recall against
latency *without rebuilding* — an autoscaler-friendly property (under pressure
you can shed load by lowering ef before you can add a replica).

Replication scales QPS; sharding scales corpus. Both need a router, and the
router is an SLO component: p99 is set by the unluckiest replica. Uniform
random routing leaves a `Θ(log n/log log n)` max-load gap; sampling two
replicas and picking the less loaded (power-of-two-choices) collapses it to
`Θ(log log n)` using only per-replica counters — no global view to go stale
mid-burst. It also keeps the load even enough that Erlang-C's identical-server
assumption holds.

**Managed backends.** `VectorBackend` is one interface with three lives:
`LocalHNSWBackend` (both planes yours — full PULSAR), `MilvusBackend`
(self-hosted: PULSAR's Erlang-C target drives queryNode count),
`PineconeBackend` (serverless: search capacity is the vendor's problem). In
every case the embedding plane remains yours and GPU-bound. *You can outsource
the memory plane; you cannot outsource the compute plane.* That asymmetry is
why the GPU half of PULSAR is the load-bearing half.

## 7. The simulator: what it proves and what it doesn't

Fluid-queue plant: per tick, each plane integrates
`backlog += arrivals − min(work, ready·μ·dt)`; latency estimate =
`backlog/drain rate` + deterministic service + the search plane's Erlang-C p99
wait. Arrivals are Poisson-sampled from a diurnal (sin⁴, sharpened shoulders)
+ flash-crowd rate. Both controllers face **the same plant, the same seeds,
the same causally-available signal** (trailing-window rate estimate) — the
only varied factor is the brain. Cost = live replica-seconds (you pay for
PROVISIONING too).

What it demonstrates: the *control claim* — with realistic lead times, a
forecast-driven controller dominates a feedback controller on predictable
structure and bounds damage on unpredictable spikes, at comparable cost. What
it does **not** demonstrate: CUDA engineering, network jitter, correlated
service-time noise, multi-tenant interference. The seams for real hardware are
explicit: `NvmlTelemetrySource` for telemetry, `GpuBatchModel(α, β)` to be
fitted to a profiled encoder, `scale_to()` to be backed by a Kubernetes client.

## 8. Mapping to production

| PULSAR concept | Production realization |
|---|---|
| `PredictiveAutoscaler.tick` | controller pod, 5 s loop, or KEDA external scaler gRPC |
| `decisions["embed-gpu"].target` | `scale` on a GPU Deployment / Ray Serve replicas / KEDA `ScaledObject` |
| `decisions["search-ann"].target` | Milvus queryNode count (operator CR), or your own searcher Deployment |
| `GpuBatchModel(α, β)` | fit to profiler traces of your encoder (two linear-regression coefficients) |
| `season_length_ticks` | 86400 / tick_period (real days, not compressed ones) |
| `DynamicBatcher` | Triton dynamic batching / TEI / vLLM — same two triggers, same trade |
| `SimulatedGpuSource` | `NvmlTelemetrySource` (pynvml), DCGM exporter |

Design rule that survives contact with all of these: **the controller consumes
a demand signal and emits integer targets** — everything vendor-specific stays
behind `capacity_model` and the actuation edge.

## 9. Industrial hardening: the second 90%

Sections 1–8 describe a controller that is *right* when its inputs are
right. Production adds the second problem: staying safe when they are not.
Four layers, each mapped to a real incident class.

### 9.1 The sensor lies (`SignalSanitizer`)

The arrival-rate signal arrives through a metrics pipeline that produces,
routinely: NaN (empty-window division), negative rates (counter resets),
absurd one-tick spikes (half-written scrapes), and — most dangerous —
frozen values from a hung exporter, where every individual sample looks
plausible. The sanitizer's contract is narrow and total: output is always
finite, non-negative, and rate-of-change-bounded; and every output carries
a **trust bit**. The trust bit is the design's center of gravity: patched
values are still *used* (capacity keeps flowing) but a system may never
take an aggressive action — scale down, enter or exit panic — on evidence
it manufactured itself. Distrust quietly converts the controller into a
hold-what-you-have controller until the sensor heals.

The step-ratio clamp deserves its asymmetry note: it accepts the
*direction* of a spike immediately and compounds 8× per tick, so a genuine
flash crowd is fully believed within ~3 ticks, while a one-tick counter
artifact costs at most one tick of modest over-provisioning. The clamp is
calibrated to physics ("can demand really 10,000× in five seconds?"), not
to comfort.

### 9.2 The model lies (`RegimeDetector`)

Forecast + headroom handles the world the model has seen. A regime change
— product launch, region failover into this region, a bot — produces a
different signature: the residual becomes *persistently one-sided* while
each individual tick stays unremarkable. That signature is exactly what a
one-sided CUSUM integrates: `S = max(0, S + z − k)` accumulates only the
excess beyond ordinary error, so white noise cancels while a sustained
1σ shift walks over the threshold in ~10 ticks. Panic mode then makes the
only defensible moves: stop trusting the forecast downward (scale-down
frozen), keep trusting it upward, boost headroom by a fixed factor
(σ itself lags by its half-life — the boost bridges that lag), and exit
only after `calm_ticks` *consecutive* quiet ticks, because exiting on a
timer releases capacity mid-surge.

### 9.3 The economics drift (`ErrorBudget`)

The k in k·σ encodes "how afraid are we" — and fear should be a function
of the SLO account balance, which SRE practice already measures as burn
rate. Two windows (≈1 h, ≈6 h) because each alone fails in a known way:
fast-only forgets a bad hour the moment it scrolls off; slow-only reacts
to a fire an hour late. The worst window governs. The output is a bounded
multiplier on k, deliberately piecewise-linear: the safety valve must be
auditable in a postmortem, and the easing below burn=1 runs at half slope
because claiming savings should be timid while buying safety is not.

### 9.4 The substrate is revocable (`SpotMixPlanner` / `PreemptiblePool`)

Spot GPUs are 60–90% cheaper and can vanish with 120 s notice — and
revocations correlate (a zonal capacity crunch takes a slab of the fleet
at once, usually at peak). The planner's single invariant: after losing a
budgeted fraction L of spot simultaneously, on-demand plus surviving spot
still covers *baseline* (un-headroomed) demand — then maximize spot within
that. Algebra: `od ≥ (baseline − (1−L)·spot_total) / L`. Headroom
capacity rides spot (losing insurance is survivable); baseline rides
on-demand. Preemption is modeled as a forced scale-down with a deadline —
drain, never kill — and the pool does *not* auto-replace: re-ordering spot
into a crunching zone just buys the next preemption, so replacement is the
controller's next-tick decision with fresh information.

### 9.5 Quality is a capacity reserve (`AdaptiveEfController`)

Every actuator above delivers capacity in seconds-to-minutes. HNSW's `ef`
delivers it on the *next query*: lowering the beam width sheds real work
instantly, paying in recall instead of dollars. The ladder degrades fast
(a rung per tick under pressure — each rung ≈ halves search work) and
recovers slow (a rung per minute, inside a hysteresis band), mirroring the
scale-up/scale-down asymmetry in the quality domain. Two rules keep it
honest: degradation is *accounted* (every reduced-recall query counted —
silent quality loss is how regressions ship), and the ladder bottoms out
at an explicit floor rather than degrading to garbage.

### 9.6 What the edge-case suite pins

`tests/test_industrial_edge_cases.py` encodes the incident catalog as
regression tests: NaN storms and counter resets (fleet held, not zeroed,
not maxed); scrape spikes (bounded response, fast recovery); sustained
overload beyond the fleet cap (pinned, numerically sane); weeks of zero
traffic (floor, finite forecasts); 2000-replica Erlang tiers and p99.9
targets; backwards clocks in batcher and policy (NTP steps happen);
adversarial indexes (500 identical vectors, NaN vectors, float32-overflow
magnitudes, k > corpus); season-length misconfiguration (ensemble refuses
to let the broken member dominate) and DST-style phase jumps (re-locks
within seasons). The headline reactive-vs-predictive claim is re-asserted
*with all guardrails active* — hardening must not cost the win it protects.
