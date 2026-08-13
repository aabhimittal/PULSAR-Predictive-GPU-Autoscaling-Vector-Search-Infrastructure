# PULSAR — Predictive GPU-Autoscaling Vector Search Infrastructure

**P**redictive **U**tilization-based **L**atency-aware **S**caling for **A**NN **R**etrieval.

Most "vector DB + GPU" projects are wrapper code around a managed SDK. PULSAR is
built on a different observation:

> A vector search stack is **two systems with opposite physics** wearing one API.
> The **embedding plane** is GPU-bound: throughput comes from dynamic batching,
> capacity arrives in whole accelerators, and a new accelerator takes ~90–180 s
> to cold-start. The **search plane** is memory-bound: ANN latency is pointer
> chasing through an HNSW graph in RAM, replicas warm in seconds, but each must
> hold the index. Almost nobody open-sources a system that scales **both planes
> together, predictively** — reacting to utilization is already too late when
> capacity has a 90-second lead time.

PULSAR forecasts the arrival rate over each plane's *provisioning lead time*,
sizes each plane with the right capacity model — a **batching throughput model**
for GPUs, **Erlang-C queueing theory** for search — and orders capacity *before*
the load arrives.

```
$ python -m pulsar.sim.run_demo

  >> PULSAR cut SLO violation time by 33% (245s -> 163s) with 1.10x the GPU cost

  [reactive]   p99 est. ▁▁▁▁▁▁▁▁▁▁▁▁▁▁▅█▁▁▁▁▁ ... ▁▁████▁▁▁ ...   (SLO 300 ms)
  [predictive] p99 est. ▁▁▁▁▁▁▁▁▁▁▁▁▁▁▃▁▁▁▁▁▁ ... ▁▁████▁▁▁ ...   (SLO 300 ms)
                              ^ day-1 ramp            ^ flash crowd
```

Read the sparklines closely, because they encode the honest version of the claim:

- **Day-1 diurnal ramp**: reactive violates hard (it discovers demand, then eats
  a 90 s GPU cold-start at max queue depth). Predictive violates briefly (its
  seasonal model hasn't seen a full day yet, but drift extrapolation + headroom
  soften the hit).
- **Day-2 diurnal ramp**: predictive has learned the season → **zero violations**.
  Reactive violates again, identically — it can never learn.
- **Flash crowd (+600 qps in 30 s on day 2)**: both violate. *No forecaster can
  see a flash crowd coming.* PULSAR's defense there is uncertainty headroom
  (k·σ of recent forecast error) and lead-time-aware replanning, which bound the
  damage (peak backlog 15k vs 41k requests) — but a system that claimed zero
  flash-crowd violations under a 90 s cold start would be lying to you.

---

## The core insight, quantified

Why can't one autoscaler with one policy serve both planes?

| | Embedding plane | ANN search plane |
|---|---|---|
| Bottleneck | GPU FLOPs / VRAM | RAM size + memory bandwidth |
| Service discipline | **batched** — correlated groups | per-query |
| Right capacity model | throughput: `μ(b) = b / (α + βb)` | **Erlang-C** M/M/c on latency SLO |
| Provisioning lead time | 90–180 s (node + image + weights + CUDA) | 5–30 s (spawn + mmap shard) |
| Cost of being late | queue explodes at max λ | p99 degrades |
| Cost of being early | $ (GPUs are expensive) | RAM (comparatively cheap) |
| Scale-down risk | re-acquiring = full cold start | cheap to reverse |

Different lead times mean the two planes need **different forecast horizons**
(the GPU plane plans ~90 s out, where forecasts are less certain — so it also
carries more headroom and a more conservative scale-down policy). Different
service disciplines mean **different math** converts demand to replicas. Same
demand signal, two control laws. That is the whole architecture:

```mermaid
flowchart LR
    subgraph telemetry
        RC[RateCounter λ] --> FE
        GPU[GpuTelemetrySource] -.-> CTL
    end
    subgraph forecast
        FE[ForecastEnsemble<br/>naive + drift + Holt-Winters<br/>inverse-MAE weighted]
    end
    subgraph control
        CTL[PredictiveAutoscaler]
        FE -->|"peak over lead-time window + k·σ"| CTL
        CTL -->|"GpuBatchModel"| PE[ScalingPolicy embed]
        CTL -->|"Erlang-C"| PS[ScalingPolicy search]
    end
    PE -->|scale_to| POOL[ElasticGpuPool<br/>DynamicBatcher → GPU workers<br/>90s cold start]
    PS -->|scale_to| ANN[Search replicas<br/>HNSW shards, QueryRouter p2c<br/>20s warm-up]
    Q[queries] --> POOL -->|embeddings| ANN --> R[results]
```

## What's inside (all from scratch, numpy is the only dependency)

| Package | What | Why it's not a wrapper |
|---|---|---|
| `pulsar/forecast` | Online additive **Holt-Winters** + naive/drift **ensemble** with inverse-error weights | O(1)/observation, explainable at 3am, robust via Bates–Granger combination |
| `pulsar/control` | **Erlang-B/C** (stable recurrence, no factorials), SLO→replicas inversion, **GPU batching model**, hysteresis/cooldown **policy**, two-plane **controller** | Scales on the *latency SLO directly*, not a utilization threshold; encodes asymmetric risk (late-up ≫ late-down) |
| `pulsar/embed` | **DynamicBatcher** (size + deadline triggers), **ElasticGpuPool** (PROVISIONING→READY→DRAINING lifecycle) | Models the cold start that makes prediction necessary; drains instead of killing |
| `pulsar/index` | **HNSW from scratch** (~200 lines, beam search over layered graph), **Pinecone/Milvus adapters** behind one interface, **power-of-two-choices router** | You can see *why* search is memory-bound; managed backends slot in without touching the controller |
| `pulsar/telemetry` | EWMA, exact windowed quantiles, rate counter; NVML source + simulated GPU | Streaming, O(log n), exact p99 (a sketch that under-reports p99 erodes the SLO silently) |
| `pulsar/sim` | Diurnal + flash-crowd workload, fluid-queue plant, **reactive-HPA baseline vs PULSAR** shoot-out | The claim is a regression test, not a slide |

## Quickstart

```bash
pip install numpy            # the only runtime dependency
python -m pulsar.sim.run_demo          # the full shoot-out + serving-path demo
pip install pytest && python -m pytest # 70 tests, incl. the closed-loop claim
```

Use the pieces directly:

```python
from pulsar.control.controller import PredictiveAutoscaler, make_default_planes
from pulsar.control.queueing import GpuBatchModel

planes = make_default_planes(
    gpu_model=GpuBatchModel(alpha=0.012, beta=0.002, max_batch=32),
    search_mu=125.0,            # queries/s one search replica sustains
    search_wait_slo_s=0.050,    # p99 queueing-wait budget
)
ctl = PredictiveAutoscaler(planes, season_length_ticks=17280, tick_period_s=5.0)

# every 5 s:
decisions = ctl.tick(now, observed_qps)
k8s_scale("embed-gpu-pool",  decisions["embed-gpu"].target)   # e.g. KEDA/HPA external metric
k8s_scale("milvus-querynode", decisions["search-ann"].target)
```

Swap the search backend without touching the controller:

```python
from pulsar.index.backends import LocalHNSWBackend, PineconeBackend, MilvusBackend
backend = LocalHNSWBackend(dim=768)                       # self-hosted plane
# backend = PineconeBackend("my-index")                   # serverless: search plane
# backend = MilvusBackend("my_collection", uri="http://") #   becomes vendor's problem
```

With **Pinecone serverless** the search plane leaves your capacity domain — but
the embedding plane is still yours, and still GPU-bound: run PULSAR with just
the `embed-gpu` plane. With **self-hosted Milvus**, PULSAR's Erlang-C target
maps directly onto queryNode replica count. That asymmetry — *you can outsource
the memory plane but never the compute plane* — is why the GPU controller is
the load-bearing half of this project.

## Industrial hardening

Everything above assumes clean sensors, a truthful forecaster, and reliable
GPUs. Production grants none of those, so PULSAR ships four more layers —
each one is "what pages an SRE at 3am," turned into a component with tests:

| Layer | Failure it absorbs | Mechanism |
|---|---|---|
| `SignalSanitizer` | NaN/±inf from metric relays, negative rates from counter resets, 1e9-qps scrape artifacts, **frozen exporters** | Finite/non-negative guarantee, ratio-bounded steps (real flash crowds pass within ~3 ticks; artifacts don't), exact-repeat freeze detection. Patched samples are marked **untrusted** — used for capacity, never for scale-down or panic evidence |
| `RegimeDetector` | The forecast being *confidently wrong* (regime change, unmodeled event) | One-sided **CUSUM** on normalized residuals: many small over-forecast errors integrate into a panic signal noise can't fake. Panic = plan on observed demand, boost headroom 1.5×, **freeze scale-down**; exits only after sustained calm |
| `ErrorBudget` | Hand-tuned headroom being wrong in both directions | SRE-style multi-window (1 h + 6 h) **burn rates** modulate the k in k·σ within [0.5, 3]: burning budget buys insurance, healthy budget shaves cost — asymmetric slopes, auditable piecewise-linear map |
| `SpotMixPlanner` + `PreemptiblePool` | Spot GPU preemption (correlated, at peak, 120 s notice) | Maximize spot subject to a hard invariant: **on-demand + surviving spot ≥ baseline demand** even if half the spot fleet vanishes at once. Demo: 47% cheaper than all-on-demand, survives a full-zone drill. Preemption = forced drain, never a kill |
| `AdaptiveEfController` | The 90 s gap where no replica can arrive in time | **Recall as a capacity reserve with zero cold start**: degrade HNSW `ef` down a ladder (128→96→64→32) one rung per tick under pressure, recover one rung per minute with a hysteresis band. Every degraded query is counted — quality loss is never silent |

Guardrails are **on by default** (`PredictiveAutoscaler(..., harden=False)` gives
the naked loop for study). The edge cases are pinned in
`tests/test_industrial_edge_cases.py`: NaN storms, counter resets, sustained
overload at the fleet cap, weeks of zero traffic, 2000-replica Erlang tiers,
backwards clocks (NTP steps), 500 identical vectors, NaN vectors, float32
overflow magnitudes, misconfigured season lengths, and DST-style phase jumps.

## Documentation

- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — the conceptual analysis in
  depth: the two-plane thesis, why Erlang-C instead of utilization thresholds,
  why Holt-Winters instead of an LSTM, the control-theoretic view (lead-time
  compensation, hysteresis as asymmetric loss), what the simulation does and
  does not prove, and how this maps onto Kubernetes/KEDA, Pinecone and Milvus.
- **[docs/CODE_WALKTHROUGH.md](docs/CODE_WALKTHROUGH.md)** — line-by-line
  reasoning through every core algorithm: the Holt-Winters update, the Erlang
  recurrence, SLO inversion, the batching model, the policy state machine, the
  controller tick, HNSW insert/search, power-of-two-choices, and the fluid
  simulator.

## Honest limitations

- The GPU is *simulated* (a calibrated α + βb latency model + cold-start delay),
  so results demonstrate the **control problem**, not CUDA engineering. The
  NVML telemetry source and the batching model are the seams where real
  hardware plugs in.
- The fluid-queue plant underestimates variance relative to a discrete-event
  simulation; the Erlang-C term is layered on top to recover tail behavior.
- HNSW here supports insert + search (no delete/repair), enough to make the
  memory-bound argument concrete — it is not a hnswlib replacement.
- Flash crowds are and will remain unforecastable; PULSAR bounds the damage,
  it does not abolish it.

## License

MIT — see [LICENSE](LICENSE).
