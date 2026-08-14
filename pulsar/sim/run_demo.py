"""Demo CLI: `python -m pulsar.sim.run_demo` (or `pulsar-sim` if installed).

Part 1 runs the closed-loop autoscaling shoot-out (reactive HPA baseline
vs PULSAR predictive) on an identical two-day workload trace with a
day-two flash crowd, and prints violation-seconds and replica cost.

Part 2 exercises the serving-path components end to end on real data:
builds the from-scratch HNSW index, measures recall against brute force,
and shows the dynamic batcher's throughput economics on the GPU model.
"""

from __future__ import annotations

import argparse

import numpy as np

from pulsar.control.degradation import AdaptiveEfController
from pulsar.control.queueing import GpuBatchModel
from pulsar.control.spotmix import PreemptiblePool, SpotMixPlanner
from pulsar.index.hnsw import HNSWIndex
from pulsar.sim.simulator import SimConfig, SimResult, simulate
from pulsar.sim.workload import FlashCrowd, WorkloadModel

SPARK = "▁▂▃▄▅▆▇█"


def sparkline(values: list[float], width: int = 72) -> str:
    """Downsample by bucket-max (peaks matter; means hide them)."""
    if not values:
        return ""
    bucket = max(1, len(values) // width)
    peaks = [max(values[i : i + bucket]) for i in range(0, len(values), bucket)]
    lo, hi = min(peaks), max(peaks)
    span = (hi - lo) or 1.0
    return "".join(SPARK[int((v - lo) / span * (len(SPARK) - 1))] for v in peaks)


def summarize(r: SimResult, cfg: SimConfig) -> None:
    print(f"\n  [{r.name}]")
    print(f"    SLO violation time : {r.violation_seconds:8.0f} s")
    print(f"    GPU cost           : {r.gpu_seconds:8.0f} replica-s"
          f"  ({r.gpu_hours:.2f} GPU-h)")
    print(f"    search cost        : {r.search_replica_seconds:8.0f} replica-s")
    print(f"    peak total backlog : {r.peak_backlog:8.0f} requests")
    print(f"    demand   {sparkline(r.demand_series)}")
    print(f"    gpus     {sparkline([float(g) for g in r.gpu_series])}"
          f"  (max {max(r.gpu_series)})")
    print(f"    search   {sparkline([float(s) for s in r.search_series])}"
          f"  (max {max(r.search_series)})")
    print(f"    p99 est. {sparkline([min(v, 2.0) for v in r.p99_series])}"
          f"  (SLO {cfg.slo_end_to_end_s * 1000:.0f} ms)")


def run_autoscaling_comparison(seed: int) -> None:
    print("=" * 78)
    print("PART 1 — closed-loop autoscaling: reactive (HPA-style) vs PULSAR")
    print("=" * 78)
    cfg = SimConfig()
    workload = WorkloadModel(
        base_qps=100.0,
        peak_qps=800.0,
        day_length_s=2400.0,
        seed=seed,
        flash_crowds=[
            # Mid-morning of "day 2": ramps 0->600 extra qps in 30 s.
            FlashCrowd(start_s=2400.0 + 950.0, peak_extra_qps=600.0),
        ],
    )
    print(f"\nworkload: {cfg.duration_s:.0f}s ({cfg.duration_s / workload.day_length_s:.0f}"
          f" compressed days), base {workload.base_qps:.0f} qps,"
          f" diurnal peak {workload.peak_qps:.0f} qps,"
          f" flash crowd +600 qps on day 2")
    print(f"plant: GPU cold-start {cfg.gpu_startup_s:.0f}s,"
          f" search warm-up {cfg.search_startup_s:.0f}s,"
          f" end-to-end SLO {cfg.slo_end_to_end_s * 1000:.0f} ms")

    results = []
    for name in ("reactive", "predictive"):
        # Recreate the workload per run so both controllers consume an
        # identical Poisson trace (same seed, same draw sequence).
        wl = WorkloadModel(
            base_qps=workload.base_qps,
            peak_qps=workload.peak_qps,
            day_length_s=workload.day_length_s,
            seed=seed,
            flash_crowds=list(workload.flash_crowds),
        )
        results.append(simulate(name, wl, cfg))
    for r in results:
        summarize(r, cfg)

    reactive, predictive = results
    if reactive.violation_seconds > 0:
        cut = 100.0 * (1.0 - predictive.violation_seconds / reactive.violation_seconds)
        print(f"\n  >> PULSAR cut SLO violation time by {cut:.0f}% "
              f"({reactive.violation_seconds:.0f}s -> {predictive.violation_seconds:.0f}s)"
              f" with {predictive.gpu_seconds / max(1.0, reactive.gpu_seconds):.2f}x"
              f" the GPU cost")


def run_serving_path_demo(seed: int) -> None:
    print("\n" + "=" * 78)
    print("PART 2 — serving path: HNSW recall + dynamic batching economics")
    print("=" * 78)
    rng = np.random.default_rng(seed)
    n, dim, k = 3000, 48, 10
    data = rng.standard_normal((n, dim)).astype(np.float32)

    index = HNSWIndex(dim, M=12, ef_construction=100, seed=seed)
    for i in range(n):
        index.add(i, data[i])

    queries = rng.standard_normal((50, dim)).astype(np.float32)
    hits = 0
    for q in queries:
        truth = set(np.argsort(((data - q) ** 2).sum(axis=1))[:k].tolist())
        got = {i for i, _ in index.search(q, k=k, ef=64)}
        hits += len(truth & got)
    print(f"\n  HNSW: {n} vectors, dim {dim}, M=12, efC=100, ef=64"
          f" -> recall@{k} = {hits / (len(queries) * k):.3f}")

    model = GpuBatchModel(alpha=0.012, beta=0.002, max_batch=32)
    print("\n  batching economics (alpha=12ms fixed, beta=2ms/item):")
    print("    batch   latency   throughput   cost vs b=32")
    base = 1.0 / model.throughput(model.max_batch)
    for b in (1, 4, 8, 16, 32):
        lat, thr = model.batch_latency(b), model.throughput(b)
        print(f"    {b:5d}   {lat * 1000:6.1f}ms   {thr:7.1f}/s   "
              f"{(1.0 / thr) / base:5.1f}x per item")


def run_hardening_demo() -> None:
    print("\n" + "=" * 78)
    print("PART 3 — industrial hardening: spot economics + graceful degradation")
    print("=" * 78)

    # --- spot/on-demand mix + a full-zone preemption drill
    planner = SpotMixPlanner(spot_loss_budget=0.5,
                             on_demand_hourly=4.00, spot_hourly=1.20)
    target, baseline = 12, 8
    mix = planner.plan(target, baseline)
    print(f"\n  spot mix for target={target} (baseline demand needs {baseline}):")
    print(f"    on-demand {mix.on_demand}, spot {mix.spot}"
          f"  -> ${planner.hourly_cost(mix):.2f}/h,"
          f" {planner.savings_vs_all_on_demand(mix) * 100:.0f}% cheaper"
          f" than all-on-demand")
    surviving = mix.on_demand + (1 - planner.spot_loss_budget) * mix.spot
    print(f"    invariant: lose 50% of spot simultaneously ->"
          f" {surviving:.0f} replicas remain >= baseline {baseline}")

    pool = PreemptiblePool(GpuBatchModel(alpha=0.012, beta=0.002, max_batch=32))
    pool.scale_to(mix, now=0.0)
    pool.advance(now=90.0)
    victims = pool.preempt_spot(1.0, now=100.0)   # worse than budgeted
    pool.advance(now=100.1)
    print(f"    drill: zone reclaims ALL {victims} spot workers ->"
          f" {pool.ready_count} on-demand still serving (drain, not kill)")

    # --- adaptive-ef ladder riding a latency spike
    ctl = AdaptiveEfController(ladder=(128, 96, 64, 32),
                               recover_cooldown_s=60.0)
    slo = 0.300
    print("\n  adaptive-ef ladder during a 5-min latency spike (SLO 300 ms):")
    print("    t(s)   p99(ms)   pressure   ef")
    trace = [(0, 150), (60, 270), (65, 290), (70, 290), (120, 200),
             (200, 120), (270, 110), (340, 100), (410, 100)]
    for t, p99_ms in trace:
        ef = ctl.update(p99_ms / 1000.0, slo, now=float(t))
        print(f"    {t:4d}   {p99_ms:6d}   {p99_ms / 300:7.2f}   {ef:4d}")
    print(f"    transitions logged: {ctl.transitions}")


def main() -> None:
    parser = argparse.ArgumentParser(description="PULSAR end-to-end demo")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--skip-serving", action="store_true",
                        help="only run the autoscaling comparison")
    args = parser.parse_args()
    run_autoscaling_comparison(args.seed)
    if not args.skip_serving:
        run_serving_path_demo(args.seed)
    run_hardening_demo()


if __name__ == "__main__":
    main()
