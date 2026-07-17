"""PULSAR: Predictive GPU-autoscaling vector search infrastructure.

Two planes, two scaling profiles, one predictive control loop:

- The **embedding plane** is GPU-bound. Throughput comes from dynamic
  batching; capacity is added in whole accelerators that take minutes to
  cold-start (image pull, model load, CUDA context init).
- The **search plane** is memory-bound. ANN latency is dominated by random
  memory access over an HNSW graph; replicas warm fast but each must hold
  the (sharded) index in RAM.

PULSAR forecasts the arrival rate over each plane's provisioning lead time
and sizes each plane with the right capacity model (a batching throughput
model for GPUs, Erlang-C for search) *before* the load arrives, instead of
reacting to utilization after queues have already formed.
"""

__version__ = "0.1.0"
