"""GPU telemetry sources.

The controller never talks to hardware directly — it consumes ``GpuSample``
records from a ``GpuTelemetrySource``. Two implementations are provided:

- ``NvmlTelemetrySource``: real NVIDIA GPUs via NVML (pynvml). Optional
  dependency; imported lazily so the rest of PULSAR runs anywhere.
- ``SimulatedGpuSource``: a behavioral model of a GPU serving batched
  embedding inference. This is what the simulator and tests use, and it is
  deliberately *not* a random-number generator: utilization is derived from
  the same batching throughput model the controller plans with, so closed-
  loop simulations exercise the real control logic.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class GpuSample:
    """One telemetry observation for one accelerator."""

    timestamp: float          # seconds (epoch or sim-clock)
    gpu_index: int
    utilization: float        # SM busy fraction in [0, 1]
    memory_used_mb: float
    memory_total_mb: float
    power_watts: float
    temperature_c: float

    @property
    def memory_fraction(self) -> float:
        if self.memory_total_mb <= 0:
            return 0.0
        return self.memory_used_mb / self.memory_total_mb


class GpuTelemetrySource(ABC):
    """Anything that can be polled for per-GPU samples."""

    @abstractmethod
    def sample(self) -> list[GpuSample]:
        """Return one sample per visible GPU."""


class NvmlTelemetrySource(GpuTelemetrySource):
    """Real telemetry via NVML. Requires the optional ``pynvml`` package.

    NVML's utilization counter is a busy-fraction over the driver's internal
    sampling period (~1s), which matches the controller's tick, so samples
    are used as-is without extra smoothing here — smoothing policy belongs
    to the consumer (see EWMA in metrics.py), not the source.
    """

    def __init__(self) -> None:
        try:
            import pynvml  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - requires GPU host
            raise RuntimeError(
                "NvmlTelemetrySource requires pynvml. "
                "Install with: pip install nvidia-ml-py"
            ) from exc
        self._nvml = pynvml
        self._nvml.nvmlInit()
        self._handles = [
            self._nvml.nvmlDeviceGetHandleByIndex(i)
            for i in range(self._nvml.nvmlDeviceGetCount())
        ]

    def sample(self) -> list[GpuSample]:  # pragma: no cover - requires GPU host
        now = time.time()
        samples = []
        for i, handle in enumerate(self._handles):
            util = self._nvml.nvmlDeviceGetUtilizationRates(handle)
            mem = self._nvml.nvmlDeviceGetMemoryInfo(handle)
            power = self._nvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
            temp = self._nvml.nvmlDeviceGetTemperature(
                handle, self._nvml.NVML_TEMPERATURE_GPU
            )
            samples.append(
                GpuSample(
                    timestamp=now,
                    gpu_index=i,
                    utilization=util.gpu / 100.0,
                    memory_used_mb=mem.used / 2**20,
                    memory_total_mb=mem.total / 2**20,
                    power_watts=power,
                    temperature_c=float(temp),
                )
            )
        return samples


class SimulatedGpuSource(GpuTelemetrySource):
    """Behavioral GPU model driven by offered load.

    Utilization is computed from the batching service model: a worker
    processing ``lam`` items/s with per-batch time ``alpha + beta*b`` is busy
    for the fraction of wall-clock time its kernels occupy. Power and
    temperature follow utilization with first-order lag (thermal mass), which
    matters if you ever gate scaling on power caps.
    """

    def __init__(
        self,
        n_gpus: int = 1,
        memory_total_mb: float = 24_576.0,   # 24 GB, an L4/A10-class card
        model_memory_mb: float = 6_000.0,    # resident weights + activations
        idle_power_w: float = 60.0,
        max_power_w: float = 300.0,
    ):
        self.n_gpus = n_gpus
        self.memory_total_mb = memory_total_mb
        self.model_memory_mb = model_memory_mb
        self.idle_power_w = idle_power_w
        self.max_power_w = max_power_w
        self._utilization = [0.0] * n_gpus
        self._temperature = [35.0] * n_gpus
        self._clock = 0.0

    def set_load(self, gpu_index: int, busy_fraction: float) -> None:
        """Push the current busy fraction for one GPU (from the pool model)."""
        self._utilization[gpu_index] = min(1.0, max(0.0, busy_fraction))

    def advance(self, dt: float) -> None:
        """Advance the sim clock; temperature relaxes toward its target."""
        self._clock += dt
        for i, util in enumerate(self._utilization):
            # Steady-state temp rises ~linearly with utilization; approach it
            # with a ~60 s time constant so bursts don't instantly spike temp.
            target = 35.0 + 45.0 * util
            self._temperature[i] += (target - self._temperature[i]) * min(
                1.0, dt / 60.0
            )

    def sample(self) -> list[GpuSample]:
        return [
            GpuSample(
                timestamp=self._clock,
                gpu_index=i,
                utilization=self._utilization[i],
                memory_used_mb=self.model_memory_mb
                + 2_000.0 * self._utilization[i],  # activation memory grows with batch
                memory_total_mb=self.memory_total_mb,
                power_watts=self.idle_power_w
                + (self.max_power_w - self.idle_power_w) * self._utilization[i],
                temperature_c=self._temperature[i],
            )
            for i in range(self.n_gpus)
        ]
