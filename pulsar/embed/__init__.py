"""GPU embedding plane: dynamic batching + elastic worker pool."""

from pulsar.embed.batcher import DynamicBatcher, EmbedRequest
from pulsar.embed.pool import ElasticGpuPool, WorkerState

__all__ = ["DynamicBatcher", "EmbedRequest", "ElasticGpuPool", "WorkerState"]
