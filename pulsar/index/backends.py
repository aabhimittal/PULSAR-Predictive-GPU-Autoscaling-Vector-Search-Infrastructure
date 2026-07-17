"""Pluggable vector store backends behind one interface.

The autoscaler is backend-agnostic on purpose. Against the local HNSW
backend, PULSAR scales *replicas it owns* (the search plane). Against a
managed service (Pinecone serverless, Milvus/Zilliz), the search plane's
capacity is the vendor's problem — but the *embedding plane is still
yours*: every upsert and every query still needs an embedding, so the GPU
pool and its predictive scaling remain fully load-bearing. That asymmetry
("you can outsource the ANN memory plane but not the GPU compute plane")
is a core observation of this project.

The managed adapters are thin and lazy-imported: PULSAR works with zero
network dependencies unless you explicitly construct one.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np

from pulsar.index.hnsw import HNSWIndex


class VectorBackend(ABC):
    """Minimal contract the serving path needs: upsert, query, count."""

    @abstractmethod
    def upsert(self, ids: Sequence[object], vectors: np.ndarray) -> None: ...

    @abstractmethod
    def query(self, vector: np.ndarray, top_k: int = 10) -> list[tuple[object, float]]:
        """Nearest neighbors as (id, distance), nearest first."""

    @abstractmethod
    def count(self) -> int: ...


class LocalHNSWBackend(VectorBackend):
    """In-process HNSW — the backend the simulator and tests exercise."""

    def __init__(self, dim: int, M: int = 16, ef_construction: int = 200,
                 ef_search: int = 64, seed: int = 0):
        self._index = HNSWIndex(dim, M=M, ef_construction=ef_construction, seed=seed)
        self.ef_search = ef_search

    def upsert(self, ids: Sequence[object], vectors: np.ndarray) -> None:
        vectors = np.asarray(vectors, dtype=np.float32)
        if len(ids) != vectors.shape[0]:
            raise ValueError("ids and vectors length mismatch")
        for ext_id, vec in zip(ids, vectors):
            self._index.add(ext_id, vec)

    def query(self, vector: np.ndarray, top_k: int = 10) -> list[tuple[object, float]]:
        return self._index.search(vector, k=top_k, ef=self.ef_search)

    def count(self) -> int:
        return len(self._index)


class PineconeBackend(VectorBackend):
    """Adapter for Pinecone (v3+ SDK). Requires `pip install pinecone`.

    Pinecone serverless removes the search plane from your capacity math
    entirely (per-query pricing, vendor-side scaling); pod-based indexes
    put it back (you choose pod type/count). Either way, embedding QPS —
    the GPU plane — is unchanged, which is why the PULSAR controller takes
    a plane *list*: with this backend you typically run it with only the
    embed-gpu plane.
    """

    def __init__(self, index_name: str, api_key: str | None = None,
                 namespace: str = "__default__"):
        try:
            from pinecone import Pinecone  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - optional dep
            raise RuntimeError(
                "PineconeBackend requires the pinecone package: pip install pinecone"
            ) from exc
        pc = Pinecone(api_key=api_key) if api_key else Pinecone()
        self._index = pc.Index(index_name)
        self._namespace = namespace

    def upsert(self, ids: Sequence[object], vectors: np.ndarray) -> None:  # pragma: no cover
        payload = [
            {"id": str(i), "values": np.asarray(v, dtype=np.float32).tolist()}
            for i, v in zip(ids, vectors)
        ]
        # Pinecone caps upsert batches (2 MB / 1000 vectors); chunk to stay
        # well inside both limits regardless of dimension.
        for start in range(0, len(payload), 200):
            self._index.upsert(vectors=payload[start:start + 200],
                               namespace=self._namespace)

    def query(self, vector: np.ndarray, top_k: int = 10) -> list[tuple[object, float]]:  # pragma: no cover
        res = self._index.query(
            vector=np.asarray(vector, dtype=np.float32).tolist(),
            top_k=top_k,
            namespace=self._namespace,
            include_values=False,
        )
        # Pinecone returns similarity *scores* (higher = closer); negate so
        # the interface contract (distance, lower = closer) holds across
        # backends and callers never branch on vendor.
        return [(m["id"], -float(m["score"])) for m in res["matches"]]

    def count(self) -> int:  # pragma: no cover
        stats = self._index.describe_index_stats()
        ns = stats.get("namespaces", {}).get(self._namespace, {})
        return int(ns.get("vector_count", 0))


class MilvusBackend(VectorBackend):
    """Adapter for Milvus via MilvusClient. Requires `pip install pymilvus`.

    Unlike Pinecone serverless, self-hosted Milvus keeps the search plane
    in *your* capacity domain: queryNodes are memory-bound replicas you
    size and pay for — exactly what PULSAR's search-ann plane models. The
    natural deployment is: PULSAR's Erlang-C target drives the queryNode
    replica count (e.g. via the Milvus Operator), while the GPU plane
    feeds embeddings in.
    """

    def __init__(self, collection: str, uri: str = "http://localhost:19530",
                 vector_field: str = "vector", token: str = ""):
        try:
            from pymilvus import MilvusClient  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - optional dep
            raise RuntimeError(
                "MilvusBackend requires pymilvus: pip install pymilvus"
            ) from exc
        self._client = MilvusClient(uri=uri, token=token)
        self._collection = collection
        self._vector_field = vector_field

    def upsert(self, ids: Sequence[object], vectors: np.ndarray) -> None:  # pragma: no cover
        rows = [
            {"id": i, self._vector_field: np.asarray(v, np.float32).tolist()}
            for i, v in zip(ids, vectors)
        ]
        self._client.upsert(collection_name=self._collection, data=rows)

    def query(self, vector: np.ndarray, top_k: int = 10) -> list[tuple[object, float]]:  # pragma: no cover
        res = self._client.search(
            collection_name=self._collection,
            data=[np.asarray(vector, np.float32).tolist()],
            limit=top_k,
            anns_field=self._vector_field,
        )
        return [(hit["id"], float(hit["distance"])) for hit in res[0]]

    def count(self) -> int:  # pragma: no cover
        stats = self._client.get_collection_stats(self._collection)
        return int(stats["row_count"])
