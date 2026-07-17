import numpy as np
import pytest

from pulsar.index.backends import LocalHNSWBackend
from pulsar.index.hnsw import HNSWIndex
from pulsar.index.router import QueryRouter


def brute_force_knn(data: np.ndarray, q: np.ndarray, k: int) -> set[int]:
    d = ((data - q) ** 2).sum(axis=1)
    return set(np.argsort(d)[:k].tolist())


class TestHNSW:
    def test_recall_against_brute_force(self):
        """The one number an ANN index lives or dies by."""
        rng = np.random.default_rng(42)
        n, dim, k = 2000, 32, 10
        data = rng.standard_normal((n, dim)).astype(np.float32)
        index = HNSWIndex(dim, M=12, ef_construction=100, seed=42)
        for i in range(n):
            index.add(i, data[i])

        recalls = []
        for q in rng.standard_normal((30, dim)).astype(np.float32):
            truth = brute_force_knn(data, q, k)
            got = {i for i, _ in index.search(q, k=k, ef=64)}
            recalls.append(len(truth & got) / k)
        assert sum(recalls) / len(recalls) >= 0.90

    def test_exact_match_is_found_first(self):
        rng = np.random.default_rng(0)
        data = rng.standard_normal((500, 16)).astype(np.float32)
        index = HNSWIndex(16, seed=0)
        for i in range(500):
            index.add(i, data[i])
        hit_id, dist = index.search(data[123], k=1)[0]
        assert hit_id == 123
        assert dist == pytest.approx(0.0, abs=1e-5)

    def test_higher_ef_never_hurts_recall(self):
        rng = np.random.default_rng(3)
        n, dim, k = 1500, 24, 10
        data = rng.standard_normal((n, dim)).astype(np.float32)
        index = HNSWIndex(dim, M=8, ef_construction=64, seed=3)
        for i in range(n):
            index.add(i, data[i])
        queries = rng.standard_normal((20, dim)).astype(np.float32)

        def mean_recall(ef):
            r = 0.0
            for q in queries:
                truth = brute_force_knn(data, q, k)
                got = {i for i, _ in index.search(q, k=k, ef=ef)}
                r += len(truth & got) / k
            return r / len(queries)

        assert mean_recall(128) >= mean_recall(16) - 1e-9

    def test_results_sorted_by_distance(self):
        rng = np.random.default_rng(5)
        index = HNSWIndex(8, seed=5)
        for i in range(300):
            index.add(i, rng.standard_normal(8).astype(np.float32))
        res = index.search(rng.standard_normal(8).astype(np.float32), k=10)
        dists = [d for _, d in res]
        assert dists == sorted(dists)

    def test_duplicate_id_rejected(self):
        index = HNSWIndex(4)
        index.add("a", np.zeros(4))
        with pytest.raises(KeyError):
            index.add("a", np.ones(4))

    def test_dimension_checked(self):
        index = HNSWIndex(4)
        with pytest.raises(ValueError):
            index.add("x", np.zeros(5))

    def test_empty_index_returns_empty(self):
        assert HNSWIndex(4).search(np.zeros(4), k=5) == []

    def test_capacity_growth(self):
        # Cross the initial_capacity boundary and stay correct.
        rng = np.random.default_rng(9)
        index = HNSWIndex(8, seed=9, initial_capacity=16)
        data = rng.standard_normal((100, 8)).astype(np.float32)
        for i in range(100):
            index.add(i, data[i])
        assert len(index) == 100
        hit_id, _ = index.search(data[77], k=1)[0]
        assert hit_id == 77


class TestBackend:
    def test_local_backend_roundtrip(self):
        rng = np.random.default_rng(1)
        data = rng.standard_normal((200, 16)).astype(np.float32)
        backend = LocalHNSWBackend(dim=16, seed=1)
        backend.upsert(list(range(200)), data)
        assert backend.count() == 200
        results = backend.query(data[50], top_k=5)
        assert results[0][0] == 50


class TestRouter:
    def test_balances_better_than_static_choice(self):
        router = QueryRouter(seed=0)
        for _ in range(8):
            router.add_replica()
        # 400 concurrent queries, none finishing: worst replica under
        # power-of-two should stay close to the mean (50).
        for _ in range(400):
            router.route()
        loads = [r.inflight for r in router._replicas.values()]
        assert sum(loads) == 400
        assert max(loads) - min(loads) <= 12  # p2c keeps the spread tight

    def test_finish_accounting(self):
        router = QueryRouter(seed=0)
        router.add_replica()
        r = router.route()
        assert r.inflight == 1
        r.finish()
        assert r.inflight == 0 and r.served == 1

    def test_route_with_no_replicas_raises(self):
        with pytest.raises(RuntimeError):
            QueryRouter().route()
