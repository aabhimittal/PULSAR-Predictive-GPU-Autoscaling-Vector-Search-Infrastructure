"""HNSW (Hierarchical Navigable Small World) from scratch, in numpy.

Why implement it instead of importing hnswlib/faiss: PULSAR's thesis is
that the search plane is *memory-bound*, and you can only reason about
that honestly if the data structure is visible. Every query here is a walk
over an adjacency list — pointer chasing through memory with no reuse —
which is exactly why ANN replicas scale on RAM and memory bandwidth while
embedding workers scale on FLOPs.

Structure (Malkov & Yashunin, 2016):

- Every node lives in layer 0. A node additionally appears in layers
  1..L with P(L >= l) = exp(-l / mL), mL = 1/ln(M): each higher layer has
  ~1/M the nodes of the one below.
- Upper layers form an expressway network: queries greedily descend from
  the top entry point, at each layer moving to the neighbor closest to the
  query, dropping a layer when no neighbor improves. This is what turns a
  linear scan into a logarithmic descent.
- Layer 0 holds the dense local graph where the real beam search (width
  ``ef``) happens; ef trades recall for latency at *query* time, with no
  rebuild — the knob a latency-aware serving system actually wants.

Distances are squared Euclidean: monotone with Euclidean (so rankings are
identical) and it skips len(query) square roots per candidate expansion.
"""

from __future__ import annotations

import heapq
import math
import random

import numpy as np


class HNSWIndex:
    def __init__(
        self,
        dim: int,
        M: int = 16,
        ef_construction: int = 200,
        seed: int = 0,
        initial_capacity: int = 1024,
    ):
        if dim < 1:
            raise ValueError("dim must be >= 1")
        if M < 2:
            raise ValueError("M must be >= 2")
        self.dim = dim
        self.M = M                 # neighbors kept per node, upper layers
        self.M0 = 2 * M            # layer 0 is denser (standard heuristic):
                                   # it is the only layer guaranteed to hold
                                   # every node, so its connectivity decides
                                   # recall; upper layers only route.
        self.ef_construction = ef_construction
        # Level multiplier 1/ln(M) makes the expected layer population a
        # geometric series with ratio 1/M — the balance point where the
        # greedy descent does O(1) work per layer over O(log N) layers.
        self._mL = 1.0 / math.log(M)
        self._rng = random.Random(seed)

        self._vectors = np.zeros((initial_capacity, dim), dtype=np.float32)
        self._ids: list[object] = []           # external ids by internal index
        self._id_to_idx: dict[object, int] = {}
        self._neighbors: list[list[list[int]]] = []  # [node][layer] -> [idx]
        self._entry: int | None = None
        self._max_level = -1

    def __len__(self) -> int:
        return len(self._ids)

    # ------------------------------------------------------------- insert

    def add(self, ext_id: object, vector: np.ndarray) -> None:
        if ext_id in self._id_to_idx:
            raise KeyError(f"duplicate id: {ext_id!r}")
        vec = np.asarray(vector, dtype=np.float32)
        if vec.shape != (self.dim,):
            raise ValueError(f"expected shape ({self.dim},), got {vec.shape}")
        if not np.isfinite(vec).all():
            # A NaN vector is a graph poison, not a data point: NaN
            # distances compare False against everything, so the beam
            # search's heap invariants silently break for every future
            # query that touches this node. Reject at the door.
            raise ValueError("vector contains NaN or inf")

        idx = len(self._ids)
        if idx >= self._vectors.shape[0]:
            # Geometric growth: amortized O(1) appends, same policy as
            # dynamic arrays everywhere.
            grown = np.zeros((self._vectors.shape[0] * 2, self.dim), np.float32)
            grown[:idx] = self._vectors[:idx]
            self._vectors = grown
        self._vectors[idx] = vec
        self._ids.append(ext_id)
        self._id_to_idx[ext_id] = idx

        level = self._random_level()
        self._neighbors.append([[] for _ in range(level + 1)])

        if self._entry is None:
            self._entry = idx
            self._max_level = level
            return

        ep = [self._entry]
        # Phase 1: greedy descent through layers above the new node's level.
        # ef=1 — we only need to *arrive* near the query's neighborhood, so a
        # width-1 beam is the cheapest sufficient search.
        for layer in range(self._max_level, level, -1):
            ep = [self._search_layer(vec, ep, ef=1, layer=layer)[0][1]]

        # Phase 2: at each layer the node occupies, run a real beam search
        # and wire the node in.
        for layer in range(min(level, self._max_level), -1, -1):
            found = self._search_layer(vec, ep, self.ef_construction, layer)
            m_max = self.M0 if layer == 0 else self.M
            selected = [i for _, i in found[: self.M]]
            self._neighbors[idx][layer] = selected
            for nb in selected:
                nb_links = self._neighbors[nb][layer]
                nb_links.append(idx)
                if len(nb_links) > m_max:
                    # Prune the neighbor's list back to its m_max closest.
                    # Without pruning, hub nodes accrue unbounded degree and
                    # both memory and per-hop cost drift upward over time.
                    d = self._dist_many(self._vectors[nb], nb_links)
                    keep = np.argsort(d)[:m_max]
                    self._neighbors[nb][layer] = [nb_links[j] for j in keep]
            # Next layer down starts from everything this beam found:
            # multiple entry points protect against a bad local minimum.
            ep = [i for _, i in found]

        if level > self._max_level:
            self._entry = idx
            self._max_level = level

    # -------------------------------------------------------------- query

    def search(self, query: np.ndarray, k: int = 10, ef: int = 64) -> list[tuple[object, float]]:
        """Return up to k (external_id, distance) pairs, nearest first.

        ``ef`` (>= k) is the beam width at layer 0 — the recall/latency
        knob. The autoscaler can lower ef under load shedding pressure;
        that trade (slightly worse recall, immediately lower latency) is
        only available because it is a query-time parameter.
        """
        if self._entry is None:
            return []
        if k < 1:
            raise ValueError("k must be >= 1")
        ef = max(ef, k)
        q = np.asarray(query, dtype=np.float32)
        if not np.isfinite(q).all():
            raise ValueError("query contains NaN or inf")

        ep = [self._entry]
        for layer in range(self._max_level, 0, -1):
            ep = [self._search_layer(q, ep, ef=1, layer=layer)[0][1]]
        found = self._search_layer(q, ep, ef=ef, layer=0)
        return [(self._ids[i], float(d)) for d, i in found[:k]]

    # ---------------------------------------------------------- internals

    def _random_level(self) -> int:
        # Inverse-CDF sample of the geometric layer distribution:
        # floor(-ln(U) * mL). random() is in [0,1); guard the 0 endpoint
        # which would give infinity.
        u = self._rng.random() or 1e-12
        return int(-math.log(u) * self._mL)

    def _dist_many(self, q: np.ndarray, idxs: list[int]) -> np.ndarray:
        """Squared L2 from q to each of idxs, in one vectorized shot.

        This is the hot loop's only arithmetic. Batching all of a node's
        neighbors into one numpy call replaces len(idxs) interpreter round
        trips with a single BLAS-backed pass — the pure-Python analogue of
        the SIMD distance kernels in faiss/hnswlib.
        """
        diff = self._vectors[idxs] - q
        return np.einsum("ij,ij->i", diff, diff)

    def _search_layer(
        self, q: np.ndarray, entries: list[int], ef: int, layer: int
    ) -> list[tuple[float, int]]:
        """Beam search within one layer. Returns (dist, idx) ascending.

        Two heaps, mirror images of each other:
        - ``cand``: min-heap of frontier nodes to expand, closest first.
        - ``best``: max-heap (negated distances) of the ef best results so
          far; its root is the *worst* kept result — the bar a new node
          must clear.

        Termination: when the closest unexpanded candidate is farther than
        the worst kept result, no expansion can improve the result set
        (distances only grow along the frontier in expectation), so stop.
        This early exit is what makes ef the effective work bound.
        """
        entry_d = self._dist_many(q, entries)
        visited = set(entries)
        cand = sorted(zip(entry_d.tolist(), entries))
        best = [(-d, i) for d, i in cand]
        heapq.heapify(best)

        while cand:
            d, node = heapq.heappop(cand)
            if d > -best[0][0]:
                break
            links = self._neighbors[node][layer] if layer < len(self._neighbors[node]) else []
            fresh = [nb for nb in links if nb not in visited]
            if not fresh:
                continue
            visited.update(fresh)
            for dn, nb in zip(self._dist_many(q, fresh).tolist(), fresh):
                if len(best) < ef or dn < -best[0][0]:
                    heapq.heappush(cand, (dn, nb))
                    heapq.heappush(best, (-dn, nb))
                    if len(best) > ef:
                        heapq.heappop(best)
        return sorted((-nd, i) for nd, i in best)
