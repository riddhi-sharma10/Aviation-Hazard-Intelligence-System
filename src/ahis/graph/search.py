"""BFS, Dijkstra and A* written by hand on the co-occurrence graph (edge attribute `cost` >= 0).

A returned path shows ASSOCIATION between labels that co-occur on reports. It is not evidence of causation.

Heuristics (both are admissible AND consistent, so A* never needs to reopen a node and returns the same
cost as Dijkstra):
  * min_in_edge - any path from n != target must end with an edge INTO the target, so its cost is at least
    the cheapest edge into the target. h(target) = 0.
  * landmarks (ALT) - for a landmark L the triangle inequality gives d(n,t) >= d(L,t) - d(L,n) and
    d(n,t) >= d(n,L) - d(t,L). Both bounds are exact shortest-path distances precomputed once, so their
    maximum never overestimates.
"""

from __future__ import annotations

import heapq
import itertools
import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

import networkx as nx

INF = math.inf


@dataclass
class SearchResult:
    algorithm: str
    found: bool
    path: list[str] = field(default_factory=list)
    cost: float = INF          # sum of edge costs along `path`
    hops: int = 0
    expanded: int = 0          # nodes popped and expanded
    runtime_s: float = 0.0


def path_cost(G: nx.DiGraph, path: list[str]) -> float:
    return sum(G[u][v]["cost"] for u, v in zip(path, path[1:]))


def _rebuild(parent: dict, target: str) -> list[str]:
    path = [target]
    while parent[path[-1]] is not None:
        path.append(parent[path[-1]])
    return path[::-1]


def bfs(G: nx.DiGraph, source: str, target: str) -> SearchResult:
    """Fewest hops. Ignores edge costs while searching; the cost of the path found is reported afterwards."""
    t0 = time.perf_counter()
    parent = {source: None}
    queue = deque([source])
    expanded = 0
    while queue:
        u = queue.popleft()
        expanded += 1
        if u == target:
            path = _rebuild(parent, target)
            return SearchResult("bfs", True, path, path_cost(G, path), len(path) - 1, expanded,
                                time.perf_counter() - t0)
        for v in G.adj[u]:
            if v not in parent:
                parent[v] = u
                queue.append(v)
    return SearchResult("bfs", False, expanded=expanded, runtime_s=time.perf_counter() - t0)


def astar(G: nx.DiGraph, source: str, target: str, h: Callable[[str], float] | None = None,
          name: str | None = None) -> SearchResult:
    """A* with heuristic h(node) -> lower bound on the cost from node to target. h=None gives Dijkstra."""
    t0 = time.perf_counter()
    name = name or ("dijkstra" if h is None else "astar")
    h = h or (lambda n: 0.0)
    g = {source: 0.0}
    parent = {source: None}
    tie = itertools.count()
    heap = [(h(source), next(tie), source)]
    done: set[str] = set()
    expanded = 0
    while heap:
        _, _, u = heapq.heappop(heap)
        if u in done:
            continue
        done.add(u)
        expanded += 1
        if u == target:
            path = _rebuild(parent, target)
            return SearchResult(name, True, path, g[u], len(path) - 1, expanded, time.perf_counter() - t0)
        for v, e in G.adj[u].items():
            nd = g[u] + e["cost"]
            if nd < g.get(v, INF):
                g[v] = nd
                parent[v] = u
                done.discard(v)  # only matters for an inconsistent heuristic; ours are consistent
                hv = h(v)
                if hv < INF:
                    heapq.heappush(heap, (nd + hv, next(tie), v))
    return SearchResult(name, False, expanded=expanded, runtime_s=time.perf_counter() - t0)


def dijkstra(G: nx.DiGraph, source: str, target: str) -> SearchResult:
    return astar(G, source, target, None, name="dijkstra")


def single_source_costs(G: nx.DiGraph, source: str) -> dict[str, float]:
    """Dijkstra to every node (used to precompute landmark distances)."""
    dist = {source: 0.0}
    heap = [(0.0, source)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist.get(u, INF):
            continue
        for v, e in G.adj[u].items():
            nd = d + e["cost"]
            if nd < dist.get(v, INF):
                dist[v] = nd
                heapq.heappush(heap, (nd, v))
    return dist


def min_in_edge_heuristic(G: nx.DiGraph, target: str) -> Callable[[str], float]:
    m = min((e["cost"] for _, _, e in G.in_edges(target, data=True)), default=INF)
    return lambda n: 0.0 if n == target else m


class Landmarks:
    """ALT heuristic: exact distances to/from a few landmark nodes, chosen greedily far apart."""

    def __init__(self, G: nx.DiGraph, k: int = 4):
        self.to_l: list[dict[str, float]] = []    # d(n, L)
        self.from_l: list[dict[str, float]] = []  # d(L, n)
        R = G.reverse(copy=False)
        self.landmarks: list[str] = []
        nodes = list(G.nodes)
        while nodes and len(self.landmarks) < k:
            if not self.landmarks:
                nxt = max(nodes, key=lambda n: (G.degree(n), n))
            else:  # farthest from the landmarks chosen so far (unreachable counts as 0: no information)
                def spread(n):
                    ds = [min(f.get(n, INF), t.get(n, INF)) for f, t in zip(self.from_l, self.to_l)]
                    return min(d if d < INF else 0.0 for d in ds), n
                nxt = max((n for n in nodes if n not in self.landmarks), key=spread, default=None)
                if nxt is None:
                    break
            self.landmarks.append(nxt)
            self._add(G, R, nxt)

    def _add(self, G, R, L):
        self.from_l.append(single_source_costs(G, L))
        self.to_l.append(single_source_costs(R, L))

    def heuristic(self, target: str) -> Callable[[str], float]:
        def diff(a, b):  # a - b as a valid lower-bound term, or None when it carries no information
            if b == INF:
                return None
            return INF if a == INF else a - b

        def h(n):
            best = 0.0
            for fl, tl in zip(self.from_l, self.to_l):
                for term in (diff(fl.get(target, INF), fl.get(n, INF)),
                             diff(tl.get(n, INF), tl.get(target, INF))):
                    if term is not None and term > best:
                        best = term
            return best
        return h


def astar_min_in(G: nx.DiGraph, source: str, target: str) -> SearchResult:
    return astar(G, source, target, min_in_edge_heuristic(G, target), name="astar_min_in_edge")


def astar_landmarks(G: nx.DiGraph, source: str, target: str, lm: Landmarks) -> SearchResult:
    return astar(G, source, target, lm.heuristic(target), name="astar_landmarks")


ASSOCIATION_NOTE = "Association between labels that co-occur on reports; this is not proof of causation."


def explain_path(G: nx.DiGraph, path: list[str]) -> dict:
    """Edge-by-edge evidence for a path, with the supporting ACNs the assistant can cite."""
    steps = []
    for u, v in zip(path, path[1:]):
        e = G[u][v]
        steps.append({"from": G.nodes[u]["label"], "to": G.nodes[v]["label"], "confidence": e["confidence"],
                      "cond_prob": e["cond_prob"], "n_acns": e["n_acns"], "acns": list(e["acns"])})
    return {"path": [G.nodes[n]["label"] for n in path], "steps": steps, "note": ASSOCIATION_NOTE}
