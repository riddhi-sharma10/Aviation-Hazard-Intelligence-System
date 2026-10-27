"""Run BFS / Dijkstra / A* on many query pairs and tabulate cost, hops, nodes expanded and runtime."""

from __future__ import annotations

import random
import statistics

import networkx as nx

from . import search

ALGOS = ["bfs", "dijkstra", "astar_min_in_edge", "astar_landmarks"]


def sample_queries(G: nx.DiGraph, n: int = 50, seed: int = 42) -> list[tuple[str, str]]:
    """n distinct (source, target) pairs, source != target, where target is reachable from source.

    Multi-hop pairs are drawn first: a one-hop query tells us nothing about the search algorithms.
    Direct-edge pairs only fill the remainder.
    """
    rng = random.Random(seed)
    multi, direct = [], []
    for s in sorted(G.nodes):
        for t, d in nx.single_source_shortest_path_length(G, s).items():
            if d >= 2:
                multi.append((s, t))
            elif d == 1:
                direct.append((s, t))
    rng.shuffle(multi)
    rng.shuffle(direct)
    return (multi + direct)[:n]


def run_comparison(G: nx.DiGraph, queries: list[tuple[str, str]], n_landmarks: int = 4, repeats: int = 20) -> list[dict]:
    lm = search.Landmarks(G, k=n_landmarks)
    rows = []
    for s, t in queries:
        runs = {
            "bfs": lambda: search.bfs(G, s, t),
            "dijkstra": lambda: search.dijkstra(G, s, t),
            "astar_min_in_edge": lambda: search.astar_min_in(G, s, t),
            "astar_landmarks": lambda: search.astar_landmarks(G, s, t, lm),
        }
        row = {"source": G.nodes[s]["label"], "target": G.nodes[t]["label"]}
        for name, fn in runs.items():
            res = fn()
            times = [fn().runtime_s for _ in range(repeats)]
            row[name] = {"cost": res.cost, "hops": res.hops, "expanded": res.expanded,
                         "runtime_us": statistics.median(times) * 1e6, "path": res.path}
        rows.append(row)
    return rows


def summarise(rows: list[dict]) -> dict:
    out = {}
    for a in ALGOS:
        out[a] = {"mean_cost": statistics.mean(r[a]["cost"] for r in rows),
                  "mean_hops": statistics.mean(r[a]["hops"] for r in rows),
                  "mean_expanded": statistics.mean(r[a]["expanded"] for r in rows),
                  "mean_runtime_us": statistics.mean(r[a]["runtime_us"] for r in rows),
                  "cost_worse_than_dijkstra": sum(r[a]["cost"] > r["dijkstra"]["cost"] + 1e-9 for r in rows)}
    return out


def to_markdown(rows: list[dict], summary: dict, note: str) -> str:
    L = [note, "", "## Summary (mean over queries)", "",
         "| algorithm | mean path cost | mean hops | mean nodes expanded | mean runtime (us) | queries with cost > Dijkstra |",
         "|---|---|---|---|---|---|"]
    for a in ALGOS:
        s = summary[a]
        L.append(f"| {a} | {s['mean_cost']:.3f} | {s['mean_hops']:.2f} | {s['mean_expanded']:.1f} | "
                 f"{s['mean_runtime_us']:.1f} | {s['cost_worse_than_dijkstra']} |")
    L += ["", "## Per query (cost / hops / nodes expanded)", "",
          "| source -> target | " + " | ".join(ALGOS) + " |", "|---|" + "---|" * len(ALGOS)]
    for r in rows:
        cells = [f"{r[a]['cost']:.3f} / {r[a]['hops']} / {r[a]['expanded']}" for a in ALGOS]
        L.append(f"| {r['source']} -> {r['target']} | " + " | ".join(cells) + " |")
    return "\n".join(L) + "\n"
