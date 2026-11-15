"""Data for the Knowledge Graph page: a fixed layout, the strongest edges, and the four searches side by side.

A path is an association between labels that co-occur on reports. It is never a causal claim (CLAUDE.md).
"""

from __future__ import annotations

import math
from collections import defaultdict

import networkx as nx
import pandas as pd

from ..graph import search
from ..graph.search import ASSOCIATION_NOTE

AXIS_ORDER = ("anomaly", "contributing_factor", "human_factor", "hazard", "primary_problem")
AXIS_NAMES = {"anomaly": "Anomaly", "contributing_factor": "Contributing factor", "human_factor": "Human factor",
              "hazard": "Hazard category (analysts' codes)", "primary_problem": "Primary problem"}
ALGORITHMS = {"bfs": "BFS (fewest hops)", "dijkstra": "Dijkstra (cheapest path)", "astar_min_in_edge": "A* (min-in-edge heuristic)",
              "astar_landmarks": "A* (landmark heuristic)"}


def circular_layout(G: nx.DiGraph) -> dict[str, tuple[float, float]]:
    """Nodes on one circle, grouped by axis (in AXIS_ORDER) and alphabetical inside a group. Deterministic, no randomness."""
    groups: dict[str, list[str]] = defaultdict(list)
    for n, d in G.nodes(data=True):
        groups[d.get("axis", "other")].append(n)
    order = [a for a in AXIS_ORDER if a in groups] + sorted(a for a in groups if a not in AXIS_ORDER)
    nodes = [n for a in order for n in sorted(groups[a], key=lambda x: G.nodes[x]["label"].lower())]
    k = max(len(nodes), 1)
    return {n: (math.cos(2 * math.pi * i / k + math.pi / 2), math.sin(2 * math.pi * i / k + math.pi / 2)) for i, n in enumerate(nodes)}


def node_table(G: nx.DiGraph) -> pd.DataFrame:
    rows = [{"node": n, "axis": d.get("axis"), "label": d.get("label"), "n_reports": d.get("n_reports"),
             "out_degree": G.out_degree(n), "in_degree": G.in_degree(n)} for n, d in G.nodes(data=True)]
    return pd.DataFrame(rows).sort_values(["axis", "label"]).reset_index(drop=True)


def edge_table(G: nx.DiGraph) -> pd.DataFrame:
    rows = [{"source": u, "target": v, "from": G.nodes[u]["label"], "to": G.nodes[v]["label"], "cond_prob": e["cond_prob"],
             "lift": e["lift"], "n_acns": e["n_acns"], "confidence": e["confidence"], "cost": e["cost"]} for u, v, e in G.edges(data=True)]
    return pd.DataFrame(rows)


def top_edges(G: nx.DiGraph, k: int = 80, by: str = "lift", axes: tuple[str, ...] | None = None, node: str | None = None) -> pd.DataFrame:
    """The k strongest edges by `by` ('lift', 'cond_prob' or 'n_acns'), optionally only between the given axes or touching one node.

    This is a display filter for a dense graph (D-28), not a ranking of hazards."""
    if by not in ("lift", "cond_prob", "n_acns"):
        raise ValueError("by must be 'lift', 'cond_prob' or 'n_acns'")
    e = edge_table(G)
    if axes:
        ax = {n: G.nodes[n].get("axis") for n in G.nodes}
        e = e[e["source"].map(ax).isin(axes) & e["target"].map(ax).isin(axes)]
    if node:
        e = e[(e["source"] == node) | (e["target"] == node)]
    return e.sort_values(by, ascending=False).head(k).reset_index(drop=True)


def node_label(G: nx.DiGraph, node: str) -> str:
    return G.nodes[node]["label"]


def node_options(G: nx.DiGraph) -> dict[str, str]:
    """Display text -> node id, for a select box: 'Label  [axis]'."""
    out = {}
    for n, d in sorted(G.nodes(data=True), key=lambda x: (AXIS_ORDER.index(x[1]["axis"]) if x[1].get("axis") in AXIS_ORDER else 99,
                                                          x[1]["label"].lower())):
        out[f"{d['label']}  [{AXIS_NAMES.get(d.get('axis'), d.get('axis'))}]"] = n
    return out


def run_searches(G: nx.DiGraph, lm: search.Landmarks, source: str, target: str) -> pd.DataFrame:
    """BFS, Dijkstra and both A* variants on one pair: whether a path was found, its cost, hops, nodes expanded and runtime."""
    results = [search.bfs(G, source, target), search.dijkstra(G, source, target),
               search.astar_min_in(G, source, target), search.astar_landmarks(G, source, target, lm)]
    rows = []
    for r in results:
        rows.append({"algorithm": ALGORITHMS.get(r.algorithm, r.algorithm), "key": r.algorithm, "found": r.found,
                     "cost": r.cost if r.found else None, "hops": r.hops if r.found else None, "nodes expanded": r.expanded,
                     "runtime (us)": round(r.runtime_s * 1e6, 1), "path": " -> ".join(G.nodes[n]["label"] for n in r.path) if r.found else ""})
    return pd.DataFrame(rows)


def path_steps(G: nx.DiGraph, path: list[str]) -> pd.DataFrame:
    """Per step: the two labels, P(target | source), the number of supporting reports and the first supporting ACNs."""
    info = search.explain_path(G, path)
    rows = [{"step": i + 1, "from": s["from"], "to": s["to"], "P(to | from)": s["cond_prob"], "supporting reports": s["n_acns"],
             "example ACNs": ", ".join(str(a) for a in s["acns"][:5]), "acns": [str(a) for a in s["acns"]]}
            for i, s in enumerate(info["steps"])]
    return pd.DataFrame(rows)


def graph_summary(G: nx.DiGraph) -> dict:
    possible = G.number_of_nodes() * (G.number_of_nodes() - 1)
    return {"nodes": G.number_of_nodes(), "edges": G.number_of_edges(), "density": G.number_of_edges() / possible if possible else 0.0,
            "isolated": sum(1 for n in G if G.degree(n) == 0)}


NOTE = ASSOCIATION_NOTE
