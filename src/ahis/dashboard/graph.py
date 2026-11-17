"""Data for the Knowledge Graph page (spec page 4): a fixed layout, the strongest edges, node details, and the four searches side by side.

A path is an association between labels that co-occur on reports. It is never a causal claim (CLAUDE.md).
"""

from __future__ import annotations

import math
from collections import defaultdict

import networkx as nx
import pandas as pd

from ..graph import search
from ..graph.search import ASSOCIATION_NOTE
from . import mdtables as md

SEARCH_MD = "docs/results/phase2_search_comparison.md"
AXIS_ORDER = ("anomaly", "contributing_factor", "human_factor", "hazard", "primary_problem")
AXIS_NAMES = {"anomaly": "Anomaly", "contributing_factor": "Contributing factor", "human_factor": "Human factor",
              "hazard": "Hazard category (analysts' codes)", "primary_problem": "Primary problem"}
READER_AXES = ("anomaly", "contributing_factor", "human_factor", "primary_problem")   # the axes the classifier labels, so an evidence sentence exists
ALGORITHMS = {"bfs": "BFS (fewest hops)", "dijkstra": "Dijkstra (cheapest path)", "astar_min_in_edge": "A* (min-in-edge heuristic)",
              "astar_landmarks": "A* (landmark heuristic)"}
# The example chain of spec page 4. Both ends are looked up by label, so the example is dropped (not faked) if the graph has no such path.
EXAMPLE_CHAIN = ("Weather", "runway_ground_safety")
NOTE = ASSOCIATION_NOTE


def circular_layout(G: nx.DiGraph) -> dict[str, tuple[float, float]]:
    """Nodes on one circle, grouped by axis and alphabetical inside a group. Deterministic, no randomness."""
    groups: dict[str, list[str]] = defaultdict(list)
    for n, d in G.nodes(data=True):
        groups[d.get("axis", "other")].append(n)
    order = [a for a in AXIS_ORDER if a in groups] + sorted(a for a in groups if a not in AXIS_ORDER)
    nodes = [n for a in order for n in sorted(groups[a], key=lambda x: G.nodes[x]["label"].lower())]
    k = max(len(nodes), 1)
    return {n: (math.cos(2 * math.pi * i / k + math.pi / 2), math.sin(2 * math.pi * i / k + math.pi / 2)) for i, n in enumerate(nodes)}


def node_table(G: nx.DiGraph) -> pd.DataFrame:
    rows = [{"node": n, "axis": d.get("axis"), "label": d.get("label"), "n_reports": d.get("n_reports"), "out_degree": G.out_degree(n),
             "in_degree": G.in_degree(n)} for n, d in G.nodes(data=True)]
    return pd.DataFrame(rows).sort_values(["axis", "label"]).reset_index(drop=True)


def edge_table(G: nx.DiGraph) -> pd.DataFrame:
    rows = [{"source": u, "target": v, "from": G.nodes[u]["label"], "to": G.nodes[v]["label"], "cond_prob": e["cond_prob"], "lift": e["lift"],
             "n_acns": e["n_acns"], "confidence": e["confidence"], "cost": e["cost"]} for u, v, e in G.edges(data=True)]
    return pd.DataFrame(rows, columns=["source", "target", "from", "to", "cond_prob", "lift", "n_acns", "confidence", "cost"])


def top_edges(G: nx.DiGraph, k: int = 80, by: str = "lift", axes: tuple[str, ...] | None = None, node: str | None = None) -> pd.DataFrame:
    """The k strongest edges by `by`, optionally only between the given axes or touching one node. A display filter for a dense graph (D-28),
    not a ranking of hazards."""
    if by not in ("lift", "cond_prob", "n_acns"):
        raise ValueError("by must be 'lift', 'cond_prob' or 'n_acns'")
    e = edge_table(G)
    if axes:
        ax = {n: G.nodes[n].get("axis") for n in G.nodes}
        e = e[e["source"].map(ax).isin(axes) & e["target"].map(ax).isin(axes)]
    if node:
        e = e[(e["source"] == node) | (e["target"] == node)]
    return e.sort_values(by, ascending=False).head(k).reset_index(drop=True)


def node_options(G: nx.DiGraph) -> dict[str, str]:
    """Display text -> node id, for a select box: 'Label  [axis]', grouped by axis."""
    out = {}
    for n, d in sorted(G.nodes(data=True), key=lambda x: (AXIS_ORDER.index(x[1]["axis"]) if x[1].get("axis") in AXIS_ORDER else 99, x[1]["label"].lower())):
        out[f"{d['label']}  [{AXIS_NAMES.get(d.get('axis'), d.get('axis'))}]"] = n
    return out


def find_node(G: nx.DiGraph, label: str) -> str | None:
    """The node id for a label (case-insensitive, spaces and underscores equal), or None."""
    key = " ".join(label.lower().replace("_", " ").split())
    for n, d in G.nodes(data=True):
        if " ".join(str(d["label"]).lower().replace("_", " ").split()) == key:
            return n
    return None


def node_detail(G: nx.DiGraph, node: str, k: int = 5) -> dict:
    """What the page shows for one node: its axis, how many reports carry it, degree, and its strongest neighbours by lift in each direction."""
    d = G.nodes[node]
    out_e = sorted(G.out_edges(node, data=True), key=lambda x: -x[2]["lift"])[:k]
    in_e = sorted(G.in_edges(node, data=True), key=lambda x: -x[2]["lift"])[:k]
    return {"label": d["label"], "axis": d.get("axis"), "n_reports": d.get("n_reports"), "out_degree": G.out_degree(node), "in_degree": G.in_degree(node),
            "strongest_out": [(G.nodes[v]["label"], e["lift"], e["cond_prob"], e["n_acns"]) for _, v, e in out_e],
            "strongest_in": [(G.nodes[u]["label"], e["lift"], e["cond_prob"], e["n_acns"]) for u, _, e in in_e]}


def run_searches(G: nx.DiGraph, lm: search.Landmarks, source: str, target: str) -> pd.DataFrame:
    """BFS, Dijkstra and both A* variants on one pair: found, cost, hops, nodes expanded, runtime and the path."""
    rows = []
    for r in (search.bfs(G, source, target), search.dijkstra(G, source, target), search.astar_min_in(G, source, target),
              search.astar_landmarks(G, source, target, lm)):
        rows.append({"algorithm": ALGORITHMS.get(r.algorithm, r.algorithm), "key": r.algorithm, "found": r.found, "cost": r.cost if r.found else None,
                     "hops": r.hops if r.found else None, "nodes expanded": r.expanded, "runtime (us)": round(r.runtime_s * 1e6, 1),
                     "path": " -> ".join(G.nodes[n]["label"] for n in r.path) if r.found else ""})
    return pd.DataFrame(rows)


def path_steps(G: nx.DiGraph, path: list[str]) -> pd.DataFrame:
    """Per step: the two labels and their node ids, P(target | source), the number of supporting reports and the supporting ACNs."""
    info = search.explain_path(G, path)
    rows = [{"step": i + 1, "from": s["from"], "to": s["to"], "from_node": a, "to_node": b, "P(to | from)": s["cond_prob"],
             "supporting reports": s["n_acns"], "acns": [str(x) for x in s["acns"]]}
            for i, (s, a, b) in enumerate(zip(info["steps"], path, path[1:]))]
    return pd.DataFrame(rows)


def graph_summary(G: nx.DiGraph) -> dict:
    possible = G.number_of_nodes() * (G.number_of_nodes() - 1)
    return {"nodes": G.number_of_nodes(), "edges": G.number_of_edges(), "density": G.number_of_edges() / possible if possible else 0.0,
            "isolated": sum(1 for n in G if G.degree(n) == 0)}


def edge_evidence(finder, narrative: str, G: nx.DiGraph, from_node: str, to_node: str) -> list[dict]:
    """For one supporting report of one edge: the reader's evidence sentence for each end of the edge that is a classifier label
    (hazard-category nodes come from the analysts' codes and have none). Returns [{label, axis, sentence, support}]."""
    out = []
    for node in (from_node, to_node):
        d = G.nodes[node]
        if d.get("axis") not in READER_AXES:
            continue
        e = finder.find(narrative, d["axis"], d["label"])
        if e is not None:
            out.append({"label": d["label"], "axis": d["axis"], "sentence": e.sentence, "support": e.support})
    return out


def search_summary(path: str = SEARCH_MD) -> pd.DataFrame:
    """The 50-query comparison: mean cost, hops, nodes expanded and how often each search costs more than Dijkstra."""
    return md.numeric(md.find_table(path, "Summary", must_have="algorithm"),
                      ["mean path cost", "mean hops", "mean nodes expanded", "mean runtime (us)", "queries with cost > Dijkstra"])
