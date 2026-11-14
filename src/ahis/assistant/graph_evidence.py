"""Graph evidence: the A* path between two labels, with the reports that support each step.

`link(source, target)` returns an Evidence(kind="graph_path") or None. None means "do not answer": an unknown label, the same
label twice, or no path in the graph. It never returns a guessed path. A path shows ASSOCIATION (labels that co-occur on
reports), never causation, and ASSOCIATION_NOTE is always attached.

Hazard-category nodes are derived from the human codes (gold, D-18); the other nodes come from the classifier. The payload says
which, because an answer that uses a hazard node should say so.
"""

from __future__ import annotations

from pathlib import Path

import networkx as nx

from ..config import resolve
from ..graph import build, search
from ..graph.search import ASSOCIATION_NOTE
from .types import Evidence

DEFAULT_GRAPH = "data/processed/graph/ahis_graph.json"
MAX_ACNS_PER_STEP = 5

_cache: dict[str, tuple[nx.DiGraph, search.Landmarks]] = {}


def load(path: str | Path = DEFAULT_GRAPH) -> tuple[nx.DiGraph, search.Landmarks]:
    """Load the graph once per path and build its landmark table (the A* heuristic)."""
    key = str(resolve(path))
    if key not in _cache:
        if not Path(key).exists():
            raise FileNotFoundError(f"{key} not found; build it with: python scripts/build_graph.py")
        G = build.load_graph(key)
        _cache[key] = (G, search.Landmarks(G, k=4))
    return _cache[key]


def link(source: str, target: str, G: nx.DiGraph | None = None, lm: search.Landmarks | None = None,
         path: str | Path = DEFAULT_GRAPH) -> Evidence | None:
    """A* path from `source` to `target` ('axis:label' or a bare label), or None."""
    if G is None:
        G, lm = load(path)
    elif lm is None:
        lm = search.Landmarks(G, k=min(4, max(1, G.number_of_nodes())))
    try:
        s, t = build.resolve_node(G, source), build.resolve_node(G, target)
    except KeyError:
        return None
    if s == t:
        return None
    res = search.astar_landmarks(G, s, t, lm)
    if not res.found:
        return None
    info = search.explain_path(G, res.path)
    steps = []
    for (u, v), step in zip(zip(res.path, res.path[1:]), info["steps"]):
        steps.append({"source": u, "target": v, "from": step["from"], "to": step["to"], "cond_prob": step["cond_prob"],
                      "n_acns": step["n_acns"], "acns": [str(a) for a in step["acns"]]})
    acns: list[str] = []
    for st in steps:
        for a in st["acns"][:MAX_ACNS_PER_STEP]:
            if a not in acns:
                acns.append(a)
    hazard_nodes = [n for n in res.path if G.nodes[n].get("axis") == build.HAZARD_AXIS]
    payload = {"steps": steps, "path_nodes": list(res.path), "note": ASSOCIATION_NOTE, "cost": res.cost, "hops": res.hops,
               "hazard_nodes_gold": hazard_nodes}
    claim = f"{info['path'][0]} is associated with {info['path'][-1]} (path: {' -> '.join(info['path'])})"
    return Evidence(kind="graph_path", claim=claim, acns=acns, payload=payload, score=1.0)

