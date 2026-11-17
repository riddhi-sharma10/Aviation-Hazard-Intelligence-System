"""The factor graph for the interface: paths, neighbours and a side-by-side run of the three search algorithms.

Nodes are the 49 labels (contributing factors, human factors, hazard categories); an edge X to Y means Y co-occurs with X often
enough (at least 20 reports, P(Y|X) at least 0.05, lift at least 1.5, D-28). A path is an association between labels, never proof
of causation, and every response says so. Search is the project's own hand-written BFS, Dijkstra and A* (graph/search.py).
"""

from __future__ import annotations

from pathlib import Path

import networkx as nx

from ..graph import build, search
from . import ASSOCIATION

AXIS_NAMES = {"contributing_factor": "Contributing factor", "human_factor": "Human factor", "anomaly": "Anomaly", "hazard": "Hazard category"}
MAX_ACNS = 8


class GraphService:
    def __init__(self, G: nx.DiGraph):
        self.G = G
        self.lm = search.Landmarks(G, k=min(4, max(1, G.number_of_nodes())))

    @classmethod
    def load(cls, path: str | Path) -> "GraphService":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; build it with: python scripts/build_graph.py")
        return cls(build.load_graph(path))

    # ---- nodes ----------------------------------------------------------------------------------------------------
    def node(self, nid: str) -> dict:
        n = self.G.nodes[nid]
        return {"id": nid, "label": n["label"], "axis": n.get("axis", ""), "axis_name": AXIS_NAMES.get(n.get("axis", ""), n.get("axis", "")),
                "out_degree": self.G.out_degree(nid), "in_degree": self.G.in_degree(nid)}

    def nodes(self) -> list[dict]:
        return sorted((self.node(n) for n in self.G.nodes), key=lambda d: (d["axis"], d["label"]))

    def resolve(self, name: str) -> str:
        return build.resolve_node(self.G, name)

    # ---- edges ----------------------------------------------------------------------------------------------------
    def edge(self, u: str, v: str) -> dict:
        e = self.G[u][v]
        return {"source": u, "target": v, "from": self.G.nodes[u]["label"], "to": self.G.nodes[v]["label"], "cond_prob": float(e["cond_prob"]),
                "confidence": float(e["confidence"]), "cost": float(e["cost"]), "n_acns": int(e["n_acns"]),
                "acns": [str(a) for a in list(e["acns"])[:MAX_ACNS]], "lift": float(e["lift"]) if "lift" in e else None}

    def neighbours(self, nid: str, direction: str = "out", limit: int = 12) -> dict:
        """The strongest edges leaving (or entering) a node, by P(target | source)."""
        nid = self.resolve(nid)
        if direction == "in":
            es = [self.edge(u, nid) for u in self.G.predecessors(nid)]
        else:
            es = [self.edge(nid, v) for v in self.G.successors(nid)]
        es.sort(key=lambda e: -e["cond_prob"])
        return {"node": self.node(nid), "direction": direction, "total": len(es), "edges": es[:limit], "note": ASSOCIATION}

    # ---- search ---------------------------------------------------------------------------------------------------
    def path(self, source: str, target: str) -> dict | None:
        """The A* path between two labels with the supporting reports of each step, or None when there is none."""
        s, t = self.resolve(source), self.resolve(target)
        if s == t:
            return None
        res = search.astar_landmarks(self.G, s, t, self.lm)
        if not res.found:
            return None
        return {"found": True, "nodes": [self.node(n) for n in res.path], "edges": [self.edge(u, v) for u, v in zip(res.path, res.path[1:])],
                "cost": float(res.cost), "hops": res.hops, "note": ASSOCIATION}

    def compare(self, source: str, target: str, repeats: int = 5) -> dict:
        """The same query under BFS, Dijkstra and A* (two heuristics): path, cost and nodes expanded. Shows why A* is used; the answer is the same."""
        s, t = self.resolve(source), self.resolve(target)
        runs = {"BFS": lambda: search.bfs(self.G, s, t), "Dijkstra": lambda: search.dijkstra(self.G, s, t),
                "A* (minimum in-edge)": lambda: search.astar_min_in(self.G, s, t), "A* (landmarks)": lambda: search.astar_landmarks(self.G, s, t, self.lm)}
        out = []
        for name, fn in runs.items():
            res = fn()
            best = min((fn().runtime_s for _ in range(max(1, repeats))), default=res.runtime_s)
            out.append({"algorithm": name, "found": res.found, "path": [self.G.nodes[n]["label"] for n in res.path], "cost": None if not res.found else float(res.cost),
                        "hops": res.hops, "expanded": res.expanded, "milliseconds": round(best * 1000, 3)})
        costs = {round(r["cost"], 9) for r in out if r["found"] and r["algorithm"] != "BFS"}
        return {"source": self.node(s), "target": self.node(t), "runs": out, "same_cost_for_cost_based_searches": len(costs) <= 1,
                "note": "BFS minimises the number of hops, not the cost, so it can return a weaker path. " + ASSOCIATION}

    def subgraph(self, centre: str, hops: int = 1, limit: int = 14) -> dict:
        """A small node-link picture around one label: its strongest edges out and in, for the explorer."""
        c = self.resolve(centre)
        out = self.neighbours(c, "out", limit)["edges"]
        inn = self.neighbours(c, "in", limit)["edges"]
        ids = {c} | {e["target"] for e in out} | {e["source"] for e in inn}
        return {"centre": self.node(c), "nodes": [self.node(n) for n in sorted(ids)], "edges": out + inn, "note": ASSOCIATION}

    def related_to_labels(self, labels: list[tuple[str, str]], per_label: int = 3) -> list[dict]:
        """For the labels a report carries ((axis, label) pairs): the factors that most often appear with each, with report counts. Association only."""
        out = []
        for axis, label in labels:
            try:
                nid = self.resolve(f"{axis}:{label}")
            except KeyError:
                continue
            edges = self.neighbours(nid, "out", per_label)["edges"]
            if edges:
                out.append({"from": self.node(nid), "edges": edges})
        return out
