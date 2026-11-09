"""Build the label co-occurrence graph from labels_long.csv (P1's output) plus hazard-category rows.

Input rows (long format): acn, axis, label, prob, predicted. Hazard categories come in the same shape with
axis == "hazard" (see `hazards_from_asrs`). Prob is the classifier probability; rows with prob < 0.05 are
absent from the file, so they count as 0.

Edge X -> Y (directed, both directions are built):
  confidence  mean over SUPPORTING reports of min(prob_X, prob_Y); supporting = both labels predicted == 1
  n_acns      number of supporting reports
  cond_prob   P(Y | X) = sum_r min(p_X, p_Y) / sum_r p_X   (soft counts over all reports with both / with X)
  lift        P(Y | X) / P(Y): how much more often Y appears with X than overall. Edges with lift < min_lift are
              dropped, so an edge means "Y goes with X MORE than chance", not just "Y is common". Without this, very
              common labels (Human Factors, Procedure) link to everything and the graph becomes nearly complete.
  cost        -log(cond_prob), so a path's total cost is -log of the product of its conditional probabilities
  acns        strongest supporting ACNs (capped), for citation by the assistant
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from ..asrs import taxonomy

GRAPH_AXES = ("anomaly", "contributing_factor", "human_factor")  # primary_problem: see docs/decisions.md D-17
HAZARD_AXIS = "hazard"
LABEL_COLUMNS = ["acn", "axis", "label", "prob", "predicted"]


def node_id(axis: str, label: str) -> str:
    return f"{axis}:{label}"


def graph_nodes(hazards: list[str], tax: dict | None = None) -> list[tuple[str, str, str]]:
    """(node id, axis, label) for every node: the taxonomy labels on GRAPH_AXES plus the hazard categories."""
    tax = tax or taxonomy.load_taxonomy()
    out = [(node_id(a, lab), a, lab) for a in GRAPH_AXES for lab in taxonomy.axis_labels(a, tax)]
    out += [(node_id(HAZARD_AXIS, h), HAZARD_AXIS, h) for h in hazards]
    return out


def hazards_from_asrs(asrs_path: str | Path) -> pd.DataFrame:
    """Hazard-category rows (prob 1.0) from the gold `hazard_categories` column of asrs_clean.csv.

    These come from the human anomaly codes, not from the classifier (D-17).
    """
    df = pd.read_csv(asrs_path, usecols=["acn", "hazard_categories"], dtype={"acn": str})
    rows = []
    for acn, cats in zip(df["acn"], df["hazard_categories"]):
        for c in json.loads(cats) if isinstance(cats, str) and cats.strip() else []:
            rows.append((acn, HAZARD_AXIS, c, 1.0, 1))
    return pd.DataFrame(rows, columns=LABEL_COLUMNS)


def _pair_stats(long: pd.DataFrame, max_acns: int, chunk: int = 2000) -> pd.DataFrame:
    """Per ordered pair (node_x, node_y): soft_xy, n_acns, conf_sum, and the strongest supporting ACNs.

    The self-join on acn is done in chunks of reports so memory stays small on the full 51k corpus.
    """
    d = long[["acn", "node", "prob", "predicted"]]
    acns = d["acn"].unique()
    parts, tops = [], []
    for i in range(0, len(acns), chunk):
        c = d[d["acn"].isin(acns[i:i + chunk])]
        pr = c.merge(c, on="acn", suffixes=("_x", "_y"))
        pr = pr[pr["node_x"] != pr["node_y"]]
        pr = pr.assign(minp=np.minimum(pr["prob_x"], pr["prob_y"]),
                       both=(pr["predicted_x"] == 1) & (pr["predicted_y"] == 1))
        g = pr.groupby(["node_x", "node_y"])
        sup = pr[pr["both"]]
        gs = sup.groupby(["node_x", "node_y"])
        parts.append(pd.DataFrame({"soft_xy": g["minp"].sum(), "n_acns": gs["acn"].nunique(),
                                   "conf_sum": gs["minp"].sum()}).fillna(0))
        tops.append(sup.sort_values("minp", ascending=False, kind="stable")
                       .groupby(["node_x", "node_y"]).head(max_acns)[["node_x", "node_y", "acn", "minp"]])
    stats = pd.concat(parts).groupby(level=[0, 1]).sum()
    top = pd.concat(tops, ignore_index=True)
    top = (top.sort_values(["minp", "acn"], ascending=[False, True], kind="stable")
              .groupby(["node_x", "node_y"])["acn"].apply(lambda s: list(s.head(max_acns))))
    stats["acns"] = top
    return stats


def build_graph(long: pd.DataFrame, hazards: list[str], min_support: int = 20, min_cond_prob: float = 0.05,
                max_acns_per_edge: int = 20, tax: dict | None = None, min_lift: float = 0.0) -> nx.DiGraph:
    """Build the directed co-occurrence graph. See the module docstring for the edge definitions."""
    nodes = graph_nodes(hazards, tax)
    known = {n for n, _, _ in nodes}
    long = long.copy()
    long["acn"] = long["acn"].astype(str)
    long["node"] = [node_id(a, l) for a, l in zip(long["axis"], long["label"])]
    long = long[long["node"].isin(known)]

    G = nx.DiGraph()
    for nid, axis, label in nodes:
        G.add_node(nid, axis=axis, label=label)
    if long.empty:
        return G

    soft_x = long.groupby("node")["prob"].sum()
    n_reports = long["acn"].nunique()
    counts = long["node"].value_counts()
    for nid in G.nodes:
        G.nodes[nid]["n_reports"] = int(counts.get(nid, 0))

    stats = _pair_stats(long, max_acns_per_edge)
    for (x, y), r in stats.iterrows():
        n = int(r["n_acns"])
        cond = min(float(r["soft_xy"] / soft_x[x]), 1.0)
        lift = cond / max(float(soft_x[y]) / n_reports, 1e-12)
        if n < min_support or cond < min_cond_prob or lift < min_lift:
            continue
        G.add_edge(x, y, confidence=float(r["conf_sum"] / n), n_acns=n, cond_prob=cond, lift=float(lift),
                   cost=-math.log(cond), acns=r["acns"])
    return G


def resolve_node(G: nx.DiGraph, name: str) -> str:
    """Accept 'axis:label' or a bare label ('Fatigue'); match ignoring case and spacing around / and -."""
    if name in G:
        return name
    want = taxonomy.normalize(name.split(":", 1)[1] if name.split(":", 1)[0] in (*GRAPH_AXES, HAZARD_AXIS) and ":" in name else name)
    hits = [n for n, d in G.nodes(data=True) if taxonomy.normalize(d["label"]) == want
            and (":" not in name or n.split(":", 1)[0] == name.split(":", 1)[0])]
    if len(hits) != 1:
        raise KeyError(f"{name!r} matches {len(hits)} nodes: {hits}")
    return hits[0]


def save_graph(G: nx.DiGraph, path: str | Path) -> None:
    """Plain JSON (nodes and edges with their attributes). Written by hand instead of nx.node_link_data, whose
    keyword arguments differ between networkx versions (the `edges=` argument only exists from 3.4)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    data = {"directed": True, "graph": dict(G.graph),
            "nodes": [{"id": n, **attrs} for n, attrs in G.nodes(data=True)],
            "edges": [{"source": u, "target": v, **attrs} for u, v, attrs in G.edges(data=True)]}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)


def load_graph(path: str | Path) -> nx.DiGraph:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    G = nx.DiGraph(**data.get("graph", {}))
    for n in data["nodes"]:
        n = dict(n)
        G.add_node(n.pop("id"), **n)
    for e in data["edges"]:
        e = dict(e)
        G.add_edge(e.pop("source"), e.pop("target"), **e)
    return G
