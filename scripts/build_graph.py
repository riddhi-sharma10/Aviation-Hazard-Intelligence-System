"""Build the knowledge graph from labels_long.csv and optionally run one path query.

  python scripts/build_graph.py --labels data/processed/labels/labels_long.csv --asrs data/interim/asrs_clean.csv
  python scripts/build_graph.py --stub --query Fatigue "Deviation - Altitude"     # SYNTHETIC stub, code check only
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from ahis.config import ROOT, load_config
from ahis.graph import build, search


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", default="data/processed/labels/labels_long.csv")
    ap.add_argument("--asrs", default="data/interim/asrs_clean.csv", help="source of the gold hazard-category rows")
    ap.add_argument("--stub", action="store_true", help="read the SYNTHETIC *_STUB.csv files instead")
    ap.add_argument("--min-support", type=int, default=20)
    ap.add_argument("--min-cond-prob", type=float, default=0.05)
    ap.add_argument("--min-lift", type=float, default=1.5,
                    help="keep an edge only if P(Y|X)/P(Y) is at least this (1.0 = no better than chance)")
    ap.add_argument("--out", default=None, help="graph JSON (default data/processed/graph/ahis_graph[_STUB].json)")
    ap.add_argument("--query", nargs=2, metavar=("FROM", "TO"))
    a = ap.parse_args()

    lab_dir = ROOT / "data/processed/labels"
    if a.stub:
        long = pd.read_csv(lab_dir / "labels_long_STUB.csv", dtype={"acn": str})
        haz = pd.read_csv(lab_dir / "hazards_STUB.csv", dtype={"acn": str})
        a.min_support = min(a.min_support, 5)
    else:
        long = pd.read_csv(ROOT / a.labels, dtype={"acn": str})
        haz = build.hazards_from_asrs(ROOT / a.asrs)
    cats = load_config()["forecasting"]["categories"]
    haz = haz[haz["label"].isin(cats)]
    both = pd.concat([long[build.LABEL_COLUMNS], haz[build.LABEL_COLUMNS]], ignore_index=True)

    G = build.build_graph(both, cats, min_support=a.min_support, min_cond_prob=a.min_cond_prob,
                         min_lift=a.min_lift)
    out = Path(a.out) if a.out else ROOT / "data/processed/graph" / ("ahis_graph_STUB.json" if a.stub else "ahis_graph.json")
    build.save_graph(G, out)
    print(f"{'SYNTHETIC STUB - ' if a.stub else ''}graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} directed edges "
          f"(min_support={a.min_support}, min_cond_prob={a.min_cond_prob}, min_lift={a.min_lift}) -> {out}")

    if a.query:
        s, t = (build.resolve_node(G, q) for q in a.query)
        lm = search.Landmarks(G)
        for r in (search.bfs(G, s, t), search.dijkstra(G, s, t), search.astar_min_in(G, s, t),
                  search.astar_landmarks(G, s, t, lm)):
            print(f"{r.algorithm:20s} found={r.found} cost={r.cost:.3f} hops={r.hops} expanded={r.expanded} "
                  f"path={' -> '.join(G.nodes[n]['label'] for n in r.path)}")
        d = search.dijkstra(G, s, t)
        if d.found:
            print(json.dumps(search.explain_path(G, d.path), indent=2))


if __name__ == "__main__":
    main()
