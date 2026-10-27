"""Compare BFS / Dijkstra / A* on ~50 query pairs and write a markdown table.

  python scripts/compare_search.py --graph data/processed/graph/ahis_graph.json --out docs/results/phase2_search_comparison.md
--stub uses the SYNTHETIC graph; its output goes to data/processed/graph, never to docs/results.
"""

from __future__ import annotations

import argparse

from ahis.config import ROOT
from ahis.graph import build, compare


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--graph", default="data/processed/graph/ahis_graph.json")
    ap.add_argument("--n-queries", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--stub", action="store_true")
    ap.add_argument("--out", default="docs/results/phase2_search_comparison.md")
    a = ap.parse_args()
    if a.stub:
        a.graph = "data/processed/graph/ahis_graph_STUB.json"
        a.out = "data/processed/graph/search_comparison_STUB.md"
    G = build.load_graph(ROOT / a.graph)
    rows = compare.run_comparison(G, compare.sample_queries(G, a.n_queries, a.seed))
    summ = compare.summarise(rows)
    note = ("# Phase 2: search comparison\n\n" + ("**SYNTHETIC STUB DATA - not a result.**\n\n" if a.stub else "") +
            f"Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} directed edges. {len(rows)} query pairs "
            f"(seed {a.seed}), multi-hop pairs first. Edge cost = -log P(Y|X). Paths show association, not causation.")
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(compare.to_markdown(rows, summ, note), encoding="utf-8")
    print(f"wrote {out}")
    for k, v in summ.items():
        print(f"{k:20s} " + "  ".join(f"{m}={x:.3f}" for m, x in v.items()))


if __name__ == "__main__":
    main()
