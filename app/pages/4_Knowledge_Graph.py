"""AHIS dashboard, page 4: Knowledge Graph. The label graph, a path finder (BFS, Dijkstra, A*) with supporting reports and evidence sentences,
and the A* comparison over 50 queries."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import streamlit as st  # noqa: E402

from ahis.assistant import graph_evidence  # noqa: E402
from ahis.dashboard import charts, graph as gv, theme, ui  # noqa: E402

m = ui.setup("Knowledge Graph", "🕸️", "Labels that co-occur on reports, and the paths between them found with BFS, Dijkstra and A*.")
ui.guard(["data/processed/graph/ahis_graph.json"])
ui.banner(theme.CAVEAT_ASSOCIATION + " The graph is dense: that is a property of 49 labels that co-occur on real reports, not only of the filter (D-28). "
          "The value of the graph is the supporting reports on each edge.")

G, lm = ui.load_graph()
summ = gv.graph_summary(G)
cols = st.columns(4)
with cols[0]:
    ui.card("Labels (nodes)", f"{summ['nodes']}", "classifier labels plus the hazard categories")
with cols[1]:
    ui.card("Edges", f"{summ['edges']}", "each needs 20+ reports, P(Y|X) 0.05+, lift 1.5+")
with cols[2]:
    ui.card("Density", f"{summ['density']:.0%}", "of possible directed edges")
with cols[3]:
    ui.card("Isolated labels", f"{summ['isolated']}", "no qualifying edge")
st.caption("Edge cost = -log P(Y | X). Hazard-category nodes come from the analysts' codes; the other nodes come from the classifier. "
           "Source: data/processed/graph/ahis_graph.json, D-28. The Phase 2 comparison counts 765 edges; the file the assistant uses has 762.")
options = gv.node_options(G)
names = list(options)


def pick(prefix: str, fallback: int) -> int:
    return next((i for i, n in enumerate(names) if n.startswith(prefix)), min(fallback, len(names) - 1))


tab_explore, tab_path, tab_algo = st.tabs(["Explore the graph", "Find a path", "A* against the other searches"])

with tab_explore:
    c1, c2, c3 = st.columns(3)
    k = c1.slider("Edges drawn", 10, 200, 70, step=10)
    by = c2.radio("Strongest by", ["lift", "cond_prob", "n_acns"], horizontal=True, format_func={"lift": "Lift", "cond_prob": "P(Y|X)", "n_acns": "Reports"}.get)
    axes = c3.multiselect("Only these label groups", list(gv.AXIS_ORDER), default=list(gv.AXIS_ORDER), format_func=gv.AXIS_NAMES.get)
    focus_label = st.selectbox("Inspect one label (optional)", ["(none)"] + names, help="Draws only that label's edges and shows its degree and supporting counts.")
    focus = options.get(focus_label)
    edges = gv.top_edges(G, k, by, tuple(axes) if axes else None, focus)
    ui.plot(charts.graph_figure(G, gv.circular_layout(G), edges, None, m, show_labels=st.checkbox("Show labels", True), highlight=focus), key="graph_explore")
    st.caption("Colour = label group. Lines are association strength, not cause. 'Strongest edges' is a display filter for a dense graph, not a ranking of hazards.")
    if focus:
        d = gv.node_detail(G, focus)
        a, b, c = st.columns(3)
        with a:
            ui.card(d["label"], f"{d['n_reports']:,} reports" if d["n_reports"] is not None else "n/a", f"{gv.AXIS_NAMES.get(d['axis'], d['axis'])}")
        with b:
            ui.card("Out-degree", str(d["out_degree"]), "labels that tend to co-occur with it")
        with c:
            ui.card("In-degree", str(d["in_degree"]), "labels it tends to co-occur with")
        import pandas as pd
        left, right = st.columns(2)
        left.markdown("**Strongest edges out** (lift)")
        left.dataframe(pd.DataFrame(d["strongest_out"], columns=["to", "lift", "P(to | this)", "reports"]).round(3), hide_index=True)
        right.markdown("**Strongest edges in** (lift)")
        right.dataframe(pd.DataFrame(d["strongest_in"], columns=["from", "lift", "P(this | from)", "reports"]).round(3), hide_index=True)
    with st.expander("Edges drawn"):
        ui.table(edges[["from", "to", "cond_prob", "lift", "n_acns"]].round(3))
    with st.expander("All labels"):
        ui.table(gv.node_table(G))

with tab_path:
    st.markdown("Pick two labels. The A* search with a landmark heuristic finds the cheapest path, and every edge lists the reports that support it.")
    ex = gv.find_node(G, gv.EXAMPLE_CHAIN[0]), gv.find_node(G, gv.EXAMPLE_CHAIN[1])
    if all(ex) and st.button("Load the example chain: Weather to runway ground safety"):
        st.session_state["gp_from"] = next(n for n, v in options.items() if v == ex[0])
        st.session_state["gp_to"] = next(n for n, v in options.items() if v == ex[1])
    c1, c2 = st.columns(2)
    src_label = c1.selectbox("From", names, index=pick("Fatigue", 0), key="gp_from")
    tgt_label = c2.selectbox("To", names, index=pick("Workload", 1), key="gp_to")
    src, tgt = options[src_label], options[tgt_label]
    if src == tgt:
        st.info("Pick two different labels.")
    else:
        res = gv.run_searches(G, lm, src, tgt)
        ev = graph_evidence.link(src, tgt, G, lm)
        if ev is None:
            st.warning(f"{G.nodes[src]['label']} and {G.nodes[tgt]['label']} do not co-occur on enough reports (at least 20, and more often than chance) to form a path, "
                       "so the assistant would refuse this question (reason: no_path).")
        else:
            path = ev.payload["path_nodes"]
            labels = [G.nodes[n]["label"] for n in path]
            steps = gv.path_steps(G, path)
            st.markdown(f"**{labels[0]} is associated with {labels[-1]}** through {len(steps)} step{'s' if len(steps) > 1 else ''}: " + " → ".join(labels))
            ui.plot(charts.step_chain(labels, steps["P(to | from)"].tolist(), m), key="chain")
            st.markdown("**The four searches on this pair**")
            ui.table(res.drop(columns=["key"]))
            ui.plot(charts.nodes_expanded(res, m), key="expanded_path")
            if ev.payload.get("hazard_nodes_gold"):
                ui.banner("A hazard-category node on this path comes from the analysts' human codes. The other labels are classifier output.", "info")
            st.markdown("**Supporting reports for each edge**")
            have_meta = not ui.missing(["data/processed/assistant/meta.csv"])
            meta = ui.load_meta() if have_meta else None
            want_ev = st.toggle("Also show the reader's evidence sentence for each end of the edge (fits the reader once, about 1 to 3 minutes the first time)", value=False)
            finder, clean = None, None
            if want_ev:
                try:
                    finder, clean = ui.load_evidence_finder(), ui.load_clean().set_index(ui.load_clean()["acn"].astype(str))
                except Exception as e:
                    st.error(f"Could not compute the evidence sentences: {e}")
            for _, row in steps.iterrows():
                with st.expander(f"Step {row['step']}: {row['from']} → {row['to']} · P = {row['P(to | from)']:.2f} · {row['supporting reports']:,} supporting reports"):
                    for acn in row["acns"][:5]:
                        if meta is not None and acn in meta.index:
                            r = meta.loc[acn]
                            st.markdown(f"**ACN {acn}** ({r['month']}, {r['region']}): {r['snippet']}")
                        else:
                            st.markdown(f"**ACN {acn}**")
                        if finder is not None and clean is not None and acn in clean.index:
                            for e in gv.edge_evidence(finder, clean.loc[acn, "narrative"], G, row["from_node"], row["to_node"]):
                                st.markdown(f"&nbsp;&nbsp;&nbsp;*{e['label']}* (support {e['support']:.2f}): “{e['sentence']}”")
            st.caption(gv.NOTE + " The supporting reports are labelled with the classifier, so the citation check can disagree with the analysts' codes. "
                       "Evidence sentences are the model's own evidence, not human-verified.")
            st.markdown("**The whole graph, with this path highlighted**")
            ui.plot(charts.graph_figure(G, gv.circular_layout(G), gv.top_edges(G, 40, "lift"), path, m), key="graph_path")

with tab_algo:
    st.markdown("All four searches find a path of the **same cost** wherever one exists, except BFS, which only minimises hops and so often returns a costlier path. "
                "A* with a landmark heuristic reaches the same answer while expanding far fewer nodes. This is a search demonstration; the value of a path is its supporting reports.")
    summary = ui.safe(gv.search_summary, what="the 50-query comparison")
    if summary is not None:
        st.markdown("**Over 50 random label pairs** (saved result, seed 42)")
        ui.table(summary)
        st.markdown(f"A* with landmarks expanded **{summary.loc[summary['algorithm'] == 'astar_landmarks', 'mean nodes expanded'].iloc[0]}** nodes on average against "
                    f"**{summary.loc[summary['algorithm'] == 'dijkstra', 'mean nodes expanded'].iloc[0]}** for Dijkstra with the same path cost; BFS gave a costlier path on "
                    f"**{int(summary.loc[summary['algorithm'] == 'bfs', 'queries with cost > Dijkstra'].iloc[0])} of 50** queries.")
        ui.source("docs/results/phase2_search_comparison.md. Its header quotes the Phase 2 edge count (765); the graph above is the file the assistant uses (762).")
    st.markdown("**Try any pair**")
    c1, c2 = st.columns(2)
    a_label = c1.selectbox("From", names, key="a_from", index=0)
    b_label = c2.selectbox("To", names, key="a_to", index=min(5, len(names) - 1))
    if options[a_label] != options[b_label]:
        res = gv.run_searches(G, lm, options[a_label], options[b_label])
        ui.table(res.drop(columns=["key"]))
        if res["found"].any():
            ui.plot(charts.nodes_expanded(res, m), key="expanded")
ui.footer()
