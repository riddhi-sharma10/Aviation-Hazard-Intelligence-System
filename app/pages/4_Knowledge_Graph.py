"""AHIS dashboard: Knowledge Graph. The label graph, an A* path finder with the supporting reports, and A* against the other searches."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import streamlit as st  # noqa: E402

from ahis.assistant import graph_evidence  # noqa: E402
from ahis.dashboard import charts, graph_view as gv, mdtables, theme, ui  # noqa: E402
from ahis.graph import build  # noqa: E402

m = ui.setup("Knowledge Graph", "🕸️", "Labels that co-occur on reports, and the paths between them found with A*.")
ui.guard(["data/processed/graph/ahis_graph.json"])
ui.banner(theme.CAVEAT_ASSOCIATION)

G, lm = ui.load_graph()
summ = gv.graph_summary(G)
cols = st.columns(4)
with cols[0]:
    ui.card("Labels (nodes)", f"{summ['nodes']}", "classifier labels plus 5 hazard categories")
with cols[1]:
    ui.card("Edges", f"{summ['edges']}", "each needs 20+ reports, P(Y|X) 0.05+, lift 1.5+")
with cols[2]:
    ui.card("Density", f"{summ['density']:.0%}", "of possible directed edges (D-28)")
with cols[3]:
    ui.card("Isolated labels", f"{summ['isolated']}", "no qualifying edge")
st.caption("Edge cost = -log P(Y | X). Hazard-category nodes come from the analysts' codes; the other nodes come from the classifier. "
           "The graph is dense, so the picture shows only the strongest edges.")

options = gv.node_options(G)


def _pick(names: list[str], prefix: str, fallback: int) -> int:
    """Index of the first option that starts with `prefix` (a sensible default pair), else `fallback`."""
    return next((i for i, n in enumerate(names) if n.startswith(prefix)), min(fallback, len(names) - 1))


tab_explore, tab_path, tab_algo = st.tabs(["Explore", "Find a path", "A* vs the other searches"])

with tab_explore:
    c1, c2, c3 = st.columns(3)
    k = c1.slider("Edges drawn", 10, 200, 70, step=10)
    by = c2.radio("Strongest by", ["lift", "cond_prob", "n_acns"], horizontal=True,
                  format_func={"lift": "Lift", "cond_prob": "P(Y|X)", "n_acns": "Reports"}.get)
    axes = c3.multiselect("Only these label groups", list(gv.AXIS_ORDER), default=list(gv.AXIS_ORDER), format_func=lambda a: gv.AXIS_NAMES[a])
    focus_label = st.selectbox("Focus on one label (optional)", ["(none)"] + list(options))
    focus = options.get(focus_label)
    edges = gv.top_edges(G, k, by, tuple(axes) if axes else None, focus)
    pos = gv.circular_layout(G)
    ui.plot(charts.graph_figure(G, pos, edges, None, m, show_labels=st.checkbox("Show labels", True)), key="graph_explore")
    st.caption("Lines are association strength, not cause. The 'strongest edges' filter is a display choice for a dense graph, not a ranking of hazards.")
    with st.expander("Edges drawn"):
        ui.table(edges[["from", "to", "cond_prob", "lift", "n_acns"]].round(3))
    with st.expander("All labels"):
        ui.table(gv.node_table(G))

with tab_path:
    labels_list = list(options)
    c1, c2 = st.columns(2)
    src_label = c1.selectbox("From", labels_list, index=_pick(labels_list, "Fatigue", 0))
    tgt_label = c2.selectbox("To", labels_list, index=_pick(labels_list, "Workload", 1))
    src, tgt = options[src_label], options[tgt_label]
    if src == tgt:
        st.info("Pick two different labels.")
    else:
        ev = graph_evidence.link(src, tgt, G, lm)
        if ev is None:
            st.warning(f"{G.nodes[src]['label']} and {G.nodes[tgt]['label']} do not co-occur on enough reports (at least 20, and more often than chance) "
                       "to form a path, so the assistant would refuse this question (reason: no_path).")
        else:
            path = ev.payload["path_nodes"]
            names = [G.nodes[n]["label"] for n in path]
            steps = gv.path_steps(G, path)
            st.markdown(f"**{names[0]} is associated with {names[-1]}** through {len(steps)} step{'s' if len(steps) > 1 else ''}: " + " → ".join(names))
            ui.plot(charts.step_chain(names, steps["P(to | from)"].tolist(), m), key="chain")
            if ev.payload.get("hazard_nodes_gold"):
                ui.banner("A hazard-category node on this path comes from the analysts' human codes. The other labels are classifier output.", "info")
            ui.table(steps.drop(columns=["acns"]).assign(**{"P(to | from)": steps["P(to | from)"].round(3)}))
            st.markdown("**Supporting reports**")
            meta = ui.load_meta() if not ui.missing(["data/processed/assistant/meta.csv"]) else None
            for i, row in steps.iterrows():
                with st.expander(f"Step {row['step']}: {row['from']} → {row['to']} · {row['supporting reports']:,} supporting reports"):
                    for acn in row["acns"][:5]:
                        if meta is not None and acn in meta.index:
                            r = meta.loc[acn]
                            st.markdown(f"**ACN {acn}** ({r['month']}, {r['region']}): {r['snippet']}")
                        else:
                            st.markdown(f"**ACN {acn}**")
            st.markdown("**Whole graph, with this path highlighted**")
            edges = gv.top_edges(G, 40, "lift")
            ui.plot(charts.graph_figure(G, gv.circular_layout(G), edges, path, m), key="graph_path")
            st.caption(gv.NOTE + " The supporting reports are labelled with the classifier, so the citation check (Assistant page) can disagree with the analysts' codes.")

with tab_algo:
    st.markdown("All four searches find a path of the **same cost** wherever one exists, except BFS, which only minimises hops and so often returns a costlier path. "
                "A* with a landmark heuristic reaches the same answer while expanding far fewer nodes. This is a search demonstration; "
                "the value of a path is its supporting reports, not the search.")
    labels_list = list(options)
    c1, c2 = st.columns(2)
    a_label = c1.selectbox("From", labels_list, key="a_from", index=0)
    b_label = c2.selectbox("To", labels_list, key="a_to", index=min(5, len(labels_list) - 1))
    a, b = options[a_label], options[b_label]
    if a != b:
        import plotly.graph_objects as go
        res = gv.run_searches(G, lm, a, b)
        ui.table(res.drop(columns=["key"]))
        ok = res[res["found"]]
        if not ok.empty:
            fig = go.Figure(go.Bar(x=ok["algorithm"], y=ok["nodes expanded"], marker_color=theme.palette(m)["primary"]))
            fig.update_layout(**theme.plotly_layout(m, height=320, title="Nodes expanded (fewer is better)"))
            ui.plot(fig, key="expanded")
    st.markdown("**Over 50 random label pairs** (saved result, seed 42)")
    summ_t = mdtables.find_table("docs/results/phase2_search_comparison.md", "Summary", must_have="algorithm")
    ui.table(summ_t)
    st.caption("Source: docs/results/phase2_search_comparison.md. The header of that file quotes an older edge count; the graph above is the current one.")
