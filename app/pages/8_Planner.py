"""AHIS dashboard, page 8: Planner (optional stretch). A constraint planner that picks which report series-months to look at, under adjustable limits.
A method demonstration: no ground truth, illustrative limits, the order is not a risk ranking."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import streamlit as st  # noqa: E402

from ahis.config import load_config  # noqa: E402
from ahis.dashboard import charts, evaluation as ev, planner as pv, theme, ui  # noqa: E402

m = ui.setup("Planner", "🗂️", "A stretch module: choose up to K series-months to investigate, subject to limits. A method demonstration.")
ui.guard(["data/interim/asrs_clean.csv", "data/processed/labels/labels_long.csv"])
ui.banner(theme.CAVEAT_PLANNER)
st.caption(pv.NOT_MODELLED)

cfg = load_config()
pc = cfg["planner"]
months = pv.planning_months(cfg)

with st.sidebar:
    st.markdown("### Planner settings")
    month = st.selectbox("Planning month t", months, index=len(months) - 1, help="Candidates are the latest complete months, at most t-7 because of the 6-month filing lag (D-8).")
    k = st.slider("Items in total (K)", 1, 8, int(pc["max_items"]))
    per_region = st.slider("At most per region", 1, 3, int(pc["max_per_region"]))
    per_cat = st.slider("At most per hazard category", 1, 3, int(pc["max_per_category"]))
    min_reports = st.slider("At least this many supporting reports", 1, 6, int(pc["min_reports"]))
    window = st.slider("Candidate months", 1, 6, int(pc["window_months"]))
    solver = st.radio("Solver", list(pv.SOLVER_NAMES), format_func=pv.SOLVER_NAMES.get)
    use_graph = st.checkbox("Add the graph-path term to the score", value=False)
    gw = st.slider("Graph weight", 0.0, 1.0, 0.5, 0.1, disabled=not use_graph)

over = pv.limits_overrides(k, per_region, per_cat, min_reports, window)
if use_graph:
    over["weights"] = {"graph_path": float(gw)}
world = ui.load_planner_world()
graph = None
if use_graph:
    if ui.missing(["data/processed/graph/ahis_graph.json"]):
        st.warning("The graph file is missing, so the graph term is off. Build it with python scripts/build_graph.py.")
    else:
        graph, _ = ui.load_graph()
try:
    problem, result = pv.run(world, cfg, month, solver, over, graph)
except ValueError as e:
    st.error(str(e))
    ui.footer()
    st.stop()

c = st.columns(4)
with c[0]:
    ui.card("Plan score", f"{result.score:.2f}", f"{len(result.plan)} items chosen")
with c[1]:
    ui.card("Candidates", f"{len(problem.items)}", f"{sum(i.score > 0 for i in problem.eligible)} eligible with a positive score")
with c[2]:
    ui.card("Nodes searched", f"{result.nodes:,}", f"{result.seconds * 1000:.1f} ms")
with c[3]:
    ui.card("Constraint check", "passed" if not result.violations else "FAILED", "optimal" if result.optimal else ("timed out" if result.timed_out else "not proven optimal"))
if result.timed_out:
    ui.banner("Plain backtracking was stopped at its node limit, so this plan is not proven best.", "bad")
if result.violations:
    st.error("; ".join(result.violations))

st.subheader(f"Plan for {month}")
plan = pv.plan_frame(problem, result)
if plan.empty:
    st.info("No plan: no candidate is eligible. A series needs a defined baseline and at least the minimum number of reports in its month.")
else:
    ui.table(plan.drop(columns=["acns"]).round(3))
    st.caption("Score = excess over the series' own trailing 12-month baseline (capped, in SD) plus a rise in the share of one label, plus an optional graph term. "
               "It is a rule on past data. It is **not** a forecast and not a measure of risk, and it does not say one series is riskier than another.")
    st.markdown("**Evidence for each item**")
    have_meta = not ui.missing(["data/processed/assistant/meta.csv"])
    meta = ui.load_meta() if have_meta else None
    for i, row in plan.iterrows():
        with st.expander(f"{i + 1}. {row['region']} · {row['category'].replace('_', ' ')} · {row['month']} · score {row['score']:.2f}"):
            st.markdown(f"{row['reports']} reports, {row['excess (SD)']:.1f} SD above the series' trailing baseline"
                        + (f"; theme: {row['theme']}" if row["theme"] else "") + ("; elevated by the D-4 rule" if row["elevated (D-4 rule)"] else "; not elevated by the D-4 rule"))
            for acn in row["acns"][:5]:
                if meta is not None and acn in meta.index:
                    r = meta.loc[acn]
                    st.markdown(f"**ACN {acn}** ({r['month']}, {r['region']}): {r['snippet']}")
                else:
                    st.markdown(f"**ACN {acn}**")

with st.expander("Every candidate and why some are not eligible"):
    ui.table(pv.candidate_frame(problem).round(3))
with st.expander("Greedy against the exact searches on this problem", expanded=True):
    ui.table(pv.compare_solvers(problem))
    st.caption("The two exact searches must reach the same best score. At the default limits greedy is already optimal in every test month; where limits bind it is not, and plain backtracking becomes expensive.")

st.subheader("How much does this plan change when a limit moves by one?")
sens = ui.safe(pv.sensitivity_to_limits, world, cfg, month, over, solver, graph, what="the live sensitivity")
if sens is not None and len(sens):
    ui.plot(charts.stability_bars(sens, m), key="stab_live")
    st.caption("The plan is sensitive to the made-up numbers, which is what a rule with made-up parameters should show: read any particular plan as an example of the method. "
               "Saved result over all 29 planning months below.")
stab = ui.safe(ev.planner_stability, what="the saved stability table")
if stab is not None:
    with st.expander("Saved stability over all 29 planning months"):
        ui.table(stab)
        ui.source("docs/results/phase6_planner_eval.md")

with st.expander("Saved results over all 29 planning months (greedy against exact search)"):
    ui.table(ev.planner_solvers())
    st.markdown("**Under other limits**")
    ui.table(ev.planner_other_limits())
    ui.source("docs/results/phase6_planner_eval.md. Where limits bind (one item per region or per category) greedy misses the best plan in 9 to 11 of the 29 months.")

h = ui.safe(ev.planner_hindsight, what="the hindsight check")
if h:
    ui.banner(f"<b>Hindsight check:</b> of the {h['chosen_total']} series-months chosen over the 29 plans, {h['chosen_elevated']} ({h['chosen_rate']:.0%}) were elevated in the first month after the window; "
              f"of all {h['all_total']} candidates, {h['all_elevated']} ({h['all_rate']:.0%}). The chosen items were <b>not</b> more often elevated, so the order gives no support as a risk ranking.")
st.caption(pv.STANDING_NOTE)
ui.footer()
