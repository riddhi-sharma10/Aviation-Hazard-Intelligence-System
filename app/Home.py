"""AHIS dashboard: Home. Run with `streamlit run app/Home.py`.

The headline result, the three layers and the status of every phase. Everything shown is read from the saved result files, so the page
cannot drift from them. It needs no data files: if one is absent the matching tile says so.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import streamlit as st  # noqa: E402

from ahis.dashboard import charts, eval_view, forecast_view, mdtables, theme, ui  # noqa: E402

m = ui.setup("Aviation Hazard Intelligence System", "✈️",
             "Three layers on NASA ASRS incident reports: a reader, a predictor and a grounded assistant. End-term AI project, BMU B.Tech CSE.")

# ---- the headline: the result the project was built to find -------------------------------------------------------------------
ui.banner(mdtables.one_sentence_result(mdtables.read_text("docs/results/phase3_forecast.md")), "info")
st.caption("This is a negative result and it is reported as one. Source: docs/results/phase3_forecast.md.")

# ---- key numbers, each read from a file ---------------------------------------------------------------------------------------
pooled = forecast_view.pooled_table()
row = pooled.iloc[0]
cols = st.columns(4)
with cols[0]:
    info_path = ROOT / "data/processed/assistant/index_info.json"
    n_reports = f"{json.loads(info_path.read_text())['n_reports']:,}" if info_path.exists() else "n/a"
    ui.card("Reports indexed", n_reports, "NASA ASRS narratives, 2018 to 2026-05")
with cols[1]:
    ui.card("Forecast test", f"{int(row['positives'])} elevated of {int(row['n'])}",
            f"base rate {row['base_rate']:.3f}, 16 series, 29 test months")
with cols[2]:
    gpath = ROOT / "data/processed/graph/ahis_graph.json"
    if gpath.exists():
        g = json.loads(gpath.read_text(encoding="utf-8"))
        ui.card("Knowledge graph", f"{len(g['nodes'])} labels, {len(g['edges'])} edges", "association between labels, not causation")
    else:
        ui.card("Knowledge graph", "n/a", "build it with python scripts/build_graph.py")
with cols[3]:
    d = eval_view.decision_score()
    ui.card("Assistant, 30 test questions", f"{d['correct']} of {d['total']} correct", f"{d['pct']}% [{d['lo']}%, {d['hi']}%], scored once")

# ---- the experiment: B vs A+ --------------------------------------------------------------------------------------------------
st.subheader("The experiment that decides the project")
left, right = st.columns([3, 2])
with left:
    head = forecast_view.paired_headline()
    head = head[head["comparison"] == "B vs A+"].copy()
    head["label"] = head["model"].map(forecast_view.MODELS) + ", " + head["metric"].map({"brier": "Brier", "pr_auc": "PR-AUC"})
    fig = charts.forest(head, "label", m, title="Model B (text signal) minus Model A+ (raw counts), 95% interval",
                        facet_col="metric", color_col=None)
    ui.plot(fig, key="home_forest")
with right:
    st.markdown(
        "**Question.** Does the signal an AI reader pulls out of report text help forecast which airport-regions have an "
        "elevated month of hazard reports, beyond what simple report counts already tell us?\n\n"
        "**Answer.** We found no detectable benefit. Every interval contains 0, in the main run and in the sensitivity runs. "
        "With 109 elevated months the test could only see a large effect, so this is not proof that the text carries no information.\n\n"
        "**Why B vs A+.** B against weather alone would prove nothing, because A+ already gets the information that report counts carry.")
    ui.banner(theme.CAVEAT_FORECAST)

# ---- the three layers ---------------------------------------------------------------------------------------------------------
st.subheader("The three layers")
c1, c2, c3 = st.columns(3)
with c1:
    st.markdown("#### 1. Reader")
    st.write("A free TF-IDF classifier labels every report's anomalies, contributing factors and human factors. "
             "It beat an LLM on ASRS's own codes in the dev experiment, so no LLM is used for bulk labelling (D-14, D-16).")
    st.page_link("pages/2_Reports_and_Reader.py", label="Open Reports and Reader", icon="📄")
    st.page_link("pages/4_Knowledge_Graph.py", label="Open the Knowledge Graph", icon="🕸️")
with c2:
    st.markdown("#### 2. Predictor")
    st.write("Forecasts whether an airport-region-month will be elevated for a hazard category. Models A, A+, A++ and B are "
             "compared on the same rows with a rolling-origin backtest and no future leakage.")
    st.page_link("pages/5_Forecast.py", label="Open the Forecast", icon="📈")
    st.page_link("pages/3_Trends.py", label="Open Trends", icon="📊")
with c3:
    st.markdown("#### 3. Assistant")
    st.write("Answers questions with fixed templates over retrieved evidence. Every claim cites report ACNs or a graph path, "
             "and it refuses when evidence is missing. Nothing is generated.")
    st.page_link("pages/6_Assistant.py", label="Open the Assistant", icon="💬")
    st.page_link("pages/7_Evaluation_and_Robustness.py", label="Open Evaluation and Robustness", icon="🧪")
    st.page_link("pages/8_Planner.py", label="Open the Planner (stretch)", icon="🗂️")

# ---- phase status, from the roadmap -------------------------------------------------------------------------------------------
st.subheader("Where the project stands")
phases = mdtables.roadmap_phases(mdtables.read_text("docs/ROADMAP.md"))
for start in range(0, len(phases), 3):
    cols = st.columns(3)
    for col, ph in zip(cols, phases[start:start + 3]):
        kind = "caution" if ph["open_items"] else "good"
        text = "done, with open items" if ph["open_items"] else "done"
        with col:
            st.markdown(f'<div class="ahis-phase"><b>Phase {ph["phase"]}</b> · {ph["title"]}<br>{ui.badge(text, kind)} '
                        f'<span style="opacity:.7">{ph["weeks"]}</span></div>', unsafe_allow_html=True)
st.caption("Phases 7 and 8 have open items that need other people (reviews, rehearsals, the submission date). Source: docs/ROADMAP.md.")

with st.expander("What this app does not do"):
    st.markdown(
        "- It does not claim causes. A graph path shows association between labels that co-occur on reports.\n"
        "- It does not rank regions or series as strongest, weakest or most dangerous.\n"
        "- It does not show a forecast without its base rate.\n"
        "- It uses no LLM and no paid service. The zero-expense rule (D-15) covers the whole project.\n"
        "- It shows real NASA ASRS data only, never synthetic data.")
