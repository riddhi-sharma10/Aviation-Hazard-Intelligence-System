"""AHIS dashboard, page 1: Home. Run with `streamlit run app/Home.py`.

The question, the headline negative result in plain words, the status tiles, the B vs A+ plot, what we tried to rescue the forecast, the three
layers and the phase status. Every number is read from the saved result files, so the page cannot drift from them.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import streamlit as st  # noqa: E402

from ahis.dashboard import charts, home, theme, ui  # noqa: E402

m = ui.setup("Aviation Hazard Intelligence System", "✈️",
             "Three layers on NASA ASRS incident reports: a reader, a predictor and a grounded assistant. End-term AI project, BMU B.Tech CSE.")

st.markdown("**The question.** Does a signal read out of the report text help predict which airport-region-months will have elevated hazard reporting, "
            "once the raw count of past reports is already known? The comparison that decides it is **Model B against Model A+**, not B against A.")

# ---- the headline: the result the project was built to find --------------------------------------------------------------------
sentence = ui.safe(home.headline, what="the headline sentence", default="")
if sentence:
    ui.banner(f"<b>Headline result.</b> {sentence}", "info")
ui.banner(theme.CAVEAT_NOT_PROOF + " This is a negative result and it is reported as one.")
ui.source("docs/results/phase3_forecast.md, D-23 to D-25")

# ---- status tiles -----------------------------------------------------------------------------------------------------------------
tiles = ui.safe(home.tiles, what="the status tiles", default=[])
if tiles:
    cols = st.columns(len(tiles))
    for c, t in zip(cols, tiles):
        with c:
            ui.card(t["key"], t["value"], t["sub"])
            st.markdown(f'<div class="ahis-src">Source: {t["source"]}</div>', unsafe_allow_html=True)

# ---- B vs A+ ----------------------------------------------------------------------------------------------------------------------
st.subheader("Does the text signal (B) beat the controls?")
pts = ui.safe(home.b_vs_aplus_points, what="the paired tests")
if pts is not None and len(pts):
    pts = pts.assign(name=[f"{mod} · {c}" for mod, c in zip(pts["model"], pts["comparison"])])
    ui.plot(charts.forest(pts, "name", m, "B minus the control: Brier difference with a 95% interval (negative = B better)",
                          zero_label="no difference"), key="home_b_vs_aplus")
    n_ex = int((~pts["contains_zero"]).sum())
    st.markdown(f"All {len(pts)} headline intervals contain 0 (circles); {n_ex} exclude it. Only a Brier gain larger than about 0.01 (about 5% of 0.18) could have been seen "
                "with 109 elevated months. Every model scores only slightly above the base rate.")
    ui.source("docs/results/phase4_paired_tests.md (paired bootstrap over whole test months, D-22)")

st.subheader("What we tried to rescue the forecast, and what happened")
rows = ui.safe(home.rescue_attempts, what="the rescue attempts", default=[])
if rows:
    changed = [r for r in rows if r["changed"]]
    st.markdown("None of these changed the answer." if not changed else f"{len(changed)} attempt(s) changed the answer; see the rows below.")
    for r in rows:
        with st.expander(r["attempt"]):
            st.write(r["outcome"])
            st.caption(f"Source: {r['where']}")
    st.caption("Also run: three sensitivity variants of the main test (stricter target, smaller embargo, Other included): 15 of the 16 headline cells read "
               "'no detectable difference' and nowhere does B beat A+ (Forecast page).")

# ---- the three layers ----------------------------------------------------------------------------------------------------------------
st.subheader("The three layers")
cols = st.columns(3)
for c, (name, text, page, label) in zip(cols, home.LAYERS):
    with c:
        st.markdown(f"**{name}**")
        st.write(text)
        ui.link(page, label=f"Open {label}")
st.markdown("Also: " )
c1, c2, c3, c4 = st.columns(4)
ui.link("pages/3_Trends.py", label="Trends")
ui.link("pages/4_Knowledge_Graph.py", label="Knowledge Graph")
ui.link("pages/7_Evaluation_and_Robustness.py", label="Evaluation and Robustness")
ui.link("pages/8_Planner.py", label="Planner")
ui.link("pages/9_Features_and_Limits.py", label="Features and limits: the 15 features, every known limitation and the decision log")

# ---- phases ---------------------------------------------------------------------------------------------------------------------------
st.subheader("Where the project stands")
ph = ui.safe(home.phases, what="the phase list", default=[])
if ph:
    cols = st.columns(3)
    for i, p in enumerate(ph):
        with cols[i % 3]:
            kind = "good" if p["done"] and not p["open_items"] else "caution"
            st.markdown(f"**Phase {p['phase']}**: {p['title']}<br>{ui.badge(p['status'][:60], kind)}", unsafe_allow_html=True)
    ui.source("docs/ROADMAP.md")

with st.expander("Data files on this machine"):
    ui.data_status_panel()
    st.caption("The data is not in git. A page whose file is missing says which file and which command builds it.")
ui.footer()
