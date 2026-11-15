"""AHIS dashboard: Trends. Report counts per region, hazard category and month, and how contributing-factor shares move by year."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import streamlit as st  # noqa: E402

from ahis.config import load_config  # noqa: E402
from ahis.dashboard import charts, forecast_view as fv, trends as tr, ui  # noqa: E402

m = ui.setup("Trends", "📊", "How many reports were filed, where and for which hazard category.")
ui.guard(["data/interim/asrs_clean.csv"])

clean = ui.load_clean()
rep = ui.load_report_table()
rng = load_config()["data"]["date_range"]
share, resolved, total = tr.resolved_share(clean, rng["start"], rng["end"])

ui.banner(f"These are counts of <b>filed reports</b>, not of incidents. Only <b>{share:.1%}</b> of reports ({resolved:,} of {total:,}) have a resolved "
          "airport, so every regional view rests on that subset. Report volume dropped sharply from 2020 and recovered only partly, so counts "
          "partly track filing volume. The latest months are incomplete because reports are filed late.", "info")

region = st.selectbox("Region", ["All regions"] + sorted(rep["region"].unique()))
tab_time, tab_matrix, tab_factors = st.tabs(["Reports over time", "Region by category", "Contributing factors by year"])

with tab_time:
    cats = st.multiselect("Hazard categories", list(tr.CATEGORIES), default=list(tr.CATEGORIES), format_func=fv.pretty_category)
    counts = tr.monthly_counts(rep, region, cats or None)
    if counts.empty:
        st.info("No reports for this selection.")
    else:
        smooth = st.checkbox("Smooth with a 3-month average", value=False)
        view = counts.rolling(3, min_periods=1).mean() if smooth else counts
        ui.plot(charts.trend_lines(view, m, f"{region}: reports filed per month"), key="trend")
        st.caption("A report counts toward every hazard category it maps to, so categories overlap. Source: data/interim/asrs_clean.csv.")
        st.markdown("**By year**")
        ui.table(tr.yearly_counts(rep, region).reset_index().rename(columns={"category": "hazard category"}))

with tab_matrix:
    matrix = tr.region_category_matrix(rep)
    ui.plot(charts.heatmap(matrix, m, "Reports per region and hazard category, whole period"), key="heat")
    st.caption("Alaskan, Central and New England have too few reports for a forecast (D-19). The matrix describes volume only; it ranks nothing.")

with tab_factors:
    ui.guard(["data/processed/labels/region_month_shares.csv"])
    shares = ui.load_shares()
    c1, c2, c3 = st.columns(3)
    kind = c1.radio("Factor type", ["contributing", "human"], horizontal=True, format_func=str.capitalize)
    source = c2.radio("Source", ["reader", "analysts"], horizontal=True, format_func={"reader": "Reader (TF-IDF labels)", "analysts": "Analysts' codes"}.get)
    top = c3.slider("Factors shown", 3, 10, 6)
    long = tr.yearly_shares(shares, kind, source, region, top)
    if long.empty:
        st.info("No shares for this selection.")
    else:
        ui.plot(charts.share_lines(long, m, f"{region}: share of reports carrying each {kind} factor"), key="shares")
        st.caption("Shares are weighted by the number of reports in each region-month. A typical region-month has only about 6 reports (maximum 57), "
                   "so monthly shares are noisy and are shown by year. Source: data/processed/labels/region_month_shares.csv.")
