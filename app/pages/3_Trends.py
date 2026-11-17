"""AHIS dashboard, page 3: Trends. Report counts per region, category and month, classifier against analyst factor shares, and a descriptive trend direction."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from ahis.dashboard import charts, forecast as fv, mdtables, trends as tr, ui  # noqa: E402

m = ui.setup("Trends", "📈", "How many reports were filed, by region, hazard category and month, and how the factors that analysts and the reader assign have moved.")
ui.guard(["data/interim/asrs_clean.csv", "data/processed/labels/labels_long.csv"])

clean = ui.load_clean()
rep = ui.load_report_table()
share_s, resolved, total = tr.resolved_share(clean, "2018-01", "2026-05")
ui.banner(f"<b>Counts of filed reports, not of incidents.</b> Only {share_s:.1%} of reports ({resolved:,} of {total:,}) have an airport we could resolve, so every region view rests on that subset. "
          "Report volume fell sharply in 2020 and recovered only partly, so a count partly tracks filing volume. The latest months are incomplete because reports arrive late (D-8).")

c = st.columns([1, 2, 2])
region = c[0].selectbox("FAA region", ["All regions"] + sorted(rep["region"].unique()))
cats = c[1].multiselect("Hazard categories", list(tr.CATEGORIES), default=list(tr.CATEGORIES), format_func=fv.pretty_category)
months = sorted(rep["month"].unique())
start, end = c[2].select_slider("Months", options=months, value=(months[0], months[-1]))

counts = tr.monthly_counts(rep, region, cats, start, end)
tab1, tab2, tab3, tab4 = st.tabs(["Reports per month", "Region x category", "Factor shares", "Trend direction (descriptive)"])

with tab1:
    if counts.empty:
        st.info("No reports match these filters.")
    else:
        ui.plot(charts.trend_lines(counts, m, f"Reports filed per month, {region}"), key="trend_lines")
        yc = tr.yearly_counts(rep[rep["month"].between(start, end)], region)
        ui.table(yc.reset_index().assign(category=lambda d: d["category"].map(fv.pretty_category)))
        ui.source("data/interim/asrs_clean.csv through the report table used by the forecast (same counts as docs/results/phase2_trends.md)")

with tab2:
    ui.plot(charts.heatmap(tr.region_category_matrix(rep[rep["month"].between(start, end)]), m, "Reports per region and hazard category"), key="heat")
    st.caption("A report counts toward every hazard category it maps to. Alaskan, Central and New England have too few reports to forecast (D-19).")
    ui.source("docs/results/phase2_trends.md")

with tab3:
    if ui.soft_guard(["data/processed/labels/region_month_shares.csv"], "The factor shares"):
        shares = ui.load_shares()
        kind = st.radio("Factor family", ["contributing", "human"], horizontal=True, format_func={"contributing": "Contributing factors", "human": "Human factors"}.get)
        top = st.slider("Factors shown", 3, 10, 5)
        ya = tr.yearly_shares(shares, kind, "analysts", region, top)
        yr = tr.yearly_shares(shares, kind, "reader", region, top)
        ui.plot(charts.share_compare(yr, ya, m, f"Share of reports carrying each factor, {region}: analysts' codes (solid) against the classifier (dashed)"), key="shares")
        st.caption("The classifier follows the level but smooths the month-to-month swings, which is why the text signal is weaker than the analysts' own codes. "
                   "Shares are weighted by the reports in each region-month (about 6 per region-month, so single months are noisy) and drawn by year.")
        ui.source("data/processed/labels/region_month_shares.csv; docs/results/phase2_labelling_check.md (D-17)")

with tab4:
    ui.banner("<b>Descriptive only.</b> A straight line fitted to monthly counts from the chosen start. Neighbouring months are not independent, so the interval is optimistic; "
              "the latest months are incomplete; and a trend in filed reports is not a trend in incidents. There is no statistical test behind a direction here.", "caution")
    t0 = st.selectbox("Fit from", [mo for mo in months if mo >= "2020-06"], index=[mo for mo in months if mo >= "2020-06"].index(tr.TREND_START) if tr.TREND_START in months else 0,
                      help="The default starts after the 2020 volume drop.")
    full = tr.monthly_counts(rep, region, cats)
    if full.empty:
        st.info("No reports match these filters.")
    else:
        td = tr.trend_direction(full, t0)
        ui.plot(charts.trend_intervals(td.assign(category=td["category"]), m), key="trend_int")
        ui.table(td.assign(category=td["category"].map(fv.pretty_category), change_per_year=td["change_per_year"].round(2), lo=td["lo"].round(2), hi=td["hi"].round(2)).rename(
            columns={"change_per_year": "change in monthly reports per year", "lo": "95% low", "hi": "95% high"}))
        ui.source("computed here from the report table; approximate 95% interval from ordinary least squares")
ui.footer()
