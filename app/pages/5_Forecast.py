"""AHIS dashboard: Forecast. Probability of an elevated month next to its base rate, the pooled results and the B vs A+ comparison."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from ahis.assistant.forecast_evidence import NO_FORECAST_REGIONS  # noqa: E402
from ahis.config import load_config  # noqa: E402
from ahis.dashboard import charts, forecast_view as fv, mdtables, theme, ui  # noqa: E402

m = ui.setup("Forecast", "📈", "Will this airport region have an elevated month of reports for this hazard category? Weak forecasts, shown honestly.")
ui.guard([fv.PREDICTIONS])
ui.banner(theme.CAVEAT_FORECAST)

pred = ui.load_predictions()
summ = fv.test_summary(pred)
pooled_base = fv.pooled_base_rate(pred)
series_base = fv.base_rates()

# ---- the test in numbers ------------------------------------------------------------------------------------------------------
cfg = load_config()["assistant"]["evaluation"]
sha = fv.file_sha256()
pinned = bool(cfg.get("predictions_sha256")) and sha == cfg["predictions_sha256"]
cols = st.columns(4)
with cols[0]:
    ui.card("Test period", f"{summ['first_month']} to {summ['last_month']}", f"{summ['months']} months, never seen in training or tuning")
with cols[1]:
    ui.card("Series-months", f"{summ['rows']}", f"{summ['series']} series (region x hazard category)")
with cols[2]:
    ui.card("Elevated months", f"{summ['positives']}", f"base rate {summ['base_rate']:.3f}")
with cols[3]:
    ui.card("Predictions file", "pinned, verified" if pinned else "NOT the pinned file", f"sha256 {sha[:10]}...")
if not pinned:
    ui.banner("This predictions file does not match the pinned one (D-26, D-31). Gradient-boosting numbers may differ from the write-up.", "bad")

tab_one, tab_pooled, tab_b, tab_sens, tab_none = st.tabs(
    ["One series", "All series pooled", "Does the text help? (B vs A+)", "Sensitivity", "Where there is no forecast"])

# ---- one series ---------------------------------------------------------------------------------------------------------------
with tab_one:
    series = fv.series_list(pred)
    regions = sorted({r for r, _ in series})
    c1, c2, c3 = st.columns([2, 2, 2])
    region = c1.selectbox("Region", regions)
    cats = [c for r, c in series if r == region]
    category = c2.selectbox("Hazard category", cats, format_func=fv.pretty_category)
    model = c3.radio("Model family", list(fv.MODELS), format_func=fv.MODELS.get, horizontal=True)
    groups = st.multiselect("Models to draw", list(fv.GROUPS), default=list(fv.GROUPS), format_func=lambda g: theme.MODEL_NAMES[g])
    frame = fv.series_frame(pred, region, category, model)
    card = fv.series_card(frame, series_base[(region, category)])
    fig = charts.forecast_lines(frame, card["base_rate_before_test"], pooled_base, groups=groups or list(fv.GROUPS), mode=m,
                                title=f"{region}, {fv.pretty_category(category)}: forecast probability by month")
    ui.plot(fig, key="forecast_series")
    k1, k2, k3 = st.columns(3)
    k1.metric("Test months in this series", card["months"])
    k2.metric("Elevated months", card["positives"])
    k3.metric("Base rate before the test", f"{card['base_rate_before_test']:.0%}")
    ui.banner(f"This series has only <b>{card['positives']}</b> elevated months in {card['months']}. One or two months can swing any score by 0.2 or more, "
              "so no per-series score or interval is shown, and series are never ranked. Lines that hover near the base rate mean the model has little to say.", "info")
    if model == "hgb":
        st.caption("Gradient-boosting probabilities can differ between machines (D-26). This page reads the pinned file.")
    with st.expander("The numbers behind the chart"):
        ui.table(frame.assign(**{g: frame[g].round(3) for g in fv.GROUPS if g in frame.columns}))

# ---- pooled -------------------------------------------------------------------------------------------------------------------
with tab_pooled:
    pooled = fv.pooled_table()
    metric = st.radio("Metric", ["pr_auc", "roc_auc", "brier"], horizontal=True,
                      format_func={"pr_auc": "PR-AUC", "roc_auc": "ROC-AUC", "brier": "Brier score"}.get)
    ui.plot(charts.pooled_metric(pooled, metric, m), key="pooled")
    models_only = pooled[pooled["group"].isin(fv.GROUPS)]
    st.markdown(
        f"The dashed line is what a model with **no skill** would score. Every model sits close to it and every interval overlaps every other. "
        f"The Brier scores ({models_only['brier'].min():.3f} to {models_only['brier'].max():.3f}) are barely better than the constant that already "
        f"knew the base rate ({pooled_base * (1 - pooled_base):.3f}). "
        "In plain terms: **none of these models forecasts elevated months well**, so there was little for a text signal to add to.")
    st.caption("Intervals are 95% bootstrap intervals over whole test months. Source: docs/results/phase3_backtest.md.")
    with st.expander("Full table"):
        show = pooled[["model", "group", "n", "positives", "base_rate", "pr_auc", "pr_auc_lo", "pr_auc_hi", "roc_auc", "roc_auc_lo", "roc_auc_hi",
                       "brier", "brier_lo", "brier_hi"]]
        ui.table(show)

# ---- B vs A+ ------------------------------------------------------------------------------------------------------------------
with tab_b:
    st.markdown(
        "**The comparison that matters is B vs A+.** B adds the text-classifier signal to A+ (raw report counts). B vs A alone would prove nothing, "
        "because A+ already gets the information that counts carry. A++ adds the analysts' own coded factors as a second control.")
    head = fv.paired_headline().copy()
    head["label"] = head["model"].map(fv.MODELS) + " · " + head["comparison"]
    head["metric_name"] = head["metric"].map({"brier": "Brier (negative favours the first model)", "pr_auc": "PR-AUC (positive favours the first model)"})
    ui.plot(charts.forest(head, "label", m, title="First model minus second, 95% interval", facet_col="metric_name"), key="paired")
    every = pd.concat([fv.paired_headline(), fv.paired_context()])
    n_cross = int(((every["lo"] <= 0) & (every["hi"] >= 0)).sum())
    if n_cross == len(every):
        st.success(f"All {len(every)} paired comparisons (including the context pairs below) have an interval that contains 0. "
                   "We found no detectable gain from the text signal, in either model family.")
    else:
        st.warning(f"{n_cross} of {len(every)} paired comparisons have an interval that contains 0. See the table for the others.")
    half = float(((head[head["metric"] == "brier"]["hi"] - head[head["metric"] == "brier"]["lo"]) / 2).median())
    st.markdown(f"The Brier intervals are about plus or minus {half:.3f} wide, so only a gain larger than roughly that could have been seen. "
                "**This does not show that the text carries no information**; it shows the test could only detect large effects.")
    with st.expander("Context: A+ vs A and A++ vs A+"):
        ctx = fv.paired_context().copy()
        ctx["label"] = ctx["model"].map(fv.MODELS) + " · " + ctx["comparison"]
        ctx["metric_name"] = ctx["metric"].map({"brier": "Brier", "pr_auc": "PR-AUC"})
        ui.plot(charts.forest(ctx, "label", m, title="Context comparisons, 95% interval", facet_col="metric_name"), key="paired_ctx")
    with st.expander("Table"):
        ui.table(head[["model", "comparison", "metric", "diff", "lo", "hi", "p", "reading"]])
    st.caption("Method (D-22): both models scored on the same rows; whole test months resampled with replacement, 1,000 times. "
               "Source: docs/results/phase4_paired_tests.md.")

# ---- sensitivity --------------------------------------------------------------------------------------------------------------
with tab_sens:
    st.markdown("Does the answer survive other reasonable choices? Each variant re-runs the comparison with one thing changed.")
    ui.table(fv.sensitivity_variants())
    sens = fv.sensitivity_b_vs_aplus()
    sens = sens[sens["metric"] == "brier"].copy()
    sens["label"] = sens["variant"] + " · " + sens["model"].map(fv.MODELS)
    ui.plot(charts.forest(sens, "label", m, title="B vs A+, Brier difference, by variant (negative favours B)"), key="sens")
    ui.banner("In one cell, 'Other included, no weather' with logistic regression, B is <b>worse</b> than A+ (interval above 0). We do not know why. "
              "It is one cell of many with no correction for multiple looks, so it should not be over-read in either direction. "
              "The k_sd 1.5 run has only 62 elevated months, below the project minimum of 75, so it is a direction check only.")
    st.caption("Source: docs/results/phase5_sensitivity.md.")

# ---- where there is no forecast -----------------------------------------------------------------------------------------------
with tab_none:
    st.markdown("A forecast needs a series with enough reports. Where there is none, the app says so instead of showing a number.")
    for name, why in NO_FORECAST_REGIONS.items():
        st.markdown(f"- **{name.title()}**: {why}")
    first, last = fv.test_period()
    st.markdown(f"- **Months outside {first} to {last}**: no out-of-sample forecast exists. Earlier months were used to fit and tune the models.")
    st.markdown("- **Hazard categories other than the 16 viable series**: they did not have enough reports (at least 2 a month on average and 24 months of history).")
    st.caption("Source: D-19 and src/ahis/assistant/forecast_evidence.py.")
