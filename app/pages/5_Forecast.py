"""AHIS dashboard, page 5: Forecast. One series at a time with its base rate, the pooled results, the B vs A+ comparison, the sensitivity runs,
the expert-system baseline and the autoencoder ablation. Never a ranking of series (5 to 9 elevated months each)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from ahis.dashboard import charts, forecast as fv, theme, ui  # noqa: E402

m = ui.setup("Forecast", "🔮", "Will an airport-region-month have elevated hazard reports? Four models and an expert-rule baseline, always next to the base rate.")
ui.guard(["data/processed/forecast/predictions.csv"])
ui.banner(theme.CAVEAT_FORECAST)

pred = ui.load_predictions()
expert = ui.load_expert()
summ = fv.test_summary(pred)
cols = st.columns(4)
with cols[0]:
    ui.card("Test months", f"{summ['months']}", f"{summ['first_month']} to {summ['last_month']}")
with cols[1]:
    ui.card("Series", f"{summ['series']}", "6 regions x 4 hazard categories (project minimum 15)")
with cols[2]:
    ui.card("Elevated series-months", f"{summ['positives']} of {summ['rows']}", "an elevated month is above the mean + 1 SD of the previous 12 (D-4)")
with cols[3]:
    ui.card("Base rate", f"{summ['base_rate']:.3f}", "a score with no skill has PR-AUC about this")
ui.source("data/processed/forecast/predictions.csv (the pinned file, D-26, never regenerated); docs/results/phase3_forecast.md")

tab_series, tab_pooled, tab_paired, tab_sens, tab_expert, tab_ae = st.tabs(
    ["One series", "Pooled results", "B vs A+ and A++", "Sensitivity and rescue runs", "Expert-system baseline", "Autoencoder"])

# ============================================================================================================================
with tab_series:
    st.markdown("Pick a region and a hazard category. The page shows how each model's probability moved over the 29 test months beside the series' own base rate. "
                "It does **not** say which series is easier or harder: each has only 5 to 9 elevated months, so one or two months can swing its score by 0.2 or more.")
    series = fv.series_list(pred)
    regions = sorted({r for r, _ in series}) + sorted(fv.dropped_regions())
    cats = sorted({c for _, c in series})
    c1, c2, c3 = st.columns(3)
    region = c1.selectbox("FAA region", regions)
    category = c2.selectbox("Hazard category", cats, format_func=fv.pretty_category)
    family = c3.radio("Model family", list(fv.MODELS), format_func=fv.MODELS.get, horizontal=True)
    reason = fv.refusal_for_region(region)
    if reason:
        ui.banner(f"<b>No forecast for {region}.</b> {reason}", "bad")
        st.caption("A refusal is shown instead of a number on purpose (D-19). Nothing is made up for a series that was not modelled.")
    elif (region, category) not in series:
        ui.banner(f"<b>No forecast for {region}, {fv.pretty_category(category)}.</b> That series did not have enough reports to forecast: a series needed at least 2 reports a month on average "
                  "and 24 months of defined history. 16 series passed.", "bad")
    else:
        frame = fv.series_frame(pred, region, category, family, expert)
        base = fv.base_rates()[(region, category)]
        card = fv.series_card(frame, base)
        a, b, c = st.columns(3)
        with a:
            ui.card("Elevated months in the test", f"{card['positives']} of {card['months']}", f"base rate in the test {card['base_rate_in_test']:.0%}")
        with b:
            ui.card("Base rate before the test", f"{card['base_rate_before_test']:.0%}", "known when the forecast was made")
        with c:
            ui.card("Pooled test base rate", f"{summ['base_rate']:.0%}", "all 16 series")
        ui.plot(charts.forecast_lines(frame, base, summ["base_rate"], mode=m, title=f"{region} · {fv.pretty_category(category)} · {fv.MODELS[family]}"), key="series_chart")
        if expert is None:
            st.caption("The expert-rule line needs `data/processed/forecast/expert_predictions.csv`: build it with `python scripts/make_expert_predictions.py` (about 20 seconds).")
        if family == "hgb":
            ui.banner(theme.CAVEAT_HGB)
        st.caption("Triangles on the floor mark the months that really were elevated. Lines are labelled by colour and by style; B is the model under test. "
                   "Green and red are never used here, because no model is detectably better than another.")
        with st.expander("Month by month"):
            show = frame.assign(target=frame["target"].map({1: "elevated", 0: "-"})).rename(columns={"target": "actual"})
            ui.table(show.round(3))
        st.markdown("**One month**")
        mo = st.selectbox("Month", frame["month"].tolist(), index=len(frame) - 1)
        row = frame[frame["month"] == mo].iloc[0]
        ui.table(pd.DataFrame({"model": [theme.MODEL_NAMES[g] for g in (*fv.GROUPS, "rules") if g in frame.columns and pd.notna(row.get(g))],
                               "probability of an elevated month": [f"{row[g]:.1%}" for g in (*fv.GROUPS, "rules") if g in frame.columns and pd.notna(row.get(g))]}))
        st.caption(f"Base rate for this series before the test: {base:.1%}. This month was {'elevated' if row['target'] == 1 else 'not elevated'}.")

# ============================================================================================================================
with tab_pooled:
    pooled = ui.safe(fv.pooled_table, what="the pooled results table")
    if pooled is not None:
        st.markdown(f"Pooled over all test rows ({int(pooled['n'].iloc[0])} series-months, {int(pooled['positives'].iloc[0])} elevated, base rate {pooled['base_rate'].iloc[0]:.3f}). "
                    "Intervals are 95% bootstrap intervals over whole test months (D-22). The dashed line is what a score with no skill would get.")
        metric = st.radio("Metric", ["pr_auc", "roc_auc", "brier"], horizontal=True, format_func={"pr_auc": "PR-AUC", "roc_auc": "ROC-AUC", "brier": "Brier"}.get)
        ui.plot(charts.pooled_metric(pooled, metric, m), key="pooled")
        show = pooled.copy()
        for k in ("pr_auc", "roc_auc", "brier"):
            show[k] = [f"{v:.3f} [{lo:.3f}, {hi:.3f}]" for v, lo, hi in zip(pooled[k], pooled[k + "_lo"], pooled[k + "_hi"])]
        ui.table(show[["model", "group", "n", "positives", "base_rate", "pr_auc", "roc_auc", "brier"]])
        ps = fv.pooled_summary(pooled)
        st.markdown(f"**Every model is only slightly above the base rate** (PR-AUC {ps['pr_lo']:.2f} to {ps['pr_hi']:.2f} against {ps['base_rate']:.2f}) and every interval overlaps every other. "
                    f"The Brier scores ({ps['brier_lo']:.3f} to {ps['brier_hi']:.3f}) are barely better than the no-model base rate ({ps['brier_no_model']:.3f}) and not better than a constant "
                    f"that already knew the test base rate ({ps['brier_constant']:.3f}). The no-model rows (base rate, persistence) are the floor.")
        ui.banner(theme.CAVEAT_HGB)
        ui.source("docs/results/phase3_backtest.md (pooled test results), D-21, D-22, D-26")

# ============================================================================================================================
with tab_paired:
    st.markdown("The comparison that decides the project: **B against A+** (raw counts) and **B against A++** (human-coded shares). B against A alone would prove nothing, because A+ already carries what the counts say.")
    allp = ui.safe(fv.paired_all, what="the paired tests")
    if allp is not None:
        metric = st.radio("Metric", ["brier", "pr_auc"], horizontal=True, format_func={"brier": "Brier (negative = first model better)", "pr_auc": "PR-AUC (positive = first model better)"}.get, key="pair_metric")
        d = allp[allp["metric"] == metric].copy()
        d["name"] = d["comparison"]
        ui.plot(charts.forest(d, "name", m, "Difference with a 95% interval, first model minus second", facet_col="model", zero_label="no difference"), key="paired")
        n0 = int(((allp["lo"] <= 0) & (allp["hi"] >= 0)).sum())
        st.markdown(f"**{n0} of {len(allp)}** paired comparisons (both metrics, both model families, including the context pairs A+ vs A and A++ vs A+) have an interval that contains 0. "
                    "Only a Brier gain larger than about 0.01 (about 5% of 0.18) could have been seen.")
        ui.table(d[["model", "comparison", "metric", "diff", "lo", "hi", "p", "reading"]])
        ui.banner(theme.CAVEAT_NOT_PROOF)
        ui.source("docs/results/phase4_paired_tests.md, D-22, D-23. Primary metric: Brier, chosen before B was run.")

# ============================================================================================================================
with tab_sens:
    st.markdown("**Sensitivity runs** change the target or the setup and ask whether the answer changes.")
    var = ui.safe(fv.sensitivity_variants, what="the sensitivity variants")
    if var is not None:
        ui.table(var[["variant", "what changes", "series", "test rows", "positives", "base rate"]])
        st.caption("The k_sd 1.5 run has 62 elevated months, below the project minimum of 75, so it is a direction check only.")
    sb = ui.safe(fv.sensitivity_b_vs_aplus, what="B vs A+ in every variant")
    if sb is not None:
        metric = st.radio("Metric", ["brier", "pr_auc"], horizontal=True, key="sens_metric")
        d = sb[sb["metric"] == metric].copy()
        d["name"] = d["variant"]
        ui.plot(charts.forest(d, "name", m, "B minus A+ in every variant", facet_col="model", zero_label="no difference"), key="sens")
        changed = sb[sb["vs main"].str.startswith("CHANGED")]
        n_same = int(((sb["lo"] <= 0) & (sb["hi"] >= 0)).sum())
        st.markdown(f"{n_same} of {len(sb)} cells read 'no detectable difference'. Nowhere does B beat A+. "
                    f"The {len(changed)} change goes **against** B (logistic regression with Other included and no weather: B worse than A+). It is one cell among many with no correction for multiple looks, "
                    "so it should not be over-read in either direction.")
        ui.source("docs/results/phase5_sensitivity.md, D-24")
    st.markdown("**Rescue runs (D-39):** fresh ASRS features and a longer test window, added after the main result.")
    ext = ui.safe(fv.extended_b_vs_aplus, what="the extended runs")
    if ext is not None and len(ext):
        info = fv.extended_test_info()
        for variant, text in fv.EXTENDED_VARIANTS.items():
            st.markdown(f"- **{variant}**: {text}. {info.get(variant, '')}.")
        d = ext.copy()
        d["name"] = d["variant"] + " · " + d["comparison"]
        ui.plot(charts.forest(d, "name", m, "Brier difference, B minus the control, in each rescue run", facet_col="model", zero_label="no difference"), key="ext")
        ui.table(ext.drop(columns=["what"]))
        st.caption("Nowcast uses month t-1 ASRS features instead of t-7. Real reports take about 6 months to arrive, so it is an upper bound and **not a forecast anyone could make today**. "
                   "In the nowcast runs B is better than A++ in one Brier cell, but A++ is the weaker control there; against A+ B never wins, and in the nowcast + long run it is slightly worse.")
        ui.source("docs/results/phase3_extended.md, D-39")

# ============================================================================================================================
with tab_expert:
    n_rules = fv.expert_rule_count()
    st.markdown(f"A traditional rule-based baseline: **{n_rules} hand-written IF-THEN rules** on weather and traffic, one small rule set per hazard category. "
                "The rules were written and hashed **before any result was run and are not tuned**. Only two things are fitted: what counts as 'high' (above the region's own 75th percentile) "
                "and the probability attached to each risk level.")
    for cat, rules in fv.expert_rules_plain().items():
        with st.expander(f"{fv.pretty_category(cat)}: {len(rules)} rules"):
            for r in rules:
                st.markdown(f"- IF {r}")
            st.caption("Risk level = number of rules fired: 0 LOW, 1 MEDIUM, 2 or more HIGH.")
    lv = ui.safe(fv.expert_levels, what="the rule-level table")
    if lv is not None:
        base = summ["base_rate"]
        ui.plot(charts.level_bars(lv, base, m), key="levels")
        st.markdown("The elevated rate does **not** rise with the rule level (the levels have no ordering in the data): a higher level does not mean more elevated months.")
    ep = ui.safe(fv.expert_pooled, what="the expert pooled table")
    if ep is not None:
        rows = ep[ep["model"].isin(["expert", "baseline"]) | ((ep["model"].isin(["logreg", "hgb"])) & (ep["group"] == "A"))]
        show = rows.copy()
        for k in ("pr_auc", "roc_auc", "brier"):
            show[k] = [f"{v:.3f} [{lo:.3f}, {hi:.3f}]" for v, lo, hi in zip(rows[k], rows[k + "_lo"], rows[k + "_hi"])]
        ui.table(show[["model", "group", "n", "positives", "base_rate", "pr_auc", "roc_auc", "brier"]])
        er = ep[ep["model"] == "expert"].iloc[0]
        st.markdown(f"**The rules score like the no-model base rate** (PR-AUC {er['pr_auc']:.3f} against {er['base_rate']:.3f}) and are not detectably different from Model A, which has the same information.")
    vsa = ui.safe(fv.expert_vs_a, what="rules against Model A")
    if vsa is not None:
        ui.table(vsa[["model", "comparison", "metric", "diff", "lo", "hi", "p", "reading"]])
    ui.banner("The weather is monthly and one station per region, with no visibility column, so a rule like 'IF visibility is low' could not be written.")
    ui.source("docs/results/phase4_expert_baseline.md, src/ahis/forecasting/expert.py, D-41")

# ============================================================================================================================
with tab_ae:
    st.markdown("An autoencoder's reconstruction error on weather and traffic (an anomaly score) was added as one extra column to A, A+ and B. **It changed nothing detectable.**")
    ae = ui.safe(fv.autoencoder_ablation, what="the autoencoder ablation")
    if ae is not None and len(ae):
        d = ae.copy()
        d["name"] = d["comparison"]
        ui.plot(charts.forest(d, "name", m, "Brier difference, with the score minus without", facet_col="model", zero_label="no difference"), key="ae")
        ex = fv.excluding_zero(ae)
        roc = fv.autoencoder_roc()
        txt = f"{len(ae) - len(ex)} of {len(ae)} Brier ablation intervals include 0."
        if len(ex):
            txt += " The exception" + ("s" if len(ex) > 1 else "") + ": " + "; ".join(f"{r['model']} {r['comparison']} {r['diff']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]" for _, r in ex.iterrows()) +                    (" (a positive Brier difference means slightly worse)" if (ex["diff"] > 0).any() else "") + ". With this many tests that is not a finding."
        if roc is not None:
            txt += f" The score alone ranks elevated test months at ROC-AUC {roc:.3f} (0.5 is no signal)."
        st.markdown(txt)
        ui.source("docs/results/phase4_autoencoder.md, docs/results/phase4_summary.md, D-26")

st.markdown("---")
st.markdown("**Read these limits with every number on this page.** 109 elevated test months (62 at k_sd 1.5). Each region's weather is one station. "
            "Series are only just above the project minimum (16 against 15). Alaskan and Other are left out (D-19). Only 19.4% of reports have a resolved airport. "
            "Report volume dropped from 2020, so counts partly track filing volume. Several comparisons were made with no correction for multiple looks.")
ui.footer()
