"""AHIS dashboard, page 2: Reports and Reader. The biggest page: the report viewer with evidence quotes, the reader comparison, per-class view,
error analysis, bias by group, the LLM experiment panel and the ceiling caveat."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from ahis.dashboard import charts, mdtables, reader as rd, theme, ui  # noqa: E402

m = ui.setup("Reports and Reader", "📄", "Read a real report, see what the reader and the analysts labelled it, and see how well the reader does.")
tab_view, tab_compare, tab_class, tab_errors, tab_bias, tab_llm = st.tabs(
    ["Report viewer", "Reader comparison", "Per-class view", "Error analysis", "Bias by group", "The LLM experiment"])

# ============================================================================================================================
with tab_view:
    needs = ["data/interim/asrs_clean.csv", "data/processed/labels/labels_long.csv"]
    if ui.soft_guard(needs, "The report viewer"):
        ui.banner("The narrative is shown on its own. The synopsis is never shown or used: it is written by the analysts and gives the codes away. "
                  "The reader's labels are <b>out-of-fold</b>: the reader never saw this report in training (D-17).", "info")
        clean, labels, index = ui.load_clean(), ui.load_labels(), ui.load_report_index()
        c = st.columns(5)
        region = c[0].selectbox("FAA region", ["All regions"] + sorted(index["region"].unique()))
        year = c[1].selectbox("Year", ["All years"] + sorted(index["year"].unique()))
        phase = c[2].selectbox("Flight phase", ["All phases"] + sorted(index["flight_phase"].unique()))
        split = c[3].selectbox("Split", ["All", "test", "val", "train"], help="Test reports (2024 on) were never used to fit or tune the reader.")
        query = c[4].text_input("ACN starts with", placeholder="e.g. 2350")
        found = rd.filter_reports(index, region, year, phase, split, query)
        st.caption(f"{len(found):,} reports match. Region questions rest on the 19.4% of reports with a resolved airport; the others are filed under 'Other'.")
        options = found["acn"].tolist()[:rd.MAX_REPORTS_SHOWN]
        if not options:
            st.info("No report matches these filters.")
        else:
            samples = rd.sample_acns(found, 12)
            pick = st.selectbox("Report (ACN)", options if len(found) <= rd.MAX_REPORTS_SHOWN else (samples or options),
                                help="With more than 200 matches, a reproducible sample is offered; type an ACN prefix to narrow down.")
            row = clean[clean["acn"].astype(str) == pick].iloc[0]
            info = found[found["acn"] == pick].iloc[0]
            analysts = rd.gold_for(row)
            reader_l = rd.reader_labels(labels, pick)
            cmp = rd.compare_labels(reader_l, analysts)

            st.markdown(f"**ACN {pick}** · {info['month']} · {info['region']} · {info['flight_phase']} · split: {info['split']}")
            if "evidence_rows" not in st.session_state:
                st.session_state["evidence_rows"] = {}
            show_ev = st.toggle("Highlight the reader's evidence sentences (fits the reader once, about 1 to 3 minutes the first time)", value=False)
            ev_rows = None
            if show_ev:
                try:
                    finder = ui.load_evidence_finder()
                    ev_rows = rd.evidence_rows(finder, row["narrative"], reader_l, analysts)
                except Exception as e:     # a readable message, not a traceback
                    st.error(f"Could not compute the evidence quotes: {e}")
            body = rd.highlight_html(row["narrative"], ev_rows["sentence"].tolist() if ev_rows is not None and len(ev_rows) else [])
            st.markdown(f'<div class="ahis-narr">{body}</div>', unsafe_allow_html=True)

            st.markdown("#### What was labelled")
            st.caption("Green = the reader and the analysts agree. Amber = only one of them has the label. Neither set is the truth: the analysts' codes are noisy too.")
            for ax in rd.AXES:
                cc = cmp[ax]
                with st.container():
                    st.markdown(f"**{rd.AXIS_NAMES[ax]}**")
                    a, b = st.columns(2)
                    a.markdown("Analysts' codes<br>" + ui.chip_row(cc["agree"], cc["analysts_only"]), unsafe_allow_html=True)
                    b.markdown("Reader (out-of-fold)<br>" + ui.chip_row(cc["agree"], cc["reader_only"]), unsafe_allow_html=True)
            ag = rd.agreement(cmp)
            st.caption("Overlap (Jaccard) of the two sets per axis: " + ", ".join(f"{rd.AXIS_NAMES[a].lower()} {v:.2f}" for a, v in ag.items() if v is not None))
            with st.expander("The reader's probability for every label"):
                axis = st.radio("Axis", rd.AXES, horizontal=True, format_func=rd.AXIS_NAMES.get, key="prob_axis")
                ui.plot(charts.probability_chips(rd.reader_probabilities(labels, pick, axis), analysts[axis], m), key="probs")
                st.caption("Bright bars: labels the reader predicted (probability above its threshold). A blue ring: the analysts coded that label.")

            st.markdown("#### Evidence quotes (D-41)")
            if ev_rows is None:
                st.write("Switch on the toggle above to see, for each label the reader predicted, the sentence that pushed it up the most, with its support score.")
            elif ev_rows.empty:
                st.write("The reader predicted no label with an evidence sentence for this report.")
            else:
                shown = ev_rows.assign(axis=ev_rows["axis"].map(rd.AXIS_NAMES), support=ev_rows["support"].round(2),
                                       verified=ev_rows["verified"].map({True: "yes", False: "no"}),
                                       analysts_coded_it=ev_rows["analysts_coded_it"].map({True: "yes", False: "no"})).drop(columns=["drop"])
                shown.columns = ["axis", "label", "evidence sentence", "support score", "verified (support >= 0.10)", "analysts coded it"]
                ui.table(shown)
                st.caption("**The model's own evidence, not human-verified.** The support score is the model's probability for the label when it reads only that sentence. "
                           "No person has read these quotes. The reader is fitted on the train split, so for a train-split report this is not out-of-fold; "
                           "pick a test-split report for the honest view.")
                for k in rd.evidence_summary().values():
                    st.caption(k)
                ui.source("docs/results/phase4_evidence.md, D-41")

# ============================================================================================================================
with tab_compare:
    st.markdown("Every reader scored on the **500-report eval set** against the analysts' codes, with 95% bootstrap intervals. TF-IDF is the reader used everywhere downstream (D-16).")
    f1 = ui.safe(rd.f1_eval, what="the F1 table")
    if f1 is not None and len(f1):
        c1, c2 = st.columns([1, 2])
        axis = c1.radio("Axis", rd.AXES, format_func=rd.AXIS_NAMES.get, key="cmp_axis")
        metric = c1.radio("Metric", ["micro_f1", "macro_f1"], format_func={"micro_f1": "Micro F1", "macro_f1": "Macro F1"}.get, key="cmp_metric")
        with c2:
            ui.plot(charts.f1_bars(f1, axis, metric, m), key="f1_bars")
        ui.table(rd.comparison_table(axis))
        ui.source("docs/results/phase1_f1_table.md (eval set, 500 reports; 1000 bootstrap resamples)")
        ui.banner("Prevalence is the no-reading baseline. Keyword rules are the expert-style baseline for extraction. <b>No Transformer beat TF-IDF on micro F1</b>: "
                  "the fair DistilBERT run (512 tokens, 4 epochs, best epoch on validation, D-38) changed almost nothing against the first run, and the explicit small "
                  "Transformer written from scratch (D-43) is close to DistilBERT, so pretraining helped little. One run and one seed each.", "info")
        st.markdown("#### Paired tests against TF-IDF and between the Transformers")
        pt = ui.safe(rd.paired_tests, what="the paired tests")
        if pt is not None and len(pt):
            pairs = list(dict.fromkeys(pt["pair"]))
            which = st.selectbox("Pair (first minus second)", pairs)
            sel = pt[pt["pair"] == which]
            st.caption("A negative difference means the first reader is worse. An interval that excludes 0 (small p) is a difference we can detect.")
            ui.table(pd.DataFrame({"axis": sel["axis"], "micro F1 difference": [f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]" for d, lo, hi in zip(sel["micro_diff"], sel["micro_lo"], sel["micro_hi"])],
                                   "p": sel["micro_p"], "macro F1 difference": [f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]" for d, lo, hi in zip(sel["macro_diff"], sel["macro_lo"], sel["macro_hi"])],
                                   "p (macro)": sel["macro_p"]}))
            ui.source("docs/results/phase1_f1_table.md, 'Paired bootstrap' tables")
        st.markdown("#### LLM prompt styles (dev set only)")
        dev = ui.safe(rd.f1_dev_llm, what="the dev F1 table")
        if dev is not None and len(dev):
            ui.banner("<b>Dev set only: 200 reports from 2023.</b> The LLM was never run on the eval set, so these rows are not comparable to the table above. "
                      "TF-IDF is shown on the same 200 reports.", "caution")
            ax2 = st.radio("Axis (dev)", rd.AXES, format_func=rd.AXIS_NAMES.get, horizontal=True, key="dev_axis")
            d = dev[dev["axis"] == ax2]
            ui.table(pd.DataFrame({"system": d["system_name"], "micro F1": [f"{v:.3f} [{lo:.3f}, {hi:.3f}]" for v, lo, hi in zip(d["micro_f1"], d["micro_lo"], d["micro_hi"])],
                                   "macro F1": [f"{v:.3f} [{lo:.3f}, {hi:.3f}]" for v, lo, hi in zip(d["macro_f1"], d["macro_lo"], d["macro_hi"])]}))
            ui.source("docs/results/phase1_dev_f1_table.md (dev set, 200 reports)")

# ============================================================================================================================
with tab_class:
    pc = ui.safe(rd.per_class, what="the per-class table")
    if pc is not None and len(pc):
        st.markdown("F1 per label for **the chosen reader (TF-IDF + logistic regression)** on the 500-report eval set, with the number of reports the analysts coded with that label.")
        axis = st.radio("Axis", rd.AXES, horizontal=True, format_func=rd.AXIS_NAMES.get, key="pc_axis")
        ui.plot(charts.per_class_bars(pc, axis, m), key="pc_bars")
        ui.table(pc[pc["axis"] == axis].drop(columns="axis").sort_values("support", ascending=False))
        st.caption("Rare labels have few reports, so their F1 is noisy. Macro F1 averages over labels, so it is the number that rare labels pull down.")
        ui.source("docs/results/phase1_f1_table.md, 'Per-class: tfidf_logreg'")

# ============================================================================================================================
with tab_errors:
    st.markdown("Why the reader is wrong, from the counts over 200 dev reports and a hand-read sample of 50 mistaken reports (dev only; the eval set was not inspected).")
    ec = ui.safe(rd.error_counts, what="the error counts")
    if ec is not None:
        ui.table(ec)
        st.caption("TP = right label, FP = predicted but not in the analysts' codes, FN = in the analysts' codes but missed.")
    causes = ui.safe(rd.error_causes, what="the causes of mistakes", default=[])
    for n, text in causes:
        title, _, rest = text.partition(". ")
        with st.expander(f"{n}. {title}"):
            st.write(rest)
    ui.source("docs/results/phase1_error_analysis.md")
    ui.banner("<b>Ceiling caveat.</b> Whether two analysts agree with each other was never measured: it needs two people, and it is an optional item in the Phase 1 checklist. "
              "The analysts' codes are noisy, so F1 against them cannot reach 1.0 and we cannot state where the ceiling is. Causes 2 to 4 are not fixable by a better model alone.")

# ============================================================================================================================
with tab_bias:
    ui.banner(theme.CAVEAT_READER_BIAS)
    st.markdown("Does the reader agree with the analysts equally well for every kind of report? **14,045 reports of the 2024-01 to 2026-05 test split**, labelled out-of-fold, scored against the analysts' codes.")
    gaps = ui.safe(rd.headline_gaps, what="the headline gaps", default=[])
    if gaps:
        cols = st.columns(len(gaps))
        for c, g in zip(cols, gaps):
            with c:
                ui.card("Material gap", f"{g['group']:.3f} vs {g['versus']:.3f}", f"{g['what']}, against {g['versus_name']}")
    dim = st.selectbox("Group by", list(rd.DIMENSIONS))
    tab = ui.safe(rd.subgroup_table, dim, what="the group table")
    over = ui.safe(rd.overall_f1, what="the overall F1", default={})
    if tab is not None and len(tab):
        axis = st.radio("Axis", rd.AXES, horizontal=True, format_func=rd.AXIS_NAMES.get, key="bias_axis")
        ui.plot(charts.group_f1(tab, axis, over.get(axis), m), key="bias_plot")
        t = tab[tab["axis"] == axis]
        ui.table(pd.DataFrame({"group": t["group"], "reports": t["n"], "micro F1": [f"{a:.3f} [{lo:.3f}, {hi:.3f}]" for a, lo, hi in zip(t["f1"], t["lo"], t["hi"])],
                               "gap to all other reports": t["gap"].map(lambda x: f"{x:+.3f}"), "flag": t["flag"].replace("", "-")}))
        st.caption("A group is flagged 'lower' or 'higher' only if its gap interval excludes 0 and it has at least 100 reports (diamonds on the chart). "
                   "With thousands of reports even a 0.01 gap is statistically clear, so the material gaps below also need a size of at least 0.05. With this many groups some flags are chance.")
    with st.expander("All material gaps (flagged and at least 0.05 in size)"):
        mg = ui.safe(rd.material_gaps, what="the material gaps")
        if mg is not None:
            ui.table(mg)
    ui.source("docs/results/phase4_subgroups.md, D-41")

# ============================================================================================================================
with tab_llm:
    st.markdown("The LLM was tested **once**, on the 200 dev reports, and is not used anywhere in this app or for bulk labelling (D-15).")
    sec = ui.safe(rd.llm_writeup_sections, what="the LLM write-up", default={})
    for k in ("Setup", "Result", "Why"):
        if k in sec:
            st.markdown(f"**{k}.** {sec[k]}")
    dev = ui.safe(rd.f1_dev_llm, what="the dev F1 table")
    if dev is not None and len(dev):
        piv = dev.assign(cell=[f"{v:.3f}" for v in dev["micro_f1"]]).pivot(index="system_name", columns="axis", values="cell")
        piv = piv[[a for a in rd.AXES if a in piv.columns]]
        st.markdown("**Micro F1 on the dev set**, three prompt styles with and without the verification pass, and TF-IDF on the same reports:")
        ui.table(piv.reset_index().rename(columns={"system_name": "system"}))
        ui.source("docs/results/phase1_dev_f1_table.md; docs/results/phase1_llm_writeup.md")
    ui.banner("<b>Dev only.</b> The LLM was not run on the 500-report eval set or at scale. A second prompt (v2, written after looking at the dev errors) was never a fair test and is not "
              "shown as a result. No further LLM runs are planned (D-15).")
    if "Limits to state plainly" in sec:
        with st.expander("Limits, stated plainly"):
            st.write(sec["Limits to state plainly"])

ui.footer()
