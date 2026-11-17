"""AHIS dashboard, page 9: Features and Limits. The 15 features, every known limitation, a searchable decision log and how to reproduce.
The 'Model lab' is a drawing of the from-scratch Transformer; there are no saved weights, so no attention heatmap is promised."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import streamlit as st  # noqa: E402

from ahis.dashboard import charts, features as ft, ui  # noqa: E402

m = ui.setup("Features and Limits", "📋", "What was built, where it lives in this app, what is weak, why each choice was made, and how to reproduce it.")
tab_f, tab_l, tab_d, tab_r, tab_m = st.tabs(["The 15 features", "Known limitations", "Decision log", "Reproduce", "Model lab"])

with tab_f:
    feats = ui.safe(ft.feature_table, what="the feature audit")
    if feats is not None:
        counts = feats["Status"].str.replace("*", "", regex=False).value_counts()
        st.markdown("The 15 features of the project plan, audited against what is built. " + "; ".join(f"{n} {s.lower()}" for s, n in counts.items()) + ".")
        ui.table(feats[["number", "Feature", "Status", "page", "note"]].rename(columns={"number": "#", "page": "where it lives in this app", "note": "note"}))
        for _, r in feats.iterrows():
            with st.expander(f"{r['number']}. {r['Feature']} · {r['Status']}"):
                if r["note"]:
                    ui.banner(r["note"], "info")
                st.markdown(f"**Evidence.** {r['Evidence']}")
                st.markdown(f"**What is missing or weak.** {r['What is missing or weak']}")
                st.caption(f"Lives on: {r['page']}")
        ui.source("docs/FEATURE_AUDIT.md (audited 2026-11-17)")

with tab_l:
    items = ui.safe(ft.limitations, what="the limitations list", default=[])
    if items:
        st.markdown(f"**{len(items)} known limitations.** These change how far each result can be read.")
        q = st.text_input("Filter", placeholder="e.g. weather, graph, assistant")
        for n, title, text in items:
            if q and q.lower() not in text.lower():
                continue
            with st.expander(f"{n}. {title}"):
                st.write(text)
        ui.source("docs/KNOWN_LIMITATIONS.md")

with tab_d:
    log = ui.safe(ft.decisions, what="the decision log")
    if log is not None:
        st.markdown(f"**{len(log)} decisions**, D-1 to {log.iloc[-1]['id']}, each with its date and reason. Search by word (every word must appear).")
        q = st.text_input("Search the decision log", placeholder="e.g. alaskan, leakage, LLM, graph")
        found = ft.search_decisions(log, q)
        st.caption(f"{len(found)} of {len(log)} decisions match.")
        for _, r in found.iterrows():
            with st.expander(f"{r['id']} · {r['title']}" + (f" · {r['date']}" if r["date"] else "")):
                st.markdown(r["text"])
        ui.source("docs/decisions.md")

with tab_r:
    st.markdown("**Commands**")
    for what, cmd in ft.REPRODUCE:
        st.markdown(f"{what}")
        st.code(cmd, language="bash")
    st.markdown("**Data files that are not in git** (gitignored; copy them from the shared Drive or rebuild them):")
    ui.table(ft.not_in_git())
    st.caption(ft.DOWNLOAD_ONCE)
    ui.data_status_panel()
    st.caption("Forecast numbers come from the pinned predictions file and are never regenerated (D-26): gradient-boosting rows differ across machines.")

with tab_m:
    st.markdown("**The from-scratch Transformer reader (D-43)**, written out part by part in `src/ahis/reader/mini_transformer.py`: no pretrained weights, no download. "
                f"Two sizes were trained: small ({ft.MODEL_LAB_SIZES['small']}) and base ({ft.MODEL_LAB_SIZES['base']}).")
    ui.plot(charts.model_lab_diagram(ft.MODEL_LAB_STEPS, m), key="lab")
    ui.banner("This is a drawing of the code. No weights were saved, so there is no attention heatmap and none is promised. "
              "Result: close to DistilBERT, below TF-IDF on micro F1 (Reports and Reader page).", "info")
ui.footer()
