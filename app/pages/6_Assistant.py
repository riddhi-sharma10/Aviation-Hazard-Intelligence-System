"""AHIS dashboard, page 6: Assistant. Ask a question; answers are fixed templates over retrieved evidence, cited by ACN and graph path, with refusals.
No LLM (D-42). Works offline once the embedding model is cached."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import streamlit as st  # noqa: E402

from ahis.dashboard import assistant as av, charts, theme, ui  # noqa: E402

m = ui.setup("Assistant", "💬", "Ask about reports, how labels are associated, or a forecast. It cites its evidence, and it refuses when it has none.")
ui.guard(["data/interim/asrs_clean.csv", "data/processed/graph/ahis_graph.json", "data/processed/assistant/meta.csv",
          "data/processed/assistant/embeddings.npy", "data/processed/forecast/predictions.csv"])
ui.banner("<b>No LLM and no paid service.</b> " + av.TEMPLATE_NOTE + " A path means association, never cause.", "info")

with st.sidebar:
    st.markdown("### Try a question")
    for group, qs in av.EXAMPLE_GROUPS.items():
        st.caption(group)
        for label, q in qs.items():
            if st.button(label, key=f"ex_{label}", width="stretch"):
                st.session_state["pending_question"] = q
    check_on = st.toggle("Check every citation against the analysts' codes", value=True)
    show_ev = st.toggle("Show the reader's evidence sentence on cited reports", value=False,
                        help="Fits the TF-IDF reader once (about 1 to 3 minutes the first time). The model's own evidence, not human-verified.")
    if st.button("Clear the conversation", width="stretch"):
        st.session_state["history"] = []
        st.rerun()

st.session_state.setdefault("history", [])
try:
    ui.warm_assistant()
except Exception as e:  # missing model weights or file: say what to do, no traceback
    st.error(f"The assistant could not start: {e}")
    st.markdown("The embedding model must be in the local cache. Download it once with the internet on: `HF_HUB_OFFLINE=0 python scripts/ask.py \"test\"`. "
                "See docs/DEMO.md, 'Before you start'.")
    ui.footer()
    st.stop()
corpus = ui.load_corpus() if check_on else None      # loaded up front (about a minute the first time) so the first answer is not slow
finder = None
if show_ev:
    try:
        finder = ui.load_evidence_finder()
    except Exception as e:
        st.error(f"Could not fit the reader for evidence sentences: {e}")


def evidence_sentence(acn: str, label_axes: dict[str, list[str]]) -> list[tuple[str, str, float]]:
    """For a cited report: (label, sentence, support) for the labels the analysts coded on the axes shown, from the reader's evidence finder."""
    clean = ui.load_clean()
    row = clean[clean["acn"].astype(str) == str(acn)]
    if finder is None or row.empty:
        return []
    out = []
    for axis, labs in label_axes.items():
        ax = axis if axis in ("anomaly", "contributing_factor", "human_factor", "primary_problem") else None
        for lab in labs[:3]:
            e = finder.find(row.iloc[0]["narrative"], ax, lab) if ax else None
            if e is not None:
                out.append((lab, e.sentence, e.support))
    return out


def render(item: dict) -> None:
    ans, verdicts = item["answer"], item["verdicts"]
    with st.chat_message("user"):
        st.write(item["question"])
    with st.chat_message("assistant"):
        if ans.refused:
            st.markdown(ui.badge("refused", "bad") + " " + ui.badge(ans.reason or "no reason code", "muted"), unsafe_allow_html=True)
            st.write(ans.text)
            st.caption(av.REFUSAL_MEANING.get(ans.reason, ""))
            return
        st.markdown(ans.text)
        for ev in ans.citations:
            if ev.kind == "report":
                continue
            with st.expander(f"Evidence · {ev.kind.replace('_', ' ')}: {ev.claim}", expanded=True):
                if ev.kind == "graph_path":
                    steps = ev.payload["steps"]
                    names = [steps[0]["from"]] + [s["to"] for s in steps]
                    ui.plot(charts.step_chain(names, [s["cond_prob"] for s in steps], m), key=f"chain_{item['id']}")
                    st.caption(ev.payload["note"])
                elif ev.kind == "forecast":
                    p = ev.payload
                    ui.plot(charts.probability_bars(p["probabilities"], p.get("base_rate_series"), p.get("base_rate_pooled"), m), key=f"fc_{item['id']}")
                    ui.banner(theme.CAVEAT_FORECAST)
                    st.caption(p["caveat"])
        reports = [ev for ev in ans.citations if ev.kind == "report"]
        badges = av.verdict_by_acn(verdicts) if verdicts is not None else {}
        if reports:
            st.markdown(f"**Cited reports ({len(reports)})**")
            for ev in reports[:av.SHOW_REPORT_CARDS]:
                c = av.report_card(ev)
                tag = badges.get(str(c["acn"]))
                head = f"ACN {c['acn']} · similarity {c['similarity']:.2f} · {c['month']} · {c['region']}" + (f" · {av.STATUS_TEXT[tag]}" if tag else "")
                with st.expander(head):
                    if tag:
                        st.markdown(ui.badge(av.STATUS_TEXT[tag], av.STATUS_KIND[tag]), unsafe_allow_html=True)
                    st.write(c["snippet"])
                    for axis, labs in c["analysts"].items():
                        st.markdown(f"{axis.replace('_', ' ')} (analysts): " + ui.chips(labs), unsafe_allow_html=True)
                    for axis, labs in c["reader"].items():
                        st.markdown(f"{axis.replace('_', ' ')} (reader): " + ui.chips(labs), unsafe_allow_html=True)
                    for lab, sent, sup in evidence_sentence(c["acn"], c["analysts"] or c["reader"]):
                        st.markdown(f"*Evidence for {lab}* (support {sup:.2f}): “{sent}”")
        if verdicts is not None:
            summary = av.verdict_summary(verdicts)
            if summary:
                st.markdown("**Citation check** " + " ".join(ui.badge(f"{n} {av.STATUS_TEXT[s]}", k) for s, n, k in summary), unsafe_allow_html=True)
                with st.expander("Each citation checked"):
                    ui.table(av.verdict_frame(verdicts))
                st.markdown(f'<div class="ahis-src">{theme.CAVEAT_CITATION}</div>', unsafe_allow_html=True)


pending = st.session_state.pop("pending_question", None)
typed = st.chat_input("Ask a question, for example: Show me reports where fatigue was a factor.")
question = pending or typed
if question:
    with st.spinner("Searching the reports..."):
        item = av.ask(question, corpus, len(st.session_state["history"]))
    st.session_state["history"].append(item)

if not st.session_state["history"]:
    st.markdown("**What it can answer**")
    st.markdown("- **Report questions**: \"Show me reports about ground excursions.\" Each report is cited by ACN with its similarity.\n"
                "- **Label links**: \"How is fatigue associated with workload?\" An A* path with the supporting reports.\n"
                "- **Forecast rows**: \"What was the forecast for procedural deviation reports in the Eastern region in March 2025?\" Always with its base rate.\n"
                "- **Refusals**: no forecast for Alaska, no ranking of regions, nothing without evidence. A refusal carries a reason code.")
for item in st.session_state["history"]:
    render(item)

with st.expander("Known failures, listed plainly (none was patched after the test)"):
    fails = ui.safe(av.known_failures, what="the failures table")
    if fails is not None:
        ui.table(fails)
        st.markdown("The three that matter: **\"the reason for\"** was not a phrase the router knew, so a causal question about workload was wrongly refused; "
                    "a **submarine** question was answered with seaplane and rough-water reports, because similarity cannot tell a missing topic from a related one; "
                    "and a request for a **pilot's name** was answered with reports (there are no names in the data), because the router has no rule for requests about individuals.")
    st.caption("The same topic-absence failure shows on a dev question and in the demo: a question about a satellite hitting a spacecraft is answered with drone reports. Try it with the button on the left.")
    ui.source("docs/results/phase5_assistant.md")
st.caption("Needs the MiniLM weights cached once, then works offline. " + av.TEMPLATE_NOTE)
ui.footer()
