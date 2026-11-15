"""AHIS dashboard: Assistant. Ask a question; answers are fixed templates over retrieved evidence, cited by ACN and graph path, with refusals."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import streamlit as st  # noqa: E402

from ahis.dashboard import assistant_view as av, charts, eval_view, theme, ui  # noqa: E402

m = ui.setup("Assistant", "💬", "Ask about reports, how labels are associated, or a forecast. It cites its evidence, and it refuses when it has none.")
ui.guard(["data/interim/asrs_clean.csv", "data/processed/graph/ahis_graph.json", "data/processed/assistant/meta.csv",
          "data/processed/assistant/embeddings.npy", "data/processed/forecast/predictions.csv"])
ui.banner("No LLM and no paid service. Answers come from <b>fixed templates</b> over retrieved evidence, so a question outside the kinds below can be "
          "refused. That is the intended behaviour, not a crash. A path means association, never cause.", "info")

with st.sidebar:
    st.markdown("### Try a question")
    for label, q in av.EXAMPLES.items():
        if st.button(label, key=f"ex_{label}", width="stretch"):
            st.session_state["pending_question"] = q
    check_on = st.toggle("Check every citation against the analysts' codes", value=True)
    if st.button("Clear the conversation", width="stretch"):
        st.session_state["history"] = []
        st.rerun()

st.session_state.setdefault("history", [])
try:
    ui.warm_assistant()
except Exception as e:  # missing model weights, missing file: say what to do, do not show a traceback
    st.error(f"The assistant could not start: {e}")
    st.markdown("The embedding model must be in the local cache. Download it once with the internet on: "
                "`HF_HUB_OFFLINE=0 python scripts/ask.py \"test\"`. See docs/DEMO.md, 'Before you start'.")
    st.stop()
corpus = ui.load_corpus() if check_on else None      # loaded up front (about a minute the first time) so the first answer is not slow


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
        if reports:
            st.markdown(f"**Cited reports ({len(reports)})**")
            for ev in reports[:av.SHOW_REPORT_CARDS]:
                p = ev.payload
                with st.expander(f"ACN {ev.acns[0]} · similarity {ev.score:.2f} · {p.get('month', '')} · {p.get('region', '')}"):
                    st.write(p.get("snippet", ""))
                    for axis, labs in (p.get("human_codes") or {}).items():
                        if labs:
                            st.markdown(f"{axis.replace('_', ' ')} (analysts): " + ui.chips(labs), unsafe_allow_html=True)
                    pred = {a: l for a, l in (p.get("predicted_labels") or {}).items() if l}
                    for axis, labs in pred.items():
                        st.markdown(f"{axis.replace('_', ' ')} (reader): " + ui.chips(labs), unsafe_allow_html=True)
        if verdicts is not None:
            summary = av.verdict_summary(verdicts)
            if summary:
                st.markdown("**Citation check** " + " ".join(ui.badge(f"{n} {s.replace('_', ' ')}", k) for s, n, k in summary), unsafe_allow_html=True)
                with st.expander("Each citation checked"):
                    ui.table(av.verdict_frame(verdicts))
                st.caption("'Supported' means the label is in the analysts' codes for that report. 'Not supported' means it is not in the codes; the hand-check found "
                           "the codes miss labels that a reading of the narrative shows, so it does not mean the report is wrong.")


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
                "- **Refusals**: no forecast for Alaska, no ranking of regions, nothing without evidence.")
for item in st.session_state["history"]:
    render(item)

with st.expander("Known failures, listed plainly (none was patched after the test)"):
    try:
        ui.table(eval_view.assistant_failures())
    except Exception:
        st.write("See docs/results/phase5_assistant.md.")
    st.caption("A question about a satellite hitting a spacecraft has no answer in aviation reports, but the assistant returns drone reports because they "
               "are similar enough. Try it with the button on the left.")
