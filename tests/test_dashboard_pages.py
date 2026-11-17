"""Smoke and rule tests for the Streamlit pages of the final dashboard (docs/DASHBOARD_FINAL_SPEC.md).

Each page must run to the end without an exception. Pages that need data files are skipped when the files are absent (the data is not in git).
The heavy ones (Reader, Assistant, Planner load the analysts' codes or the retrieval index) run only when AHIS_HEAVY_TESTS=1. The rule tests
click through the pages with AppTest and check what the spec requires to be visible.
"""

import os
import re
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HEAVY = os.environ.get("AHIS_HEAVY_TESTS") == "1"
CLEAN, LABELS = "data/interim/asrs_clean.csv", "data/processed/labels/labels_long.csv"
GRAPH, PRED, SHARES = "data/processed/graph/ahis_graph.json", "data/processed/forecast/predictions.csv", "data/processed/labels/region_month_shares.csv"
META, EMB = "data/processed/assistant/meta.csv", "data/processed/assistant/embeddings.npy"

# page -> (files it needs, heavy?)
PAGES = {
    "app/Home.py": ([], False),
    "app/pages/2_Reports_and_Reader.py": ([CLEAN, LABELS], True),
    "app/pages/3_Trends.py": ([CLEAN, LABELS, SHARES], False),
    "app/pages/4_Knowledge_Graph.py": ([GRAPH], False),
    "app/pages/5_Forecast.py": ([PRED], False),
    "app/pages/6_Assistant.py": ([CLEAN, GRAPH, META, EMB, PRED], True),
    "app/pages/7_Evaluation_and_Robustness.py": ([], False),
    "app/pages/8_Planner.py": ([CLEAN, LABELS], True),
    "app/pages/9_Features_and_Limits.py": ([], False),
}
FOOTER = "No LLM and no paid service is used anywhere in this app."


def _run(page: str, timeout: int = 900) -> AppTest:
    needs, heavy = PAGES[page]
    gone = [f for f in needs if not (ROOT / f).exists()]
    if gone:
        pytest.skip(f"missing {gone}")
    if heavy and not HEAVY:
        pytest.skip("heavy page; set AHIS_HEAVY_TESTS=1")
    return AppTest.from_file(str(ROOT / page), default_timeout=timeout).run()


def _text(at: AppTest) -> str:
    return "\n".join(str(m.value) for m in at.markdown) + "\n" + "\n".join(str(c.value) for c in at.caption)


@pytest.mark.parametrize("page", sorted(PAGES))
def test_page_runs_without_an_exception_and_shows_the_footer(page):
    at = _run(page)
    assert not at.exception, [str(e.value) for e in at.exception]
    assert FOOTER in _text(at)


def test_there_are_nine_pages_numbered_without_gaps():
    files = sorted(p.name for p in (ROOT / "app" / "pages").glob("*.py"))
    assert files == sorted(Path(p).name for p in PAGES if "pages/" in p)
    assert [int(f.split("_")[0]) for f in files] == list(range(2, 2 + len(files)))
    assert (ROOT / "app/Home.py").exists() and len(files) + 1 == 9


def test_every_page_sets_up_the_theme_and_ends_with_the_footer_call():
    for page in PAGES:
        src = (ROOT / page).read_text(encoding="utf-8")
        assert "ui.setup(" in src, page
        assert src.rstrip().endswith("ui.footer()"), page


def test_no_page_uses_an_llm_or_a_paid_service():
    for path in list((ROOT / "app").rglob("*.py")) + list((ROOT / "src/ahis/dashboard").glob("*.py")):
        src = path.read_text(encoding="utf-8")
        for bad in ("import anthropic", "from anthropic", "import openai", "langchain", "ANTHROPIC_API_KEY"):
            assert bad not in src, f"{path.name} mentions {bad}"


def test_the_pages_never_show_the_synopsis():
    for page in ("app/pages/2_Reports_and_Reader.py", "app/pages/6_Assistant.py"):
        src = (ROOT / page).read_text(encoding="utf-8")
        assert not re.search(r"\[[\"']synopsis[\"']\]", src), page


def test_home_states_the_negative_result_with_the_not_proof_caveat():
    at = _run("app/Home.py")
    text = _text(at)
    assert "does not predict" in text and "negative result" in text and "Not proof that the text carries no information" in text
    assert "What we tried to rescue the forecast" in "".join(h.value for h in at.subheader)
    assert len(at.get("plotly_chart")) >= 1


def test_forecast_refuses_alaskan_and_other_with_a_reason_and_no_number():
    at = _run("app/pages/5_Forecast.py")
    for name in ("Alaskan", "Other"):
        [s for s in at.selectbox if s.label == "FAA region"][0].select(name).run()
        text = _text(at)
        assert f"No forecast for {name}" in text and "D-19" in text
        assert not at.exception


def test_forecast_page_shows_the_base_rate_caveat_and_the_hgb_warning():
    at = _run("app/pages/5_Forecast.py")
    text = _text(at)
    assert "Read every probability next to its base rate" in text and "Series are never ranked" in text
    assert "does **not** say which series" in text
    at.radio[0].set_value("hgb").run() if any(r.label == "Model family" for r in at.radio) else None
    assert not at.exception and "Gradient-boosting numbers depend on the machine" in _text(at)


def test_graph_page_has_the_association_banner():
    at = _run("app/pages/4_Knowledge_Graph.py")
    assert "Association only, not causation" in _text(at)


def test_trends_page_says_counts_of_filed_reports_not_incidents():
    at = _run("app/pages/3_Trends.py")
    assert "Counts of filed reports, not of incidents" in _text(at)


def test_evaluation_page_shows_the_assistant_score_and_the_citation_wording():
    at = _run("app/pages/7_Evaluation_and_Robustness.py")
    t = _text(at)
    assert "27 of 30" in "".join(str(c.value) for c in at.markdown) and "supported by the analysts' codes" in t


def test_features_page_lists_fifteen_features_the_skipped_one_and_the_limitations():
    at = _run("app/pages/9_Features_and_Limits.py")
    labels = [e.label for e in at.expander]
    assert len([lab for lab in labels if re.match(r"^\d+\. ", lab)]) >= 15 + 20
    assert any(lab.startswith("11. RAG-based AI safety assistant") for lab in labels)
    assert "D-42" in " ".join(str(b.value) for b in at.markdown) + " ".join(str(b.value) for b in at.get("alert") if hasattr(b, "value"))
    assert sum(1 for lab in labels if lab.startswith("D-")) >= 40


def test_theme_toggle_switches_the_stylesheet():
    at = _run("app/Home.py")
    assert "stApp" not in _text(at).split(".block-container")[0]
    [t for t in at.toggle if t.label == "Light theme"][0].set_value(True).run()
    assert "stApp" in _text(at)


def test_a_missing_file_gives_a_message_naming_the_file_and_the_command():
    from ahis.dashboard import status
    what, how = status.info("data/processed/graph/ahis_graph.json")
    assert "graph" in what and "build_graph" in how
    assert "build_index" in status.info("data/processed/assistant/embeddings.npy")[1]
    assert status.missing(["data/processed/does_not_exist.csv"]) == ["data/processed/does_not_exist.csv"]


def test_reader_page_filters_and_shows_both_sets_of_labels():
    at = _run("app/pages/2_Reports_and_Reader.py")
    assert not at.exception
    t = _text(at)
    assert "Analysts' codes" in t and "Reader (out-of-fold)" in t
    [s for s in at.selectbox if s.label == "Split"][0].select("test").run()
    assert not at.exception
    [s for s in at.selectbox if s.label == "Group by"][0].select("Narrative length").run()
    assert not at.exception and "Agreement with the analysts, not fairness to people" in _text(at)


def test_assistant_page_answers_the_example_questions():
    at = _run("app/pages/6_Assistant.py")
    for q in ("How is fatigue associated with workload?",
              "What was the forecast for procedural deviation reports in the Eastern region in March 2025?",
              "What is the forecast for procedural deviations in Alaska in February 2025?"):
        at.session_state["pending_question"] = q
        at.run()
        assert not at.exception, q
    msgs = list(at.chat_message)
    assert len(msgs) == 6
    text = " ".join(str(x.value) for m in msgs for x in m.markdown)
    assert "dropped_region" in text


def test_planner_page_runs_with_the_default_limits_and_shows_the_banner():
    at = _run("app/pages/8_Planner.py")
    assert not at.exception and "Illustrative only" in _text(at) and "Not modelled" in _text(at)
