"""Tests for the Phase 7 demo flow (D-36). SYNTHETIC fixtures only; the negative-result step reads the committed Phase 3 write-up."""

import pandas as pd
import pytest

from ahis.assistant import verify
from ahis.assistant.types import Answer, Evidence
from ahis.demo import flow


def _corpus():
    codes = {"1000001": {"contributing_factor": {"Weather", "Aircraft"}, "human_factor": {"Fatigue"}},
             "1000002": {"contributing_factor": {"Weather"}, "human_factor": {"Workload"}},
             "9000003": {"contributing_factor": {"Weather"}, "human_factor": {"Fatigue"}}}
    narr = {"1000001": "x" * 500, "1000002": "y" * 100, "9000003": "z" * 500}
    return verify.Corpus(codes, {a: set() for a in codes}, {a: "2024-01" for a in codes}, narr)


def _labels():
    rows = []
    for acn, split in (("1000001", "test"), ("1000002", "test"), ("9000003", "test")):
        rows.append(dict(acn=acn, month="2024-01", region="Eastern", split=split, axis="contributing_factor", label="Weather", prob=0.9, predicted=1))
        rows.append(dict(acn=acn, month="2024-01", region="Eastern", split=split, axis="human_factor", label="Fatigue", prob=0.8, predicted=1))
    return pd.DataFrame(rows)


def test_pick_report_skips_synthetic_acns_and_short_narratives():
    assert flow.pick_report(_labels(), _corpus()) == "1000001"            # 1000002 is too short, 9000003 is synthetic
    assert flow.pick_report(_labels(), _corpus(), acn="1000002") == "1000002"
    with pytest.raises(ValueError):
        flow.pick_report(_labels(), _corpus(), acn="123")


def test_pick_report_is_deterministic():
    assert flow.pick_report(_labels(), _corpus()) == flow.pick_report(_labels().sample(frac=1, random_state=3), _corpus())


def test_label_comparison_shows_agreement_and_differences():
    text = flow.label_comparison("1000001", _labels(), _corpus())
    assert "reader (TF-IDF, out-of-fold): Weather" in text and "analysts' codes:              Aircraft, Weather" in text
    assert "agree on: Weather; reader only: none; analysts only: Aircraft" in text      # contributing factor
    assert "agree on: Fatigue; reader only: none; analysts only: none" in text           # human factor
    assert "neither is a perfect truth" in text


def test_missing_artifacts_names_each_file_and_its_command(tmp_path):
    msgs = flow.missing_artifacts(tmp_path)
    assert len(msgs) == len(flow.ARTIFACTS) and all("Build it with:" in m for m in msgs)
    assert any("build_graph.py" in m for m in msgs) and any("build_index.py" in m for m in msgs)
    for rel, _, _ in flow.ARTIFACTS:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("x")
    assert flow.missing_artifacts(tmp_path) == []


def test_render_answer_shows_text_citations_and_refusal_reason():
    ok = Answer("hello", [Evidence("report", "claim one", ["1", "2", "3", "4", "5", "6", "7"])])
    txt = flow.render_answer(ok)
    assert "hello" in txt and "[report] claim one  ACNs: 1, 2, 3, 4, 5, 6 ..." in txt
    assert "[refused, reason code: no_path]" in flow.render_answer(Answer("no", [], refused=True, reason="no_path"))


def test_citation_check_reports_counts_and_the_reading_of_not_supported():
    ans = Answer("Reports: ACN 1000001, ACN 1000002", [Evidence("report", "r", ["1000001"], {"label": "Fatigue", "axis": "human_factor"})])
    txt = flow.citation_check(ans, _corpus(), verify.check_answer)
    assert "1 supported" in txt or "supported" in txt.lower()
    assert "does not mean the report is wrong" in txt
    assert "No citations to check" in flow.citation_check(Answer("no", [], refused=True, reason="no_path"), _corpus(), verify.check_answer)


def test_the_negative_result_is_read_from_the_committed_write_up():
    text = flow.negative_result()
    assert "does not predict" in text and "B vs A+" in text and "no detectable difference" in text
    assert "negative result" in text and "phase3_forecast.md" in text
    assert text.count("| B vs A+ |") == 2          # logreg and hgb rows


def _fake_answer(q):
    return Answer(f"answer to: {q}", [Evidence("report", "c", ["1000001"], {"label": "Fatigue", "axis": "human_factor"})])


def test_the_steps_run_in_the_planned_order_and_the_planner_is_optional():
    kw = dict(answer=_fake_answer, corpus=_corpus(), labels=_labels(), check_answer=verify.check_answer)
    keys = [s.key for s in flow.build_steps(**kw)]
    assert keys == ["report", "graph", "forecast", "reports", "refusal", "causal", "check", "negative", "failure"]
    steps = flow.build_steps(**kw, planner_text=lambda: "PLAN")
    assert steps[-1].key == "planner" and steps[-1].run() == "PLAN"
    assert all(s.title and s.notice for s in steps)


def test_each_step_runs_with_fixtures_and_asks_each_question_once():
    asked = []

    def answer(q):
        asked.append(q)
        return _fake_answer(q)

    steps = flow.build_steps(answer=answer, corpus=_corpus(), labels=_labels(), check_answer=verify.check_answer)
    outs = {s.key: s.run() for s in steps}
    assert "Question: " + flow.QUESTIONS["link"] in outs["graph"] and "Report ACN 1000001" in outs["report"]
    assert flow.QUESTIONS["refusal"] in outs["refusal"] and flow.QUESTIONS["ranking"] in outs["refusal"]
    assert "Report answer (step 4):" in outs["check"] and "Graph answer (step 2):" in outs["check"]
    assert len(asked) == len(set(asked))                           # the link and report answers are reused by step 7


def test_the_demo_questions_are_not_causal_claims_except_the_one_that_tests_the_reframing():
    assert "cause" in flow.QUESTIONS["causal"]
    assert all("cause" not in q for k, q in flow.QUESTIONS.items() if k != "causal")
