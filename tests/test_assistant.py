"""Phase 5 (Mehak): types, graph evidence, router and answer builder.

Tiny hand-made graphs and fixtures only (synthetic, from tests/assistant_fixtures.py): these check the code, not any result.
The router test also reads the DEV questions (never the test questions) and checks that each is routed as its tag says.
"""

import re
from pathlib import Path

import networkx as nx
import pytest
import yaml

from assistant_fixtures import fake_providers, forecast_evidence, graph_evidence_fixture, report_hits
from ahis.assistant import compose, graph_evidence, router
from ahis.assistant.types import REFUSAL_REASONS, Answer, Evidence
from ahis.graph import search

ROOT = Path(__file__).resolve().parents[1]


# ---- types -------------------------------------------------------------------------------------------------------------------

def test_evidence_rejects_bad_kind_and_coerces_acns_to_strings():
    with pytest.raises(ValueError):
        Evidence(kind="guess", claim="x")
    assert Evidence(kind="report", claim="x", acns=[123, "456"]).acns == ["123", "456"]


# ---- graph evidence (tiny graph) ---------------------------------------------------------------------------------------------

def tiny_graph():
    G = nx.DiGraph()
    for n, axis, lab in [("anomaly:A", "anomaly", "A"), ("human_factor:B", "human_factor", "B"), ("anomaly:C", "anomaly", "C"),
                         ("anomaly:Lonely", "anomaly", "Lonely"), ("hazard:H", "hazard", "H")]:
        G.add_node(n, axis=axis, label=lab)
    for u, v, p in [("anomaly:A", "human_factor:B", 0.5), ("human_factor:B", "anomaly:C", 0.4), ("anomaly:C", "hazard:H", 0.3)]:
        G.add_edge(u, v, cost=-__import__("math").log(p), confidence=p, cond_prob=p, n_acns=30, acns=[9001, 9002])
    return G


def test_link_returns_known_path_with_acns_and_note():
    ev = graph_evidence.link("A", "C", G=tiny_graph())
    assert ev.kind == "graph_path" and ev.payload["path_nodes"] == ["anomaly:A", "human_factor:B", "anomaly:C"]
    assert [s["to"] for s in ev.payload["steps"]] == ["B", "C"]
    assert ev.payload["steps"][0]["source"] == "anomaly:A" and ev.payload["steps"][0]["target"] == "human_factor:B"
    assert ev.acns == ["9001", "9002"] and all(isinstance(a, str) for a in ev.acns)
    assert ev.payload["note"] == search.ASSOCIATION_NOTE


def test_link_none_for_missing_node_same_node_or_no_path():
    G = tiny_graph()
    assert graph_evidence.link("A", "No Such Label", G=G) is None
    assert graph_evidence.link("A", "A", G=G) is None
    assert graph_evidence.link("A", "Lonely", G=G) is None          # isolated node
    assert graph_evidence.link("C", "A", G=G) is None               # edges are directed


def test_link_flags_gold_hazard_nodes():
    ev = graph_evidence.link("A", "H", G=tiny_graph())
    assert ev.payload["hazard_nodes_gold"] == ["hazard:H"]


# ---- router: parts -----------------------------------------------------------------------------------------------------------

def test_find_month_formats():
    assert router.find_month("in March 2025") == "2025-03"
    assert router.find_month("for 2024-11") == "2024-11"
    assert router.find_month("sep 2024") == "2024-09"
    assert router.find_month("no date here") == ""


def test_find_labels_longest_first_and_in_order():
    got = router.find_labels("Is weather linked to altitude deviations?")
    assert got == [("contributing_factor", "Weather"), ("anomaly", "Deviation - Altitude")]
    # "Aircraft Equipment" must not also match the shorter "Aircraft"
    assert router.find_labels("aircraft equipment problems") == [("anomaly", "Aircraft Equipment")]
    assert router.find_labels("each other") == []        # the generic label "Other" is not matched by its bare name


def test_phrase_table_has_no_clashes():
    assert router._phrase_table()   # raises ValueError if two labels share a phrase


# ---- router: refusals and routes ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("q,reason", [
    ("Which series has the strongest forecast?", "ranking_request"),
    ("What is the best region for predictions?", "ranking_request"),
    ("What is the weather in Denver right now?", "out_of_scope"),
    ("Should I file a report with my airline first?", "out_of_scope"),
    ("Is fatigue linked to the forecast for Eastern procedural deviation in March 2025?", "out_of_scope"),
    ("How is hydraulic leakage linked to bird migration?", "unknown_label"),
    ("Forecast for Eastern procedural deviation in 2025-03 and Alaska", "dropped_region"),
    ("Forecast for Alaska altitude deviations in January 2025", "dropped_region"),
    ("Forecast for Eastern procedural deviation in June 2023", "month_out_of_range"),
    ("Forecast for Eastern procedural deviation in July 2027", "future_month"),
    ("Forecast for Eastern equipment problems in March 2025", "series_not_viable"),
    ("Forecast for Eastern procedural deviation", "unclear_forecast"),
])
def test_router_refusals(q, reason):
    r = router.route(q)
    assert r.kind == "refuse" and r.reason == reason, (q, r)


def test_router_routes_and_reframe():
    r = router.route("Does staffing cause workload problems?")
    assert r.kind == "link" and r.reframe and r.source == "contributing_factor:Staffing" and r.target == "human_factor:Workload"
    assert router.route("How is fatigue associated with workload?").reframe is False
    r = router.route("What do pilots report about ATC issues in the Western-Pacific region?")
    assert r.kind == "report" and r.label == "anomaly:ATC Issue" and r.region == "Western-Pacific"
    r = router.route("Forecast for Southwest procedural deviations in 2025-03")
    assert (r.kind, r.region, r.category, r.month) == ("forecast", "Southwest", "procedural_deviation", "2025-03")
    r = router.route("Which reports are associated with fatigue?")          # one label plus a report word: a lookup, not a link
    assert r.kind == "report" and r.label == "human_factor:Fatigue"


def test_router_matches_every_dev_question_tag():
    qs = yaml.safe_load((ROOT / "configs/assistant_questions/dev.yaml").read_text(encoding="utf-8"))["questions"]
    assert len(qs) == 20
    for q in qs:
        r = router.route(q["question"])
        if q["refuse_reason"] in ("no_evidence", "no_path"):      # decided later, by retrieval or the graph
            assert r.kind == q["type"], q["id"]
        elif q["expected"] == "refuse":
            assert r.kind == "refuse" and r.reason == q["refuse_reason"], q["id"]
        else:
            assert r.kind == q["type"], q["id"]
            assert r.reframe == q["must_reframe"], q["id"]


# ---- compose -----------------------------------------------------------------------------------------------------------------

def _all_answers():
    P = fake_providers()
    return [
        compose.answer("Show me reports where fatigue was a factor in the Eastern region.", **P),
        compose.answer("How is fatigue associated with workload?", **P),
        compose.answer("Does staffing cause workload problems?", **P),
        compose.answer("What was the forecast for procedural deviation in the Eastern region in March 2025?", **P),
        compose.answer("Which series has the strongest forecast?", **P),
        compose.answer("What is the weather at Chicago right now?", **P),
        compose.answer("How is a logbook entry problem linked to fatigue?", **fake_providers(link_result=None)),
        compose.answer("Show me reports about a satellite colliding", **fake_providers(enough=False)),
    ]


def test_every_answer_has_a_citation_or_is_refused_and_has_a_reason():
    for a in _all_answers():
        assert isinstance(a, Answer)
        if a.refused:
            assert a.reason in REFUSAL_REASONS and a.citations == [] and a.text
        else:
            assert a.citations and a.reason == ""


def test_the_word_causes_never_appears_in_any_answer():
    for a in _all_answers():
        assert not re.search(r"\bcauses?\b|\bcaused\b", a.text.lower()), a.text


def test_report_answer_cites_acns_and_notes_region_subset():
    a = compose.answer("Show me reports where fatigue was a factor in the Eastern region.", **fake_providers())
    assert not a.refused and "ACN 90000" in a.text and "resolved airport" in a.text and len(a.citations) == 3


def test_link_answer_uses_association_wording_and_reframes_cause_question():
    a = compose.answer("Does staffing cause workload problems?", **fake_providers())
    assert "associated with" in a.text and "not proof of causation" in a.text and "cannot show that one of these leads" in a.text
    plain = compose.answer("How is fatigue associated with workload?", **fake_providers())
    assert "cannot show" not in plain.text and "50%" in plain.text and "ACN 90001" in plain.text


def test_forecast_answer_always_shows_base_rate_and_caveat():
    a = compose.answer("What was the forecast for procedural deviation in the Eastern region in March 2025?", **fake_providers())
    assert not a.refused and "base rate" in a.text and "20%" in a.text and "24%" in a.text and "weak" in a.text and "elevated" in a.text


def test_forecast_row_missing_its_base_rate_is_not_shown():
    ev = forecast_evidence()
    ev.payload.pop("base_rate_series"), ev.payload.pop("base_rate_pooled")
    a = compose.answer("Forecast for Eastern procedural deviation in March 2025", **fake_providers(forecast=ev))
    assert a.refused and a.reason == "no_evidence"


def test_lookup_none_is_refused_with_the_reason_from_explain_none():
    a = compose.answer("Forecast for Southwest airspace conflict in January 2024", **fake_providers(forecast=None))
    assert a.refused and a.reason == "series_month_not_covered" and "fixture" in a.text


def test_no_path_and_no_evidence_refusals():
    a = compose.answer("How is a logbook entry problem linked to fatigue?", **fake_providers(link_result=None))
    assert a.refused and a.reason == "no_path"
    b = compose.answer("Show me reports about a satellite colliding with a spacecraft.", **fake_providers(enough=False))
    assert b.refused and b.reason == "no_evidence" and "threshold" in b.text


def test_missing_provider_gives_a_clear_error():
    with pytest.raises(RuntimeError, match="not available yet"):
        compose._need(None, "retrieval.search")


def test_as_evidence_converts_a_retrieval_hit_and_passes_evidence_through():
    from ahis.assistant.retrieval import ReportHit
    hit = ReportHit(acn=900123, score=0.61, month="2025-03", region="Eastern", split="test", snippet="Synthetic snippet.",
                    human_codes={"human_factor": ["Fatigue"]}, predicted_labels={"human_factor": ["Fatigue"]})
    ev = compose.as_evidence(hit, "human_factor", "Fatigue")
    assert ev.kind == "report" and ev.acns == ["900123"] and ev.score == 0.61
    assert ev.payload["label"] == "Fatigue" and ev.payload["snippet"] == "Synthetic snippet." and ev.payload["human_codes"]
    assert compose.as_evidence(ev) is ev


def test_report_answer_accepts_raw_retrieval_hits_and_passes_them_to_enough_evidence():
    from ahis.assistant.retrieval import ReportHit
    raw = [ReportHit(acn=f"9001{i}", score=0.7, month="2025-03", region="Eastern", split="test", snippet=f"Synthetic {i}.") for i in range(3)]
    seen = {}
    P = fake_providers()
    P["search"] = lambda q, k=10, region=None, label=None: raw
    P["enough_evidence"] = lambda h: (seen.setdefault("types", {type(x).__name__ for x in h}) or True, "")
    a = compose.answer("Show me reports where fatigue was a factor", **P)
    assert not a.refused and seen["types"] == {"ReportHit"} and [e.acns[0] for e in a.citations] == ["90010", "90011", "90012"]
    assert all(e.kind == "report" and e.payload["label"] == "Fatigue" for e in a.citations)


def test_report_with_label_runs_similarity_rule_on_region_only_hits_then_counts_labelled_reports():
    """D-32: a label filter lowers the best scores (smaller pool), so the similarity rule must see the unlabelled hits (D04)."""
    strong = report_hits(5)
    weak = report_hits(5)
    for e in weak:
        e.score = 0.25
    calls = []

    def search(q, k=10, region=None, label=None):
        calls.append((region, label))
        return weak if label else strong

    P = fake_providers()
    P["search"] = search
    P["enough_evidence"] = lambda h: (all(e.score >= 0.30 for e in h), "similarity below threshold (fixture)")
    a = compose.answer("Are there reports of ground incursions in the Eastern region?", **P)
    assert not a.refused and len(a.citations) == 5
    assert calls == [("Eastern", None), ("Eastern", "Ground Incursion")]
    assert all(e.score == 0.25 for e in a.citations)            # the cited reports are the label-filtered ones


def test_report_with_label_refused_when_too_few_reports_carry_the_label():
    P = fake_providers()
    P["search"] = lambda q, k=10, region=None, label=None: report_hits(5) if label is None else report_hits(1)
    a = compose.answer("Are there reports of ground incursions in the Eastern region?", **P)
    assert a.refused and a.reason == "no_evidence" and "1 report(s) carry the label Ground Incursion in this region" in a.text


def test_report_without_label_is_unchanged_single_search():
    calls = []
    P = fake_providers()
    P["search"] = lambda q, k=10, region=None, label=None: (calls.append(label), report_hits(3))[1]
    compose.answer("Show me reports about a bird strike", **P)
    assert len(calls) == 1
