"""Workbench: monitor, graph service, analysis, chat. Synthetic data, for testing code only (ACNs start with 9)."""

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from assistant_fixtures import fake_providers, forecast_evidence, graph_evidence_fixture, report_hits
from test_evidence import LABELS, _model
from ahis.assistant.retrieval import ReportHit
from ahis.reader.data import AXES
from ahis.workbench import chat as chat_mod
from ahis.workbench import graph_service, monitor, reader_model, store
from ahis.workbench.analyze import Analyzer


# ---- monitor --------------------------------------------------------------------------------------------------------------------
def _series_table():
    months = pd.period_range("2018-01", "2026-05", freq="M")
    rows = []
    rng = np.random.default_rng(1)
    for region, cat, viable in (("East", "procedural_deviation", 1), ("East", "runway_ground_safety", 0)):
        counts = pd.Series(rng.poisson(5, len(months)).astype(float), index=months)
        counts.iloc[-9] = 30                                                      # a spike in a complete month (2025-09)
        roll = counts.rolling(12, min_periods=12)
        mean, sd = roll.mean().shift(1), roll.std(ddof=1).shift(1)
        up = mean + sd
        for m, c, mu, s, u in zip(months.astype(str), counts, mean, sd, up):
            rows.append({"region": region, "category": cat, "month": m, "count": c, "baseline_mean": mu, "baseline_sd": s, "upper": u,
                         "elevated": np.nan if pd.isna(mu) else float(c > u), "viable": viable, "wx_days_snow": 2.0, "bts_n_flights": 68741.0, "ae_score": 0.4})
    return pd.DataFrame(rows)


def _preds():
    rows = []
    for m in pd.period_range("2024-01", "2026-05", freq="M").astype(str):
        for model in ("logreg", "hgb"):
            rows.append({"region": "East", "category": "procedural_deviation", "month": m, "target": int(m == "2025-09"), "prob": .3, "model": model, "group": "A+"})
            rows.append({"region": "East", "category": "procedural_deviation", "month": m, "target": int(m == "2025-09"), "prob": .9, "model": model, "group": "B"})
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def mon():
    return monitor.Monitor(_series_table(), _preds(), None, filing_lag=6)


def test_monitor_marks_months_inside_the_filing_lag(mon):
    assert mon.last_month == "2026-05" and mon.complete_through == "2025-11"
    d = mon.detail("East", "procedural_deviation")
    flags = {m["month"]: m["partial"] for m in d["months"]}
    assert flags["2025-11"] is False and flags["2025-12"] is True and flags["2026-05"] is True


def test_monitor_overview_is_alphabetical_and_splits_thin_series(mon):
    o = mon.overview()
    assert [s["category"] for s in o["series"]] == ["procedural_deviation", "runway_ground_safety"] and [s["viable"] for s in o["series"]] == [True, False]
    assert o["month"] == "2025-11" and "alphabetical" in o["note"] and len(o["series"][0]["spark"]) == 36
    spiked = mon.overview("2025-09")
    assert spiked["series"][0]["elevated"] is True and spiked["n_flagged"] >= 1


def test_monitor_detail_attaches_forecast_outcome_and_base_rate(mon):
    d = mon.detail("East", "procedural_deviation")
    m = {x["month"]: x for x in d["months"]}["2025-09"]
    assert m["forecast"] == {"logistic regression": .3, "gradient boosting": .3} and m["actual"] == 1 and m["elevated"] is True      # control A+ only, never model B
    assert all(v < .5 for x in d["months"] if x["forecast"] for v in x["forecast"].values())                                       # the .9 rows of group B never appear
    assert 0 <= d["base_rate"] <= 1 and d["forecast_months"] == ("2024-01", "2026-05") and d["forecast_n"] == 29 + 0 or d["forecast_n"] > 20
    assert "chance" in d["note"] and d["caveat"] and d["months"][0]["baseline_mean"] is None
    assert d["months"][0]["context"]["bts_n_flights"] == 68741.0


def test_monitor_thin_series_has_no_forecast_and_unknown_series_raises(mon):
    assert mon.detail("East", "runway_ground_safety")["forecast_n"] == 0
    with pytest.raises(KeyError):
        mon.detail("East", "nothing")


def test_monitor_trend_is_descriptive_and_needs_history():
    s = _series_table()
    s.loc[(s.region == "East") & (s.category == "procedural_deviation") & (s.month >= "2024-12") & (s.month <= "2025-11"), "count"] = 50.0
    t = monitor.Monitor(s, None, None).trend(s[(s.region == "East") & (s.category == "procedural_deviation")].sort_values("month"))
    assert t["direction"] == "up" and t["ratio"] > 2
    assert monitor.Monitor(s.head(10), None, None).trend(s.head(10))["direction"] == "unknown"


def test_json_numbers_never_nan():
    assert monitor._num(float("nan")) is None and monitor._num(float("inf")) is None and monitor._num("x") is None and monitor._num(2) == 2.0


# ---- graph service --------------------------------------------------------------------------------------------------------------
def _graph():
    G = nx.DiGraph()
    for nid, axis in (("human_factor:Fatigue", "human_factor"), ("human_factor:Workload", "human_factor"), ("contributing_factor:Weather", "contributing_factor"),
                      ("hazard:procedural_deviation", "hazard"), ("human_factor:Isolated", "human_factor")):
        G.add_node(nid, label=nid.split(":")[1], axis=axis)
    for u, v, p in (("human_factor:Fatigue", "human_factor:Workload", .6), ("human_factor:Workload", "hazard:procedural_deviation", .3),
                    ("contributing_factor:Weather", "human_factor:Workload", .2), ("human_factor:Fatigue", "hazard:procedural_deviation", .05)):
        G.add_edge(u, v, cost=float(-np.log(p)), confidence=p, cond_prob=p, n_acns=25, acns=["90001", "90002"], lift=2.0)
    return G


def test_graph_path_and_note():
    g = graph_service.GraphService(_graph())
    r = g.path("Fatigue", "procedural_deviation") if False else g.path("human_factor:Fatigue", "hazard:procedural_deviation")
    assert r["found"] and [n["label"] for n in r["nodes"]] and r["edges"][0]["acns"] == ["90001", "90002"] and "not proof of causation" in r["note"]
    assert g.path("human_factor:Fatigue", "human_factor:Fatigue") is None and g.path("human_factor:Isolated", "human_factor:Fatigue") is None


def test_graph_compare_runs_all_four_and_agrees_on_cost():
    g = graph_service.GraphService(_graph())
    r = g.compare("human_factor:Fatigue", "hazard:procedural_deviation")
    assert [x["algorithm"] for x in r["runs"]] == ["BFS", "Dijkstra", "A* (minimum in-edge)", "A* (landmarks)"] and r["same_cost_for_cost_based_searches"]
    bfs, dij = r["runs"][0], r["runs"][1]
    assert bfs["hops"] <= dij["hops"] and dij["cost"] <= bfs["cost"] + 1e-9          # BFS minimises hops, Dijkstra minimises cost


def test_graph_neighbours_subgraph_and_related():
    g = graph_service.GraphService(_graph())
    n = g.neighbours("human_factor:Fatigue")
    assert [e["to"] for e in n["edges"]] == ["Workload", "procedural_deviation"] and n["total"] == 2
    assert {x["to"] for x in g.neighbours("human_factor:Workload", "in")["edges"]} == {"Workload"} and len(g.neighbours("human_factor:Workload", "in")["edges"]) == 2
    s = g.subgraph("human_factor:Workload")
    assert s["centre"]["label"] == "Workload" and len(s["nodes"]) == 4
    rel = g.related_to_labels([("human_factor", "Fatigue"), ("human_factor", "Nonexistent")])
    assert len(rel) == 1 and rel[0]["from"]["label"] == "Fatigue"
    assert g.nodes()[0]["axis"] <= g.nodes()[-1]["axis"]


# ---- analysis -------------------------------------------------------------------------------------------------------------------
class _Encoder:
    def __call__(self, texts):
        return np.ones((len(texts), 3), dtype=np.float32) / np.sqrt(3)


class _Index:
    def search_vector(self, q, k=10, region=None, months=None, label=None, label_source="human", hazard=None):
        return [ReportHit(acn="9000" + str(i), score=.9 - .1 * i, month="2024-01", region=region or "East", split="test", snippet="snippet",
                          human_codes={"anomaly": ["fire"]}, predicted_labels={}, hazard_categories=["procedural_deviation"]) for i in range(min(k, 3))]


@pytest.fixture(scope="module")
def analyzer():
    model, _ = _model()
    return Analyzer(reader_model.Reader(model), _Index(), _Encoder(), graph=None)


FIRE_TEXT = "we flew the usual route today. crew saw flames near the engine and smoke. the passengers were seated and calm. " * 3


def test_analyze_returns_labels_evidence_and_similar(analyzer):
    r = analyzer.analyze(FIRE_TEXT, region="East", k=2)
    assert set(r["labels"]) == set(AXES) and len(r["similar"]) == 2 and r["similar"][0]["region"] == "East"
    fire = next(x for x in r["labels"]["anomaly"] if x["label"] == "fire")
    assert fire["predicted"] and fire["evidence"]["verified"] and "flames" in fire["evidence"]["sentence"] and FIRE_TEXT[fire["evidence"]["start"]:fire["evidence"]["end"]] == fire["evidence"]["sentence"]
    assert "starting point" in r["note"] and r["warnings"] == []


def test_analyze_warns_on_short_and_rejects_empty(analyzer):
    assert "Only" in analyzer.analyze("crew saw flames and smoke.")["warnings"][0]
    with pytest.raises(ValueError):
        analyzer.analyze("   ")


def test_stability_reports_each_edit_and_never_invents_labels(analyzer):
    s = analyzer.stability(FIRE_TEXT)
    assert set(s["variants"]) == {"reword", "entities", "typos", "all"} and set(s["stable"]) == set(AXES)
    for v in s["variants"].values():
        for ax in AXES:
            x = v["axes"][ax]
            assert x["changed"] == bool(x["lost"] or x["gained"]) and set(x["lost"]) <= set(LABELS[ax]) and set(x["gained"]) <= set(LABELS[ax])
    with pytest.raises(ValueError):
        analyzer.stability("")


def test_reader_save_and_load_roundtrip(tmp_path):
    model, _ = _model()
    reader_model.save_reader(model, {"n_train": 120}, tmp_path / "r.joblib")
    r = reader_model.load_reader(tmp_path / "r.joblib")
    assert r.info["n_train"] == 120 and r.predicted_sets([FIRE_TEXT])[0]["anomaly"] == model.predict([FIRE_TEXT])[0]["anomaly"]
    with pytest.raises(FileNotFoundError, match="build_workbench"):
        reader_model.load_reader(tmp_path / "missing.joblib")


# ---- chat -----------------------------------------------------------------------------------------------------------------------
def _chat(tmp_path=None, with_store=False):
    st = None
    if with_store:
        clean = pd.DataFrame({"acn": ["90000", "90001", "90002"], "month": ["2024-01"] * 3, "airport": ["ORD"] * 3, "airport_resolved": [True] * 3,
                              "flight_phase": [""] * 3, "narrative": ["narrative one", "narrative two", "narrative three"]})
        meta = pd.DataFrame({"acn": ["90000", "90001", "90002"], "region": ["Great Lakes"] * 3, "human_codes": ['{"human_factor": ["Fatigue"]}', '{"human_factor": ["Fatigue"]}', '{}'],
                             "predicted_labels": ["{}"] * 3, "hazard_categories": ["[]"] * 3})
        store.build_store(clean, meta, tmp_path / "r.db", log=lambda *_: None)
        st = store.ReportStore(tmp_path / "r.db")
    return chat_mod.Chat(store=st, **fake_providers()), st


def test_chat_answers_a_link_question_with_a_path_card():
    c, _ = _chat()
    r = c.ask("How is fatigue associated with workload?")
    assert not r["refused"] and r["route"] == "link" and r["cards"][0]["type"] == "graph" and "not proof of causation" in r["cards"][0]["note"]
    assert r["context"]["kind"] == "link" and r["suggestions"]


def test_chat_refuses_what_it_cannot_support_and_never_ranks():
    c, _ = _chat()
    assert c.ask("Which region is the most dangerous, rank them")["reason"] == "ranking_request"
    r = c.ask("What is the capital of France?")
    assert r["refused"] and r["reason"] == "out_of_scope" and r["cards"] == [] and r["suggestions"]
    with pytest.raises(ValueError):
        c.ask("   ")


def test_chat_forecast_card_has_base_rate_and_caveat():
    c, _ = _chat()
    r = c.ask("Forecast elevated procedural deviation reports in Eastern in 2025-03")
    card = r["cards"][0]
    assert card["type"] == "forecast" and card["base_rate_series"] == .20 and card["caveat"] and card["probabilities"]["logreg"] == .30
    assert (r["context"]["region"], r["context"]["category"], r["context"]["month"]) == ("Eastern", "procedural_deviation", "2025-03")


def test_chat_followup_changes_one_thing_and_says_so():
    c, _ = _chat()
    first = c.ask("Forecast elevated procedural deviation reports in Eastern in 2025-03")
    q, note = c.rewrite("What about the Southern region?", first["context"])
    assert "Southern" in q and "2025-03" in q and "procedural deviation" in q and note.startswith("Read as")
    q, note = c.rewrite("what about next month", first["context"])
    assert "2025-04" in q
    q, _ = c.rewrite("and for altitude deviations?", first["context"])
    assert "altitude track deviation" in q and "Eastern" in q
    q, note = c.rewrite("Forecast elevated procedural deviation reports in Southwest in 2024-06", first["context"])
    assert "Southwest" in q and note is None                       # a message that stands alone is left alone
    assert c.rewrite("hello there", None) == ("hello there", None)


def test_chat_report_followup_keeps_the_label_and_changes_region():
    c, _ = _chat()
    first = c.ask("Show me reports about fatigue in the Southern region")
    assert first["route"] == "report" and first["context"]["label"].endswith("Fatigue")
    q, note = c.rewrite("What about the Eastern region?", first["context"])
    assert "Eastern" in q and "Fatigue" in q and note


def test_chat_evidence_followup_lists_the_cited_reports(tmp_path):
    c, st = _chat(tmp_path, with_store=True)
    first = c.ask("Show me reports about fatigue in the Southern region")
    again = c.ask("Which reports are cited?", first["context"])
    assert again["route"] == "evidence" and {x["acn"] for x in again["cards"]} <= {"90000", "90001", "90002"} and again["cards"]
    st.close()


def test_checked_corpus_reads_codes_from_the_store(tmp_path):
    _, st = _chat(tmp_path, with_store=True)
    corpus = chat_mod.CheckedCorpus(st)
    assert corpus.codes("90000", "human_factor") == {"Fatigue"} and corpus.codes("90002", "human_factor") == set() and corpus.codes("nope", "human_factor") is None
    assert "90001" in corpus and "nope" not in corpus and len(corpus) == 3
    st.close()


def test_chat_checks_report_citations_against_the_codes(tmp_path):
    clean = pd.DataFrame({"acn": ["90000", "90001", "90002"], "month": ["2024-01"] * 3, "airport": ["ORD"] * 3, "airport_resolved": [True] * 3,
                          "flight_phase": [""] * 3, "narrative": ["n"] * 3})
    meta = pd.DataFrame({"acn": ["90000", "90001", "90002"], "region": ["R"] * 3, "human_codes": ['{"human_factor": ["Fatigue"]}', '{"human_factor": ["Workload"]}', '{}'],
                         "predicted_labels": ["{}"] * 3, "hazard_categories": ["[]"] * 3})
    store.build_store(clean, meta, tmp_path / "c.db", log=lambda *_: None)
    st = store.ReportStore(tmp_path / "c.db")
    c = chat_mod.Chat(store=st, **fake_providers(hits=report_hits(3)))
    r = c.ask("Show me reports about fatigue")
    by = {i["unit"]: i["status"] for i in r["checks"]["items"]}
    assert by == {"90000": "supported", "90001": "not_supported", "90002": "cannot_tell"} and "not in the codes" in r["checks"]["meaning"]
    st.close()
