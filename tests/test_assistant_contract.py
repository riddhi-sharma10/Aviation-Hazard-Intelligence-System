"""The shapes the three evidence providers must produce, as the citation checker and the evaluation (D-31) read them.

This pins the payload keys agreed between Manya (reports), Mehak (graph paths) and Riddhi (forecasts) on 2026-11-14, so a change
in one provider that would break the checker fails here first. The hand-made cases are synthetic and run everywhere; the real-data
cases use the real index, graph and predictions file and are skipped when a file is not on the machine.
"""

from pathlib import Path

import pandas as pd
import pytest

from ahis.asrs import taxonomy
from ahis.assistant import compose
from ahis.assistant import forecast_evidence as fe
from ahis.assistant.types import Evidence

ROOT = Path(__file__).resolve().parents[1]
AXES = {"anomaly", "contributing_factor", "human_factor", "primary_problem"}
REPORT_KEYS = {"axis", "label", "snippet", "human_codes", "predicted_labels"}
GRAPH_KEYS = {"steps", "note"}
STEP_KEYS = {"source", "target", "from", "to", "cond_prob", "n_acns", "acns"}
FORECAST_KEYS = {"probabilities", "probabilities_raw", "actual", "base_rate_series", "base_rate_pooled", "caveat"}


def check_report(ev: Evidence, canonical: bool = False):
    assert ev.kind == "report" and len(ev.acns) == 1 and all(isinstance(a, str) for a in ev.acns)
    assert REPORT_KEYS <= set(ev.payload), REPORT_KEYS - set(ev.payload)
    assert ev.payload["axis"] is None or ev.payload["axis"] in AXES | {"hazard"}
    assert isinstance(ev.payload["snippet"], str) and ev.payload["snippet"]
    for codes in (ev.payload["human_codes"], ev.payload["predicted_labels"]):
        assert isinstance(codes, dict) and all(a in AXES and isinstance(v, list) for a, v in codes.items())
    if canonical:                                           # the human codes are canonical taxonomy labels, not raw ASRS strings
        tax = taxonomy.load_taxonomy()
        for axis, labs in ev.payload["human_codes"].items():
            assert set(labs) <= set(taxonomy.axis_labels(axis, tax)), (axis, labs)


def check_graph(ev: Evidence):
    assert ev.kind == "graph_path" and all(isinstance(a, str) for a in ev.acns)
    assert GRAPH_KEYS <= set(ev.payload) and ev.payload["steps"]
    for st in ev.payload["steps"]:
        assert STEP_KEYS <= set(st), STEP_KEYS - set(st)
        assert ":" in st["source"] and ":" in st["target"]                  # node ids carry the axis, bare labels do not
        assert st["source"].split(":", 1)[1] == st["from"] and st["target"].split(":", 1)[1] == st["to"]
        assert all(isinstance(a, str) for a in st["acns"])
    assert "not proof of causation" in ev.payload["note"]


def check_forecast(ev: Evidence):
    assert ev.kind == "forecast" and ev.acns == []
    assert FORECAST_KEYS <= set(ev.payload), FORECAST_KEYS - set(ev.payload)
    assert ev.payload["probabilities"] and set(ev.payload["probabilities_raw"]) == {"logreg", "hgb"}
    assert all(0 <= v <= 1 for v in ev.payload["probabilities_raw"].values())
    assert 0 < ev.payload["base_rate_pooled"] < 1 and 0 < ev.payload["base_rate_series"] < 1
    assert ev.payload["caveat"].strip()


# ---- hand-made (synthetic) ------------------------------------------------------------------------------------------------

def test_the_fixtures_follow_the_contract():
    import assistant_fixtures as fx
    for ev in fx.report_hits():
        check_report(ev)
    check_graph(fx.graph_evidence_fixture())


def test_a_forecast_row_from_the_module_follows_the_contract():
    rows = [{"region": "Eastern", "category": "procedural_deviation", "month": mo, "target": y, "prob": p, "model": m, "group": "A+"}
            for mo, y in (("2024-05", 1), ("2024-06", 0)) for m, p in (("logreg", 0.3), ("hgb", 0.2))]   # a pooled base rate of 0.5
    ev = fe.ForecastTable(pd.DataFrame(rows), {("Eastern", "procedural_deviation"): 0.2}).lookup("Eastern", "procedural_deviation", "2024-05")
    check_forecast(ev)


def test_the_adapter_in_the_answer_builder_keeps_the_contract():
    class Hit:                                              # same fields as retrieval.ReportHit, invented values
        acn, score, snippet = "90001", 0.8, "Synthetic narrative."

        def payload(self, axis=None, label=None):
            return {"acn": self.acn, "axis": axis, "label": label, "snippet": self.snippet,
                    "human_codes": {"human_factor": ["Fatigue"]}, "predicted_labels": {}}
    ev = compose.as_evidence(Hit(), "human_factor", "Fatigue")
    check_report(ev)
    assert isinstance(ev.acns[0], str)


# ---- real files (skipped when they are not on this machine) ---------------------------------------------------------------

def _need(path):
    if not (ROOT / path).exists():
        pytest.skip(f"{path} is not on this machine")


def test_real_report_evidence_follows_the_contract():
    _need("data/processed/assistant/embeddings.npy")
    from ahis.assistant import retrieval
    hits = retrieval.search("Show me reports where fatigue was a factor.", k=5, label="Fatigue")
    assert len(hits) == 5
    for ev in hits:
        check_report(ev, canonical=True)
        assert ev.payload["label"] == "Fatigue" and ev.payload["axis"] == "human_factor"


def test_real_graph_evidence_follows_the_contract():
    _need("data/processed/graph/ahis_graph.json")
    from ahis.assistant import graph_evidence
    ev = graph_evidence.link("Fatigue", "Workload")
    check_graph(ev)
    assert graph_evidence.link("Logbook Entry", "Fatigue") is None             # an isolated label gives no path, never a guessed one


def test_real_forecast_evidence_follows_the_contract():
    _need("data/processed/forecast/predictions.csv")
    ev = fe.lookup("Eastern", "procedural_deviation", "2025-03")
    check_forecast(ev)
    assert ev.payload["source"]["matches_pinned"] is True                     # the pinned file (D-31), not a regenerated one
