"""Hand-made Evidence objects and providers for testing the Phase 5 assistant (docs/phase5.md, "shared contract").

SYNTHETIC. ACNs start with 9 and every number is invented; use these to test code, never to report a result. Import from any test:
    from assistant_fixtures import report_hits, forecast_evidence, fake_providers
"""

from ahis.assistant.types import Evidence

CAVEAT = "Forecasts here are weak: every model is only slightly above the base rate (synthetic fixture text)."


def report_hits(n: int = 3) -> list[Evidence]:
    return [Evidence(kind="report", claim="report mentions fatigue", acns=[f"9000{i}"], score=0.8 - 0.05 * i,
                     payload={"axis": "human_factor", "label": "Fatigue", "snippet": f"Synthetic narrative {i} about a tired crew.",
                              "human_codes": {"human_factor": ["Fatigue"]}, "predicted_labels": {"human_factor": ["Fatigue"]}})
            for i in range(n)]


def graph_evidence_fixture() -> Evidence:
    steps = [{"source": "human_factor:Fatigue", "target": "human_factor:Workload", "from": "Fatigue", "to": "Workload",
              "cond_prob": 0.5, "n_acns": 25, "acns": ["90001", "90002"]}]
    return Evidence(kind="graph_path", claim="Fatigue is associated with Workload", acns=["90001", "90002"],
                    payload={"steps": steps, "path_nodes": ["human_factor:Fatigue", "human_factor:Workload"],
                             "note": "Association between labels that co-occur on reports; this is not proof of causation.",
                             "hazard_nodes_gold": []})


def forecast_evidence(actual=1) -> Evidence:
    return Evidence(kind="forecast", claim="forecast row", acns=[], score=1.0,
                    payload={"probabilities": {"logreg": 0.30, "hgb": 0.25}, "actual": actual, "base_rate_series": 0.20,
                             "base_rate_pooled": 0.24, "caveat": CAVEAT})


def fake_providers(hits=None, enough=True, link_result="default", forecast="default"):
    """Keyword arguments for compose.answer(); every provider returns the hand-made fixtures above."""
    hits = report_hits() if hits is None else hits
    return dict(
        search=lambda q, k=10, region=None, label=None: hits,
        enough_evidence=lambda h: (enough, "" if enough else "best similarity below the threshold (fixture)"),
        link=lambda s, t: graph_evidence_fixture() if link_result == "default" else link_result,
        lookup=lambda r, c, m: forecast_evidence() if forecast == "default" else forecast,
        explain_none=lambda r, c, m: "no row for that series and month (fixture)",
    )
