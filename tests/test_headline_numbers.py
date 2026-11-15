"""Phase 8A spot checks: recompute the headline numbers of docs/REPORT.md from the saved files, without re-running any model, and fail if the
report and the data disagree. Skips (does not fail) when a gitignored data file is absent. Real data only."""

import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "data/processed/forecast/predictions.csv"
GRAPH = ROOT / "data/processed/graph/ahis_graph.json"
CLEAN = ROOT / "data/interim/asrs_clean.csv"
TEST_RUN = ROOT / "data/processed/assistant/eval_test.jsonl"
REPORT = " ".join((ROOT / "docs/REPORT.md").read_text(encoding="utf-8").split())
FORECAST = " ".join((ROOT / "docs/results/phase3_forecast.md").read_text(encoding="utf-8").split())


def _pred():
    if not PRED.exists():
        pytest.skip("predictions.csv is not present (gitignored)")
    return pd.read_csv(PRED)


def _brier(p, model, group):
    d = p[(p["model"] == model) & (p["group"] == group)]
    return float(((d["prob"] - d["target"]) ** 2).mean())


def test_the_test_period_has_457_rows_109_positives_and_base_rate_0_239():
    d = _pred()
    d = d[(d["model"] == "logreg") & (d["group"] == "A+")]
    assert len(d) == 457 and int(d["target"].sum()) == 109 and round(float(d["target"].mean()), 3) == 0.239
    assert "457 series-months, 109 elevated, base rate 0.239" in REPORT


def test_all_four_groups_and_both_models_share_the_same_rows():
    p = _pred()
    keys = {(m, g): set(zip(d["region"], d["category"], d["month"])) for (m, g), d in p.groupby(["model", "group"])}
    assert len(keys) == 8 and len({frozenset(v) for v in keys.values()}) == 1


@pytest.mark.parametrize("model,expected", [("logreg", "+0.0015"), ("hgb", "-0.0009")])
def test_the_b_minus_a_plus_brier_difference_is_recomputed_from_the_predictions(model, expected):
    p = _pred()
    diff = _brier(p, model, "B") - _brier(p, model, "A+")
    assert f"{diff:+.4f}" == expected
    assert f"{expected} [" in REPORT and f"{expected} [" in FORECAST


def test_the_brier_range_quoted_for_all_models_is_the_recomputed_one():
    p = _pred()
    b = [_brier(p, m, g) for m in ("logreg", "hgb") for g in ("A", "A+", "A++", "B")]
    assert f"{min(b):.3f}" == "0.184" and f"{max(b):.3f}" == "0.187"
    assert "0.184 to 0.187" in REPORT


def test_the_graph_file_has_49_labels_and_762_edges():
    if not GRAPH.exists():
        pytest.skip("graph file is not present (gitignored)")
    g = json.loads(GRAPH.read_text(encoding="utf-8"))
    assert len(g["nodes"]) == 49 and len(g["edges"]) == 762
    assert "762 in the graph file the assistant uses" in REPORT


def test_the_clean_table_has_the_reports_the_report_says():
    if not CLEAN.exists():
        pytest.skip("asrs_clean.csv is not present (gitignored)")
    from ahis.asrs import loader
    assert len(loader.read_clean(CLEAN)) == 51322
    assert "51,322 reports cleaned" in REPORT


def test_the_assistant_test_run_gives_27_of_30_decisions_with_17_of_18_answered_and_10_of_12_refused():
    if not TEST_RUN.exists():
        pytest.skip("eval_test.jsonl is not present (gitignored)")
    rows = [json.loads(line) for line in TEST_RUN.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 30
    ans = [r for r in rows if r["expected"] == "answer"]
    ref = [r for r in rows if r["expected"] == "refuse"]
    assert (sum(not r["refused"] for r in ans), len(ans)) == (17, 18)
    assert (sum(r["refused"] for r in ref), len(ref)) == (10, 12)
    assert "27 of 30" in REPORT and "17 of 18 / 10 of 12" in REPORT
